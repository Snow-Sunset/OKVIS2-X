#!/usr/bin/env python3
"""Build fixed-shape SuperPoint and LightGlue TensorRT plans from CVG v0.1_arxiv weights."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

import torch
from torch import nn
import torch.nn.functional as F


WEIGHTS = {
    "superpoint_v1.pth": "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e",
    "superpoint_lightglue_v0-1_arxiv.pth": "6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a",
}


def load(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS[path.name]:
        raise ValueError(f"Unexpected checkpoint: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


class SuperPoint(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.w = weights

    def forward(self, image):
        def conv(x, name, padding=1):
            return F.conv2d(x, self.w[name+".weight"], self.w[name+".bias"], padding=padding)

        x = image / 255.
        for i in range(1, 5):
            x = F.relu(conv(x, f"conv{i}a"))
            x = F.relu(conv(x, f"conv{i}b"))
            if i < 4:
                x = F.max_pool2d(x, 2)
        logits = conv(F.relu(conv(x, "convPa")), "convPb", 0)
        scores = F.pixel_shuffle(logits.softmax(1)[:, :64], 8)
        desc = conv(F.relu(conv(x, "convDa")), "convDb", 0)
        return scores[:, 0], F.normalize(desc, dim=1)


class LightGlue(nn.Module):
    """Full nine-layer inference, no pruning. Mask padding before every softmax."""
    def __init__(self, weights):
        super().__init__()
        self.w = weights

    def linear(self, x, name):
        return F.linear(x, self.w[name+".weight"], self.w.get(name+".bias"))

    def update(self, x, msg, prefix):
        y = self.linear(torch.cat((x, msg), -1), prefix + ".ffn.0")
        y = F.layer_norm(y, (512,), self.w[prefix+".ffn.1.weight"], self.w[prefix+".ffn.1.bias"])
        return x + self.linear(F.gelu(y), prefix + ".ffn.3")

    def forward(self, features):
        # Each row holds descriptor, normalized xy and key bias (0 or -10000).
        n = features.shape[1]
        x, xy, bias = features[:, :, :256], features[:, :, 256:258], features[:, :, 258]
        mask = bias[:, None, None, :]
        angles = self.linear(xy, "posenc.Wr")[:, None]
        c, s = angles.cos(), angles.sin()

        def rotate(t):
            a, b = t[..., 0], t[..., 1]
            return torch.stack((a*c - b*s, a*s + b*c), -1).flatten(-2)

        def heads(z):
            return z.reshape(2, n, 4, 64).transpose(1, 2)

        def merge(z):
            return z.transpose(1, 2).reshape(2, n, 256)

        def reverse(z):
            return torch.cat((z[1:2], z[:1]), 0)

        for i in range(9):
            prefix = f"self_attn.{i}"
            qkv = self.linear(x, prefix+".Wqkv").reshape(2, n, 4, 32, 2, 3).transpose(1, 2)
            q, k = rotate(qkv[..., 0]), rotate(qkv[..., 1])
            a = (q @ k.transpose(-1, -2) / 8. + mask).softmax(-1)
            msg = merge(a @ qkv[..., 2].flatten(-2))
            x = self.update(x, self.linear(msg, prefix+".out_proj"), prefix)
            prefix = f"cross_attn.{i}"
            qk = heads(self.linear(x, prefix+".to_qk"))
            v = heads(self.linear(x, prefix+".to_v"))
            sim = qk[:1] @ qk[1:].transpose(-1, -2) / 8.
            a = (torch.cat((sim, sim.transpose(-1, -2)), 0) + reverse(mask)).softmax(-1)
            x = self.update(x, self.linear(merge(a @ reverse(v)), prefix+".to_out"), prefix)

        z = torch.sigmoid(self.linear(x, "log_assignment.8.matchability"))
        y = self.linear(x, "log_assignment.8.final_proj") / 4.
        sim = y[0] @ y[1].T
        rows = (sim + bias[1][None, :]).softmax(1)
        cols = (sim + bias[0][:, None]).softmax(0)
        return rows * cols * z[0] * z[1].T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(torch.hub.get_dir()) / "checkpoints")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "model")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--points", type=int, default=512)
    parser.add_argument("--only", choices=["superpoint", "lightglue"])
    args = parser.parse_args()
    if any(v < 16 or v % 8 for v in (args.width, args.height)) or args.points < 1:
        parser.error("Use image dimensions divisible by eight and positive capacity")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        def build(name, model, example, inputs, outputs):
            onnx = Path(tmp) / (name + ".onnx")
            engine = onnx.with_suffix(".engine")
            torch.onnx.export(model.eval(), example, onnx, input_names=inputs,
                              output_names=outputs, opset_version=17)
            subprocess.run(["trtexec", f"--onnx={onnx}", f"--saveEngine={engine}",
                            "--builderOptimizationLevel=2", "--skipInference"], check=True)
            subprocess.run(["trtexec", f"--loadEngine={engine}", "--warmUp=0",
                            "--iterations=1", "--duration=0"], check=True)
            engine.replace(args.output / engine.name)

        if args.only != "superpoint":
            build(f"superpoint_lightglue_{args.points}",
                  LightGlue(load(args.weights / "superpoint_lightglue_v0-1_arxiv.pth")),
                  torch.zeros(2, args.points, 259), ["features"], ["assignment"])
        if args.only != "lightglue":
            build(f"superpoint_{args.width}x{args.height}",
                  SuperPoint(load(args.weights / "superpoint_v1.pth")),
                  torch.zeros(1, 1, args.height, args.width), ["image"],
                  ["scores_dense", "local_descriptor_map"])


if __name__ == "__main__":
    main()
