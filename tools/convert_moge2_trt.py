#!/usr/bin/env python3
"""Build the static FP32 MoGe-2 ViT-S engine used by the monocular frontend."""
import argparse
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
import onnxruntime as ort


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=root / "model/moge-2-vits-normal.onnx")
    parser.add_argument("--output", type=Path, default=root / "model/moge-2-vits-normal.engine")
    parser.add_argument("--tokens", type=int, default=196)
    parser.add_argument("--camera", nargs=2, type=int, default=(1224, 1024), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--trtexec", default="trtexec")
    args = parser.parse_args()
    if not 64 <= args.tokens <= 4096 or min(args.camera) <= 0:
        parser.error("Invalid camera dimensions or token budget")
    if args.output.suffix != ".engine" or args.output.resolve() == args.model.resolve():
        parser.error("Choose a separate .engine output")
    aspect = args.camera[0] / args.camera[1]
    # Match the frontend's positive std::round and 14-pixel patch grid.
    width = 14 * max(1, math.floor(math.sqrt(args.tokens * aspect) + .5))
    height = 14 * max(1, math.floor(math.sqrt(args.tokens / aspect) + .5))
    model = onnx.load(args.model)
    inputs = {item.name: item for item in model.graph.input}
    if set(inputs) != {"image", "num_tokens"}:
        parser.error("Expected the MoGe ONNX export with image and num_tokens inputs")
    for dim, value in zip(inputs["image"].type.tensor_type.shape.dim, (1, 3, height, width)):
        dim.dim_value = value
    model.graph.input.remove(inputs["num_tokens"])
    model.graph.initializer.append(onnx.numpy_helper.from_array(
        np.array(args.tokens, dtype=np.int64), "num_tokens"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        frozen = Path(directory) / "static.onnx"
        plan = Path(directory) / "model.engine"
        # Fold shape arithmetic before TRT parsing. Higher optimisation levels
        # can emit ONNX Runtime-specific operators unsupported by TensorRT.
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(frozen)
        session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        shapes = {o.name: o.shape for o in session.get_outputs()}
        if shapes != {"points": [1, height, width, 3], "normal": [1, height, width, 3],
                      "mask": [1, height, width], "scale": [1]}:
            parser.error(f"Unexpected model outputs {shapes}")
        subprocess.run([args.trtexec, f"--onnx={frozen}", f"--saveEngine={plan}",
                        "--noTF32", "--skipInference"], check=True)
        if not plan.stat().st_size:
            raise RuntimeError("TensorRT produced an empty engine")
        subprocess.run([args.trtexec, f"--loadEngine={plan}", "--warmUp=200", "--duration=1"],
                       check=True)
        plan.replace(args.output)
    print(f"Saved {args.output} for {width}x{height} RGB, {args.tokens} tokens")


if __name__ == "__main__":
    main()
