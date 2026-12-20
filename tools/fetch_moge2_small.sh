#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Weights by Ruicheng Wang et al. (MoGe-2), for non-commercial use only.
# https://creativecommons.org/licenses/by-nc-sa/4.0/
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
target="$root/model/moge-2-vits-normal.onnx"
sha=24eacb5dc7a2c54c7bc98f7de085ffbed79ad006ea5b664c2c2cdc02ff3a52f0
revision=e50ffda41565591092adea54c6ac83d6212e1e23
url="https://huggingface.co/Ruicheng/moge-2-vits-normal-onnx/resolve/$revision/model.onnx"

verify_model() {
  printf '%s  %s\n' "$sha" "$1" | sha256sum --check
}

echo "MoGe-2 ViT-S weights are licensed CC BY-NC-SA 4.0 (non-commercial use only)."
if [[ -e "$target" ]]; then
  verify_model "$target"
  exit 0
fi
mkdir -p "$root/model"
part="$(mktemp "$target.part.XXXXXX")"
trap 'rm -f -- "$part"' EXIT
curl --fail --location --retry 2 --output "$part" "$url"
verify_model "$part"
mv -- "$part" "$target"
