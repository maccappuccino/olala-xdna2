"""Export Olala BF16 expert weights as aligned INT8 tiles for AIE2P MMUL."""

import argparse
import hashlib
import json
from pathlib import Path

from gguf import GGMLQuantizationType, GGUFReader, dequantize
import numpy as np


GROUP = 32
COLS = 8
ALIGNMENT = 64


def pack_expert(weight):
    outputs, inputs = weight.shape
    if outputs % COLS or inputs % (2 * GROUP):
        raise ValueError(f"unsupported expert shape {weight.shape}")
    groups = weight.reshape(outputs // COLS, COLS, inputs // GROUP, GROUP)
    maximum = np.max(np.abs(groups), axis=-1)
    if not np.isfinite(maximum).all():
        raise ValueError("nonfinite expert weight")
    scale = maximum / 127
    reciprocal = np.divide(1, scale, out=np.zeros_like(scale), where=scale != 0)
    normalized = groups * reciprocal[..., None]
    codes = np.copysign(np.floor(np.abs(normalized) + 0.5), normalized).clip(-127, 127).astype(np.int8)
    # K-major 8×8 fragments, then FP16 scales in group-major order.
    codes = np.ascontiguousarray(codes.transpose(0, 2, 3, 1)).reshape(outputs // COLS, -1)
    scales = np.ascontiguousarray(scale.transpose(0, 2, 1), dtype="<f2").view(np.int8).reshape(outputs // COLS, -1)
    tiles = np.concatenate((codes, scales), axis=1)
    if tiles.shape[1] % ALIGNMENT:
        raise ValueError("output tile does not meet the alignment of the packed ABI")
    return tiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bf16_model", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--layer", type=int, action="append", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / ".work"
    if not args.output_directory.resolve().is_relative_to(root):
        parser.error("output_directory must be inside .work")
    tensors = {tensor.name: tensor for tensor in GGUFReader(args.bf16_model).tensors}
    selected = [tensors[f"blk.{layer}.ffn_{direction}_exps.weight"]
                for layer in sorted(set(args.layer)) for direction in ("up", "down")]
    if any(tensor.tensor_type != GGMLQuantizationType.BF16 for tensor in selected):
        parser.error("all source expert tensors must be BF16")
    with args.bf16_model.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()

    args.output_directory.mkdir(parents=True, exist_ok=False)
    manifest = {"source_sha256": digest, "alignment_bytes": ALIGNMENT,
                "group": GROUP, "outputs_per_tile": COLS, "tensors": []}
    for tensor in selected:
        inputs, outputs, experts = map(int, tensor.shape)
        path = args.output_directory / f"{tensor.name}.int8"
        with path.open("wb") as target:
            for expert in tensor.data:
                tiles = pack_expert(dequantize(expert, tensor.tensor_type))
                target.write(tiles)
        tile_bytes = tiles.shape[1]
        expert_bytes = tile_bytes * (outputs // COLS)
        manifest["tensors"].append({
            "name": tensor.name, "file": path.name, "experts": experts, "inputs": inputs,
            "outputs": outputs, "tile_bytes": tile_bytes, "expert_bytes": expert_bytes,
            "scale_offset": inputs * COLS, "packed_bytes": path.stat().st_size,
        })
    (args.output_directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.output_directory / "manifest.json")


if __name__ == "__main__":
    main()
