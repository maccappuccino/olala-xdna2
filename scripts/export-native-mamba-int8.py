"""Prepare the B operand of the resident INT8 Mamba projection, offline."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from ml_dtypes import bfloat16
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()
    native = run_path(str(Path(__file__).with_name("olala-native-bundle.py")))
    benchmark = run_path(str(Path(__file__).with_name("mamba-int8-projection.py")))
    layer_weights = next((parts for index, parts in native["model_weights"](args.model)
                          if index == args.layer), None)
    if layer_weights is None:
        parser.error("layer must be an Olala Mamba layer")
    k, n = native["INPUT"], native["OUTPUT"]
    panel_k, tile_n, columns = 128, benchmark["T"], 8
    useful_n = native["LAYOUT"]["useful_output"]
    dense = np.zeros((n, k), dtype=np.float32)
    offset = 0
    for tensor, (_, width) in zip(layer_weights, native["PARTS"], strict=True):
        dense[offset:offset + width] = tensor.data.view(bfloat16).reshape(width, k)
        offset += width
    if not np.all(np.isfinite(dense)):
        raise ValueError("INT8 weights require finite input")
    scales = np.max(np.abs(dense), axis=1) / np.float32(127)
    scales[scales == 0] = 1
    codes = np.rint(dense / scales[:, None]).clip(-127, 127).astype(np.int8)
    tiles_per_column = n // tile_n // columns
    lane_order = benchmark["pack"](codes.T, scales, False, panel_k)
    packed = np.ascontiguousarray(lane_order.reshape(tiles_per_column, columns, -1).transpose(1, 0, 2))

    # Invert the SDK-facing order and check both the INT8 codes and FP32 scales.
    panel_bytes = tile_n * panel_k
    records = packed.transpose(1, 0, 2).reshape(n // tile_n, k // panel_k, panel_bytes + tile_n * 4)
    restored = records[:, :, :panel_bytes].reshape(n // tile_n, k // panel_k, panel_k // 8,
                                                      tile_n // 8, 8, 8)
    restored = restored.transpose(1, 2, 4, 0, 3, 5).reshape(k, n)
    np.testing.assert_array_equal(restored, codes.T)
    stored_scales = np.ascontiguousarray(records[:, :, panel_bytes:]).view("<f4")
    np.testing.assert_array_equal(stored_scales,
                                  np.broadcast_to(scales.reshape(n // tile_n, 1, tile_n), stored_scales.shape))
    error = dense[:useful_n] - codes[:useful_n] * scales[:useful_n, None]
    relative_l2 = float(np.linalg.norm(error) / np.linalg.norm(dense[:useful_n]))

    payload = packed.tobytes()
    manifest = {
        "format": native["SCHEMA"], "version": native["VERSION"],
        "layout": {
            "device": "AIE2P", "role": "mamba-input", "encoding": "resident-int8-column-scale-f32",
            "input": k, "output": n, "useful_output": useful_n, "padding": "trailing-zero",
            "panel_k": panel_k, "tile_n": tile_n, "columns": columns, "file_offset": 0,
            "order": "physical-column, N-group, K-panel, packed-matrix, repeated-scales",
            "quantization": "symmetric per output channel, RNE, [-127,127]",
        },
        "source_gguf": {"name": args.model.name, "sha256": native["digest"](args.model)},
        "source_tensors": native["source_records"](layer_weights),
        "layer": args.layer,
        "producer": {"packer_sha256": native["digest"](Path(__file__).with_name("mamba-int8-projection.py")),
                     "exporter_sha256": native["digest"](Path(__file__))},
        "payload": {"file": "weights.bin", "bytes": len(payload), "sha256": sha256(payload).hexdigest()},
        "validation": {"panel_roundtrip_exact": True, "weight_relative_l2": relative_l2},
    }
    args.output.mkdir()
    (args.output / "weights.bin").write_bytes(payload)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest["validation"]))


if __name__ == "__main__":
    main()
