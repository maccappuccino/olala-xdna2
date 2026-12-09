#!/usr/bin/env python3
"""Export exact Olala layer-0 B/C norm and bias records for an AIE2P worker."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import os
import tempfile

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader


HEADS, RANK, WIDTH = 48, 4, 128
RECORD_FLOATS = 2 * WIDTH + 2 * RANK * WIDTH


def load_f32(reader, name, shape):
    from ml_dtypes import bfloat16

    entry = next((tensor for tensor in reader.tensors if tensor.name == name), None)
    if entry is None or tuple(entry.shape) not in (shape, tuple(reversed(shape))):
        raise ValueError(f"{name}: unexpected tensor shape")
    if entry.tensor_type == GGMLQuantizationType.F32:
        values = np.asarray(entry.data, dtype=np.float32).reshape(shape)
    elif entry.tensor_type == GGMLQuantizationType.BF16:
        values = entry.data.view(bfloat16).reshape(shape).astype(np.float32)
    else:
        raise ValueError(f"{name}: expected F32 or BF16, got {entry.tensor_type}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name}: non-finite parameter")
    return values


def export(model, destination):
    root = Path(__file__).resolve().parents[1]
    work = root / ".work"
    destination = destination.resolve()
    if not destination.is_relative_to(work) or destination == work:
        raise ValueError("destination must be a new directory inside .work")
    if destination.exists():
        raise FileExistsError(destination)
    reader = GGUFReader(str(model))
    norm_b = load_f32(reader, "blk.0.ssm_b_norm.weight", (WIDTH,))
    norm_c = load_f32(reader, "blk.0.ssm_c_norm.weight", (WIDTH,))
    bias_b = load_f32(reader, "blk.0.ssm_b_bias", (HEADS, RANK, WIDTH))
    bias_c = load_f32(reader, "blk.0.ssm_c_bias", (HEADS, RANK, WIDTH))
    records = np.empty((HEADS, RECORD_FLOATS), dtype="<f4")
    for head in range(HEADS):
        cursor = 0
        for values in (norm_b, norm_c, bias_b[head].reshape(-1), bias_c[head].reshape(-1)):
            count = values.size
            records[head, cursor:cursor + count] = values
            cursor += count
        assert cursor == RECORD_FLOATS
    payload = records.tobytes(order="C")
    manifest = {
        "format": "olala-mamba-resident-parameters-v1",
        "model": model.name,
        "layer": 0,
        "source_tensors": ["blk.0.ssm_b_norm.weight", "blk.0.ssm_c_norm.weight",
                           "blk.0.ssm_b_bias", "blk.0.ssm_c_bias"],
        "heads": HEADS,
        "rank": RANK,
        "width": WIDTH,
        "record_f32": RECORD_FLOATS,
        "record_order": ["gain_b[128]", "gain_c[128]", "bias_b[4,128]", "bias_c[4,128]"],
        "copy_packet_f32": 640,
        "phase_packet_f32": 640,
        "phase_active_f32": 8 * 64 + 8,
        "phase_padding_f32": 640 - (8 * 64 + 8),
        "phase_order": "8 token records of 64 cosine/sine values, followed by 8 block metadata values",
        "payload_bytes": len(payload),
        "payload_sha256": sha256(payload).hexdigest(),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        staging = Path(temporary)
        (staging / "parameters.f32").write_bytes(payload)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(staging, destination)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.model, args.destination), separators=(",", ":")))


if __name__ == "__main__":
    main()
