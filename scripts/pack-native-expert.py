#!/usr/bin/env python3
"""Reblock one Olala BF16 MoE layer in the expert_ffn consumer order."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from gguf import GGMLQuantizationType, GGUFReader
import numpy as np


HEADER_WORDS = 32
PAYLOAD_WORDS = 3072
RECORD_WORDS = HEADER_WORDS + PAYLOAD_WORDS


def write_weights(path, up, down):
    digest = hashlib.sha256()
    with path.open("wb") as target:
        for expert in range(up.shape[0]):
            for stage, tensor in enumerate((up, down)):
                matrix = tensor[expert]
                rows_per_record = PAYLOAD_WORDS // matrix.shape[1]
                records = np.zeros((matrix.size // PAYLOAD_WORDS, RECORD_WORDS), dtype="<u2")
                records[:, 0] = np.arange(0, matrix.shape[0], rows_per_record)
                records[:, 1] = stage
                records[:, HEADER_WORDS:] = matrix.reshape(-1, PAYLOAD_WORDS)
                data = memoryview(records).cast("B")
                target.write(data)
                digest.update(data)
    return digest.hexdigest()


def verify_weights(path, up, down, records_per_expert):
    packed = np.memmap(path, mode="r", dtype="<u2",
                       shape=(up.shape[0], records_per_expert, RECORD_WORDS))
    for expert, records in enumerate(packed):
        begin = 0
        for stage, tensor in enumerate((up, down)):
            matrix = tensor[expert]
            end = begin + matrix.size // PAYLOAD_WORDS
            blocks = records[begin:end]
            rows = np.arange(0, matrix.shape[0], PAYLOAD_WORDS // matrix.shape[1])
            if (not np.array_equal(blocks[:, 0], rows)
                    or not np.all(blocks[:, 1] == stage)
                    or np.any(blocks[:, 2:HEADER_WORDS])
                    or not np.array_equal(blocks[:, HEADER_WORDS:], matrix.reshape(-1, PAYLOAD_WORDS))):
                raise ValueError(f"round-trip mismatch for expert {expert}, stage {stage}")
            begin = end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--layer", type=int, required=True)
    args = parser.parse_args()
    work = Path(__file__).resolve().parents[1] / ".work"
    output = args.output_directory.resolve()
    if not output.is_relative_to(work) or output == work:
        parser.error("output_directory must be inside .work")
    if output.exists():
        parser.error("output_directory already exists")

    tensors = {tensor.name: tensor for tensor in GGUFReader(args.model).tensors}
    names = [f"blk.{args.layer}.ffn_{direction}_exps.weight" for direction in ("up", "down")]
    if any(name not in tensors or tensors[name].tensor_type != GGMLQuantizationType.BF16
           for name in names):
        parser.error("the selected layer must have BF16 expert up and down tensors")
    up, down = (tensors[name].data.view("<u2") for name in names)
    if up.shape != (256, 768, 384) or down.shape != (256, 384, 768):
        parser.error("unsupported Olala expert geometry")
    experts, hidden, latent = up.shape
    records_per_expert = 2 * latent * hidden // PAYLOAD_WORDS
    expert_bytes = 2 * RECORD_WORDS * records_per_expert
    with args.model.open("rb") as source:
        source_digest = hashlib.file_digest(source, "sha256").hexdigest()

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".native-expert-", dir=output.parent))
    try:
        weights_file = "weights.bin"
        weights = staging / weights_file
        weights_digest = write_weights(weights, up, down)
        if weights.stat().st_size != experts * expert_bytes:
            raise ValueError("unexpected weight archive size")
        verify_weights(weights, up, down, records_per_expert)
        manifest = {
            "format": "olala-native-expert-v1",
            "layer": args.layer,
            "latent": latent,
            "hidden": hidden,
            "experts": experts,
            "payload_words": PAYLOAD_WORDS,
            "expert_bytes": expert_bytes,
            "weights_file": weights_file,
            "weights_sha256": weights_digest,
            "source_sha256": source_digest,
            "verified_round_trip": True,
            "tensors": names,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(output / "manifest.json")


if __name__ == "__main__":
    main()
