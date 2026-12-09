"""Seal and verify a single persistent Olala FastFlowLM Mamba weight bundle."""

import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile

from gguf import GGMLQuantizationType, GGUFReader


SCHEMA = "olala-xdna2-native"
VERSION = 1
SHAPES = (128, 256, 512)
INPUT = 1536
OUTPUT = 7680
PARTS = (("ssm_in", 6288), ("ssm_in_dyn", 1056))
WEIGHT_BYTES = INPUT * OUTPUT // 8 * 9
LAYOUT = {
    "device": "AIE2P",
    "role": "mamba-input",
    "encoding": "fastflowlm-bfp16ebs8",
    "input": INPUT,
    "output": OUTPUT,
    "useful_output": sum(width for _, width in PARTS),
    "padding": "trailing-zero",
    "k_tile": 512,
    "n_tile": 64,
    "ct_k": 128,
    "rounding": "conv_even",
    "file_offset": 0,
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def record(path):
    if not path.is_file():
        raise ValueError(f"{path}: bundle entries must be regular files")
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{path}: bundle entries must be regular files")
        return {"bytes": info.st_size, "sha256": file_digest(stream, "sha256").hexdigest()}


def model_weights(model):
    reader = GGUFReader(model)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    layers = sorted(int(m[1]) for name in tensors
                    if (m := re.fullmatch(r"blk\.(\d+)\.ssm_in\.weight", name)))
    if len(layers) != 29:
        raise ValueError(f"{model}: expected 29 Olala Mamba layers")
    for layer in layers:
        parts = [tensors[f"blk.{layer}.{role}.weight"] for role, _ in PARTS]
        for tensor, (_, width) in zip(parts, PARTS, strict=True):
            if tensor.tensor_type != GGMLQuantizationType.BF16 or tuple(tensor.shape) != (INPUT, width):
                raise ValueError(f"{tensor.name}: expected BF16 tensor of shape {INPUT}×{width}")
        yield layer, parts


def source_records(parts):
    return {t.name: sha256(memoryview(t.data).cast("B")).hexdigest() for t in parts}


def seal(bundle, model, manifest, shapes):
    from iron.operators.flm.gemm import op
    from iron.operators.flm.packing import pack_b
    from ml_dtypes import bfloat16
    import numpy as np

    programs = {}
    for shape in shapes:
        programs[str(shape)] = {
            extension: record(bundle / f"mamba-flm-{shape}.{extension}")
            for extension in ("xclbin", "txn")
        }

    layers = {}
    for layer, tensors in model_weights(model):
        path = bundle / f"layer-{layer}.bfp16"
        payload = record(path)
        combined = np.zeros((OUTPUT, INPUT), dtype=bfloat16)
        start = 0
        for tensor, (_, width) in zip(tensors, PARTS, strict=True):
            combined[start:start + width] = tensor.data.view(bfloat16).reshape(width, INPUT)
            start += width
        packed = pack_b(combined.T, k_tile=LAYOUT["k_tile"], n_tile=LAYOUT["n_tile"],
                        ct_k=LAYOUT["ct_k"], s=op.S, t=op.T, bfp16=True, round_conv_even=True)
        if payload["bytes"] != WEIGHT_BYTES or payload["sha256"] != sha256(packed.tobytes()).hexdigest():
            raise ValueError(f"{path}: payload does not match the offline reference packing")
        layers[str(layer)] = {"source_tensors": source_records(tensors), "payload": payload}
    content = {
        "format": SCHEMA, "version": VERSION, "layout": LAYOUT,
        "source_gguf": {"name": model.name, "sha256": digest(model)},
        "producer": {
            "method": "bit-exact repack against installed FastFlowLM SDK",
            "packing_sha256": digest(Path(pack_b.__code__.co_filename)),
            "operator_sha256": digest(Path(op.__file__)),
        },
        "programs": programs, "layers": layers,
    }
    # Publish atomically and fail if another exporter has already published this filename.
    with NamedTemporaryFile(mode="w", dir=manifest.parent, encoding="utf-8") as temporary:
        json.dump(content, temporary, indent=2, sort_keys=True)
        temporary.write("\n")
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, manifest)


def verify(bundle, model, manifest, shapes):
    content = json.loads(manifest.read_text())
    if (content["format"], content["version"], content["layout"]) != (SCHEMA, VERSION, LAYOUT):
        raise ValueError(f"{manifest}: unsupported native bundle layout or version")
    layers = dict(model_weights(model))
    if set(content["layers"]) != {str(layer) for layer in layers}:
        raise ValueError(f"{manifest}: unexpected set of Olala Mamba layers")
    for layer, tensors in layers.items():
        path = bundle / f"layer-{layer}.bfp16"
        expected = content["layers"][str(layer)]
        if source_records(tensors) != expected["source_tensors"]:
            raise ValueError(f"{model}: Mamba source tensors differ at layer {layer}")
        payload = record(path)
        if payload["bytes"] != WEIGHT_BYTES or payload != expected["payload"]:
            raise ValueError(f"{path}: packed weights differ from the manifest")
    for shape in shapes:
        programs = content["programs"].get(str(shape))
        if programs is None:
            raise ValueError(f"{manifest}: missing M{shape} program")
        for extension in ("xclbin", "txn"):
            path = bundle / f"mamba-flm-{shape}.{extension}"
            if record(path) != programs[extension]:
                raise ValueError(f"{path}: program differs from the manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("seal", "verify"))
    parser.add_argument("bundle", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--manifest", type=Path, help="defaults to olala-native.json in the bundle")
    parser.add_argument("--tokens", choices=SHAPES, type=int, nargs="+", default=SHAPES)
    args = parser.parse_args()
    manifest = args.manifest or args.bundle / "olala-native.json"
    try:
        operation = seal if args.command == "seal" else verify
        operation(args.bundle, args.model, manifest, args.tokens)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Native bundle: {error}\n")


if __name__ == "__main__":
    main()
