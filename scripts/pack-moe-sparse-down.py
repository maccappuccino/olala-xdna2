"""Pack selected late Olala BF16 descents into diagnostic read-only sidecars."""

import argparse
import hashlib
from pathlib import Path

from gguf import GGUFReader, GGMLQuantizationType
import numpy as np


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
parser.add_argument("directory", type=Path)
parser.add_argument("--first-layer", type=int, choices=(28, 32), default=32)
args = parser.parse_args()
args.directory.mkdir()
reader = GGUFReader(args.model)
tensors = {tensor.name: tensor for tensor in reader.tensors}
fingerprints = []
for layer in range(args.first_layer, 36):
    name = f"blk.{layer}.ffn_down_exps.weight"
    tensor = tensors[name]
    if tensor.tensor_type != GGMLQuantizationType.BF16 or tuple(tensor.shape) != (768, 384, 256):
        raise ValueError(f"{name}: unexpected expert layout")
    words = tensor.data.view(np.uint16).reshape(256, 6, 64, 384, 2)
    if np.any((words & 0x7f80) == 0x7f80):
        raise ValueError(f"{name}: non-finite BF16 weight")
    packed = np.ascontiguousarray(words.transpose(0, 1, 3, 2, 4))
    np.testing.assert_array_equal(packed.transpose(0, 1, 3, 2, 4), words)
    filename = f"{name}.bf16"
    packed.tofile(args.directory / filename)
    fingerprints.append(f"{hashlib.sha256(memoryview(packed).cast('B')).hexdigest()}  {filename}")
with args.model.open("rb") as model:
    digest = hashlib.file_digest(model, "sha256").hexdigest()
(args.directory / "model.sha256").write_text(digest + "\n")
(args.directory / "sidecars.sha256").write_text("\n".join(fingerprints) + "\n")
