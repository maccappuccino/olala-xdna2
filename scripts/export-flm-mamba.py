"""Export an experimental FastFlowLM Olala Mamba projection bundle."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory
import shutil

import aie.iron as iron
from aie.iron.device import NPU2
from gguf import GGMLQuantizationType, GGUFReader
from iron.common import Precision
from iron.operators.flm import ProjectionGEMM
from ml_dtypes import bfloat16
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compact", action="store_true", help="pad to one 64-channel block rather than an array wave")
    parser.add_argument("--resident-a", action="store_true")
    parser.add_argument("--mixer-output", action="store_true", help="export the M128 Mamba mixer output")
    parser.add_argument("--tokens", type=int, choices=(128, 256, 512), default=512)
    args = parser.parse_args()
    if args.compact and args.resident_a:
        parser.error("--compact and --resident-a are mutually exclusive")
    if args.tokens == 128 and (args.compact or args.resident_a):
        parser.error("the dedicated 128-token image uses the standard weight packing")
    if args.mixer_output and args.tokens != 128:
        parser.error("--mixer-output requires --tokens 128")
    tensors = {tensor.name: tensor for tensor in GGUFReader(args.model).tensors}
    layers = sorted(int(m[1]) for name in tensors
                    if (m := re.fullmatch(r"blk\.(\d+)\.ssm_in\.weight", name)))
    if len(layers) != 29:
        raise ValueError(f"expected 29 Olala Mamba layers, found {len(layers)}")
    args.directory.mkdir()
    width = 7360 if args.compact else 7680
    name = "mamba-flm-compact" if args.compact else "mamba-flm"
    variant = TemporaryDirectory(prefix="flm-resident-export-") if args.resident_a else nullcontext()
    with variant as temporary, iron.set_current_device(NPU2()):
        if args.resident_a:
            override = run_path(str(Path(__file__).with_name("flm-pack-a-l1.py")))["packed_a_source"]
            context = override(Path(temporary), resident_m=args.tokens, resident_c_depth=1 if args.tokens == 512 else 2)
            name = "mamba-flm-resident-a"
        elif args.tokens == 128:
            short = run_path(str(Path(__file__).with_name("flm-short-shape.py")))
            context = short["short_projection_layout"](4)
        else:
            context = nullcontext()
        with context:
            if args.mixer_output:
                op = ProjectionGEMM(M=128, K=3072, N=1536, precision=Precision.MEDIUM,
                                    bfp16_b=True, ct_k=128)
                export_mixer_output(args.directory, op, tensors, layers)
                return
            op = ProjectionGEMM(M=args.tokens, K=1536, N=width, precision=Precision.MEDIUM,
                                bfp16_b=True, tile_n=48 if args.resident_a and args.tokens == 512 else None,
                                ct_k=128 if args.tokens == 128 else None)
            if args.resident_a and (op.resolved().ct_k != (256 if args.tokens == 512 else 128) or op.resolved().rows != 4):
                raise RuntimeError("unexpected resident A bundle geometry")
            export(args, op, name, width, tensors, layers)


def export_mixer_output(directory, op, tensors, layers):
    artifacts = op.compile()
    if artifacts.full_elf or artifacts.insts is None or len(artifacts.designs) != 1:
        raise RuntimeError("expected a single static FastFlowLM output program")
    for layer in layers:
        tensor = tensors[f"blk.{layer}.attn_output.weight"]
        if tensor.tensor_type != GGMLQuantizationType.BF16 or tuple(tensor.shape) != (3072, 1536):
            raise ValueError(f"unexpected tensor type or shape for {tensor.name}")
        weights = tensor.data.view(bfloat16).reshape(1536, 3072)
        op.pack_b(weights.T).tofile(directory / f"layer-{layer}.bfp16")
    shutil.copyfile(artifacts.image, directory / "mamba-flm-out-128.xclbin")
    shutil.copyfile(artifacts.insts, directory / "mamba-flm-out-128.txn")


def export(args, op, name, width, tensors, layers):
    artifacts = op.compile()
    if artifacts.full_elf or artifacts.insts is None or len(artifacts.designs) != 1:
        raise RuntimeError("expected a single static FastFlowLM program")
    for layer in layers:
        combined = np.zeros((width, 1536), dtype=bfloat16)
        for suffix, start, end in (("ssm_in", 0, 6288), ("ssm_in_dyn", 6288, 7344)):
            tensor = tensors[f"blk.{layer}.{suffix}.weight"]
            if tensor.tensor_type != GGMLQuantizationType.BF16 or tuple(tensor.shape) != (1536, end - start):
                raise ValueError(f"unexpected tensor type or shape for {tensor.name}")
            combined[start:end] = tensor.data.view(bfloat16).reshape(end - start, 1536)
        op.pack_b(combined.T).tofile(args.directory / f"layer-{layer}.bfp16")
    shutil.copyfile(artifacts.image, args.directory / f"{name}-{args.tokens}.xclbin")
    shutil.copyfile(artifacts.insts, args.directory / f"{name}-{args.tokens}.txn")


if __name__ == "__main__":
    main()
