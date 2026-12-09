"""Compile a two-row Olala projection with local B/C wave consumers."""

import argparse
from inspect import getsource
from pathlib import Path
from runpy import run_path
import shutil
from textwrap import dedent
from unittest.mock import patch

import aie.iron as iron
from aie.dialects._aie_enum_gen import AIETileType
from aie.iron import Buffer, ExternalFunction, ObjectFifo, Program, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from iron.common import Precision
from iron.common.design.design import BuiltArray, OperatorDesign
from iron.operators.flm.gemm import op
from ml_dtypes import bfloat16
import numpy as np


@iron.jit(aiecc_flags=["--reclaim-runtime-bds"])
def local_projection(a: iron.In, b: iron.In, c: iron.Out, *, normalize: iron.CompileTime[bool],
                     prune_low: iron.CompileTime[bool] = False):
    shape = np.ndarray[(64 * 64,), np.dtype[bfloat16]]
    source = str(Path(__file__).resolve().parents[1] / "src/mamba_bc_waves.cc")

    def kernel(name, arguments):
        return ExternalFunction(name, source_file=source, arg_types=[shape] * arguments,
                                compile_flags=["-O3", "-DMAMBA_BC_EPSILON=1.0e-6f",
                                               f"-DENABLE_{name.removeprefix('mamba_bc_').upper()}"])

    forward = kernel("mamba_bc_forward", 2)
    retain = kernel("mamba_bc_retain", 3)
    retain_local = kernel("mamba_bc_retain_local", 2)
    upper = kernel("mamba_bc_upper_rms", 3)
    consumers = []

    def passthrough(raw, out, copy):
        for _ in range_(15):
            copy(raw.acquire(1), out.acquire(1))
            out.release(1)
            raw.release(1)

    def consume(raw, out, low, save, rms, copy):
        if prune_low:
            save(raw.acquire(1), low)
        else:
            save(raw.acquire(1), out.acquire(1), low)
            out.release(1)
        raw.release(1)
        rms(raw.acquire(1), out.acquire(1), low)
        out.release(1)
        raw.release(1)
        for _ in range_(13):
            copy(raw.acquire(1), out.acquire(1))
            out.release(1)
            raw.release(1)

    def attach(column, half, raw):
        tile = Tile(column, 4 + half)
        output = ObjectFifo(shape, name=f"bc_out_{column}_{half}", depth=2)
        ports = [raw.cons(depth=1), output.prod()]
        if normalize:
            save = retain_local if prune_low else retain
            consumers.append(Worker(consume, [*ports, Buffer(shape, tile=tile), save, upper, forward], tile=tile))
        else:
            consumers.append(Worker(passthrough, [*ports, forward], tile=tile))
        return output

    counts = dict.fromkeys((AIETileType.ShimNOCTile, AIETileType.MemTile, AIETileType.CoreTile), 0)

    def place(col=None, row=None, *, tile_type=None, **options):
        if col is None:
            index = counts[tile_type]
            counts[tile_type] += 1
            if tile_type == AIETileType.CoreTile:
                col, row = index % 8, 2 + index // 8
            else:
                col, row = index, int(tile_type == AIETileType.MemTile)
        return Tile(col, row, tile_type=tile_type, **options)

    short_layout = run_path(str(Path(__file__).with_name("flm-short-shape.py")))["short_projection_layout"]
    build = dedent(getsource(op.ProjectionGEMM.build))
    hook = "c_l2l3_fifos.append((c, of_c))"
    if build.count(hook) != 1:
        raise RuntimeError("FastFlowLM SDK changed around the C FIFO")
    build = build.replace(hook, "c_l2l3_fifos.append((c, attach(c, h, of_c)))")
    namespace = {}
    with iron.set_current_device(NPU2()), short_layout(2):
        exec(compile(build, op.__file__, "exec"), {**vars(op), "attach": attach, "Tile": place}, namespace)
        sequence = op.ProjectionGEMM.sequence
        if prune_low:
            source = dedent(getsource(sequence))
            hook = "for c in range(active_cols):\n                last ="
            if source.count(hook) != 1:
                raise RuntimeError("FastFlowLM SDK changed around the C drain")
            source = source.replace(hook, "if bi == 0:\n                continue\n            " + hook)
            exec(compile(source, op.__file__, "exec"), vars(op), namespace)
            sequence = namespace["sequence"]
        with (patch.object(op.ProjectionGEMM, "build", namespace["build"]),
              patch.object(op.ProjectionGEMM, "sequence", sequence)):
            projection = op.ProjectionGEMM(M=128, K=1536, N=7680, precision=Precision.MEDIUM,
                                          bfp16_b=True, tile_n=64, ct_k=128)
            array = BuiltArray(OperatorDesign(projection, full_elf=False))
            for lane, endpoint in enumerate(array.op.A.handles):
                endpoint._shim_tile = Tile(lane, 0)
            runtime = array.runtime(array, "local_bc_waves")
            return Program(NPU2(), runtime, workers=[*array.workers, *consumers]).resolve_program()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prune-low", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True)
    for name in (("rms-pruned",) if args.prune_low else ("forward", "rms")):
        image, txn = local_projection.specialize(normalize=name != "forward", prune_low=args.prune_low).compile()
        shutil.copyfile(image, args.directory / f"{name}.xclbin")
        shutil.copyfile(txn, args.directory / f"{name}.txn")
