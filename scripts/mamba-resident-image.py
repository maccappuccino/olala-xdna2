"""Build a single Olala M128 PDI with independent spatial projection and recurrence."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

import aie.iron as iron
from aie.dialects._aie_enum_gen import AIETileType
from aie.iron import CompileTime, DeviceConfiguration, Packet, Port, Program, Transport
from aie.iron.dataflow.objectfifo import ObjectFifoHandle
from aie.iron.device import NPU2, NPU2Col4, Tile
from aie.utils.compile.jit.compilabledesign import CompilableDesign
from aie.utils.trace.events import CoreEvent
from gguf import GGUFReader
from iron.common import Precision
from iron.common.design.design import BuiltArray, OperatorDesign
from iron.operators.flm.gemm import op
from ml_dtypes import bfloat16
import numpy as np


SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
LANES = 4
ENTRY_NAMES = ("wi", "rec", "wo")
SHORT = run_path(str(SCRIPTS / "flm-short-shape.py"))["short_projection_layout"]
RECURRENCE = run_path(str(SCRIPTS / "mamba-wave-packed.py"))["recurrence_resources"]
FLAGS = ["--reclaim-runtime-bds", "--xclbin-kernel-name=MLIR_AIE"]


def projection(k, n, tokens=128):
    return op.ProjectionGEMM(M=tokens, K=k, N=n, precision=Precision.MEDIUM,
                            bfp16_b=True, tile_n=64, ct_k=128)


def resident_program(entry: CompileTime[str], waves: CompileTime[int], trace_size: CompileTime[int] = 0,
                     trace_tiles: CompileTime[tuple] = (), trace_spare: CompileTime[bool] = False,
                     projection_columns: CompileTime[int] = LANES, cycles: CompileTime[str] = "",
                     projection_batches: CompileTime[tuple] = (), local_recurrence: CompileTime[bool] = False):
    counts = Counter()
    spill_a = projection_columns == 2 and not trace_spare and not local_recurrence
    if trace_spare:
        projection_columns = 2
    a_columns = (0, 5, 1, 7) if spill_a else (0, 1, 3, 4) if projection_columns == 6 else tuple(range(LANES))
    rows = 2 if local_recurrence else 4
    if local_recurrence:
        a_columns = (0, 1)
    a_placement = iter(a_columns)
    large = {}
    forward = ObjectFifoHandle.forward
    projection_device = NPU2() if spill_a or projection_columns == 6 else NPU2Col4()

    def place_activation(handle, *args, **kwargs):
        # A is the only forward in the FastFlow projection. Spread its four
        # row streams across four MemTiles to stay within six input channels.
        return forward(handle, *args, **(kwargs | {"tile": Tile(next(a_placement), 1)}))

    def place(col=None, row=None, *, tile_type=None, **options):
        if col is None:
            index = counts[tile_type]
            counts[tile_type] += 1
            if tile_type == AIETileType.CoreTile:
                col, row = index % projection_columns, 2 + index // projection_columns
            else:
                col, row = index, int(tile_type == AIETileType.MemTile)
        if not 0 <= col < projection_columns:
            raise ValueError(f"FastFlowLM projection escaped {projection_columns} columns: {col}")
        return Tile(col, row, tile_type=tile_type, **options)

    fused_mm = op.fused_mm

    def projection_markers(**kwargs):
        return fused_mm(**kwargs, step_markers=True)

    resolve = op.ProjectionGEMM.resolve

    def resolve_columns(operator, dev):
        layout = resolve(operator, dev)
        return layout.replace(cols=projection_columns)

    build = projection_markers if trace_size else fused_mm
    with (iron.set_current_device(projection_device), SHORT(rows), patch.object(op, "Tile", place),
          patch.object(op, "fused_mm", build), patch.object(op.ProjectionGEMM, "resolve", resolve_columns),
          patch.object(ObjectFifoHandle, "forward", place_activation if spill_a else forward)):
        wi = BuiltArray(OperatorDesign(projection(1536, 7680), full_elf=False))
        counts.clear()
        a_placement = iter(a_columns)
        wo = BuiltArray(OperatorDesign(projection(3072, 1536), full_elf=False))
        for tokens in projection_batches:
            for role, k, n in (("wi", 1536, 7680), ("wo", 3072, 1536)):
                counts.clear()
                a_placement = iter(a_columns)
                large[f"{role}{tokens}"] = BuiltArray(OperatorDesign(projection(k, n, tokens), full_elf=False))
    for column, endpoint in zip(a_columns, wi.op.A.handles, strict=True):
        endpoint._shim_tile = Tile(column, 0)
    recurrence_columns = LANES if trace_spare else 8 - projection_columns
    recurrence_offset = LANES if trace_spare else projection_columns
    if local_recurrence:
        shared_activation = wi.op.A.handles[1]
        shared_activation._end_port = Port.dma(1)
        shared_activation._object_fifo._transport = Transport.dma(packet=Packet(id=1))
        rec, rec_workers = RECURRENCE(waves, 12, name="rec", stage="local-mixer")
    else:
        shared_activation = None
        rec, rec_workers = RECURRENCE(waves, recurrence_columns, recurrence_offset, name="rec",
                                      trace=bool(trace_size), cycles=cycles)

    original_fill = ObjectFifoHandle.fill

    def fill_activation(handle, *args, **kwargs):
        if handle is shared_activation:
            kwargs["packet"] = (0, 1)
        return original_fill(handle, *args, **kwargs)

    # FastFlow accesses its scoped shape constants when building each runtime.
    with (iron.set_current_device(projection_device), SHORT(rows),
          patch.object(ObjectFifoHandle, "fill", fill_activation)):
        runtime = {"wi": wi.runtime(wi, "wi"), "rec": rec, "wo": wi.runtime(wo, "wo")}
        runtime.update({name: wi.runtime(array, name) for name, array in large.items()})
        device = DeviceConfiguration("main", NPU2(), workers=[*wi.workers, *rec_workers],
                                     runtimes=list(runtime.values()))
        if trace_size:
            workers = [worker for worker in (*wi.workers, *rec_workers)
                       if not trace_tiles or (worker.tile.col, worker.tile.row) in trace_tiles]
            if trace_tiles and len(workers) != len(trace_tiles):
                raise ValueError("trace tiles must identify distinct resident workers")
            device.enable_trace(trace_size, workers=workers, egress_shim_col=3 if trace_spare else 7,
                                coretile_events=[CoreEvent.INSTR_EVENT_0, CoreEvent.INSTR_EVENT_1,
                                                 CoreEvent.LOCK_STALL, CoreEvent.MEMORY_STALL])
        return Program.compose([device], entry=runtime[entry]).resolve_program()


def check_weights(model, input_bundle, output_bundle):
    tensors = {tensor.name: tensor for tensor in GGUFReader(model).tensors}

    def matrix(name, shape):
        return tensors[f"blk.0.{name}.weight"].data.view(bfloat16).reshape(shape)

    wi = np.zeros((7680, 1536), dtype=bfloat16)
    wi[:6288] = matrix("ssm_in", (6288, 1536))
    wi[6288:7344] = matrix("ssm_in_dyn", (1056, 1536))
    wo = matrix("attn_output", (1536, 3072))
    with iron.set_current_device(NPU2Col4()), SHORT(4):
        for k, n, weights, bundle in ((1536, 7680, wi, input_bundle), (3072, 1536, wo, output_bundle)):
            packed = projection(k, n).pack_b(weights.T)
            if packed.tobytes() != (bundle / "layer-0.bfp16").read_bytes():
                raise ValueError(f"4-column EBS8 weights changed for M128 K{k} N{n}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input-bundle", type=Path, required=True)
    parser.add_argument("--output-bundle", type=Path, required=True)
    parser.add_argument("--waves", choices=(2, 4, 6), type=int, default=4)
    parser.add_argument("--projection-columns", choices=(2, 4, 6), type=int, default=4)
    parser.add_argument("--emit-only", action="store_true")
    parser.add_argument("--trace-size", type=int, default=0, help="bytes in the diagnostic AIE trace BO")
    parser.add_argument("--trace-tile", action="append", nargs=2, type=int, default=[], metavar=("COL", "ROW"))
    parser.add_argument("--trace-spare", action="store_true", help="reserve columns 2 and 3 for the trace route")
    parser.add_argument("--cycles", nargs="?", const="both", default="", choices=("both", "qk", "transport"),
                        help="sample Q/K and recurrence via the carry output, or verify its transport with synthetic ticks")
    parser.add_argument("--projection-batch", action="append", choices=(256, 512), type=int, default=[])
    parser.add_argument("--local-recurrence", action="store_true", help="use the 12-head L1 recurrence")
    args = parser.parse_args()
    artifacts = args.artifacts.resolve()
    if not artifacts.is_relative_to(ROOT / ".work"):
        parser.error("--artifacts must be below .work")
    artifacts.mkdir(parents=True, exist_ok=True)
    check_weights(args.model, args.input_bundle, args.output_bundle)
    trace_tiles = tuple(map(tuple, args.trace_tile))
    if args.trace_spare and not args.trace_size:
        parser.error("--trace-spare requires --trace-size")
    if args.trace_spare and args.projection_columns != 4:
        parser.error("--trace-spare applies to the four-column reference")
    if args.cycles and args.trace_size:
        parser.error("--cycles uses in-band metadata and does not require trace")
    if args.local_recurrence and (args.projection_columns != 2 or args.waves != 4 or args.cycles or args.trace_size):
        parser.error("--local-recurrence uses two projection columns and four untraced waves")
    lanes = 12 if args.local_recurrence else 8 - args.projection_columns
    if 48 % (lanes * args.waves):
        parser.error("the recurrence groups must cover exactly 48 heads")
    options = dict(waves=args.waves, trace_size=args.trace_size, trace_tiles=trace_tiles, trace_spare=args.trace_spare,
                   projection_columns=args.projection_columns, cycles=args.cycles,
                   projection_batches=tuple(sorted(set(args.projection_batch))), local_recurrence=args.local_recurrence)
    entries = ENTRY_NAMES + tuple(f"{role}{tokens}" for tokens in options["projection_batches"] for role in ("wi", "wo"))
    with iron.set_current_device(NPU2()):
        (artifacts / "resident.mlir").write_text(str(resident_program("wi", **options)))
        if args.emit_only:
            return
        image = CompilableDesign(resident_program, compile_kwargs={"entry": "wi", **options},
                                 aiecc_flags=FLAGS)
        image.compile(xclbin_path=artifacts / "resident.xclbin", inst_path=artifacts / "wi.txn")
        for name in entries[1:]:
            design = CompilableDesign(resident_program,
                                      compile_kwargs={"entry": name, **options},
                                      aiecc_flags=FLAGS, insts_only=True)
            design.compile(image=image, inst_path=artifacts / f"{name}.txn")
    paths = ["resident.xclbin", *(f"{name}.txn" for name in entries)]
    manifest = {"lanes": lanes, "waves": args.waves, "same_weights": True, "trace_size": args.trace_size,
                "trace_tiles": trace_tiles, "projection_columns": 2 if args.trace_spare else args.projection_columns,
                "cycles": args.cycles, "projection_batches": options["projection_batches"],
                "sha256": {name: sha256((artifacts / name).read_bytes()).hexdigest() for name in paths}}
    if args.local_recurrence:
        manifest["carry_out_stride"] = 1024
    (artifacts / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
