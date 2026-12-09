"""Export an array program for the recurrent step of all 48 Olala heads."""

import argparse
from pathlib import Path
import shutil

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "src/mamba_state_tile.cc"


@iron.jit
def decode_state(initial: In, inputs: In, result: Out, *, count: CompileTime[int],
                 tile_rows: CompileTime[int], movement_only: CompileTime[bool],
                 external_gates: CompileTime[bool], direct_state: CompileTime[bool],
                 fused_readout: CompileTime[bool]):
    # Equal input/output pitches let consecutive dispatches alternate BOs.
    state = 128 * tile_rows + 4 * (128 + tile_rows)
    output = state + 4 * tile_rows
    input_size = 16 + 4 * (2 * 128 + tile_rows)
    if external_gates:
        input_size += 8 * tile_rows
    tiles = 48 * 64 // tile_rows
    row_sizes = (output, input_size, output)
    types = [np.ndarray[(size,), np.dtype[np.float32]] for size in row_sizes]
    columns = min(count, 8)
    fanout = count // columns
    buses = [[ObjectFifo(np.ndarray[(size * fanout,), np.dtype[np.float32]],
                        name=f"arg{arg}_column{column}", depth=1)
              for column in range(columns)] for arg, size in enumerate(row_sizes)]
    if fanout == 1:
        streams = buses
    else:
        streams = [[], [], []]
        for arg, (size, ty) in enumerate(zip(row_sizes, types)):
            offsets = [i * size for i in range(fanout)]
            for col in range(columns):
                bus = buses[arg][col]
                tile = Tile(col, 1)
                if arg == 2:
                    endpoints = bus.prod().join(offsets, tile=tile, obj_types=[ty] * fanout)
                else:
                    endpoints = bus.cons().split(offsets, tile=tile, obj_types=[ty] * fanout)
                streams[arg].extend(endpoints)
    flags = ["-DSTEPS=1", "-DKEY_WIDTH=128", f"-DVALUE_WIDTH={tile_rows}", "-DVECTOR", "-O3"]
    if movement_only:
        flags.append("-DMOVEMENT_ONLY")
    if external_gates:
        flags.append("-DEXTERNAL_GATES")
    if direct_state:
        flags.append("-DDIRECT_STATE")
    if fused_readout:
        flags.append("-DFUSED_READOUT")
    kernel = ExternalFunction("mamba_state_tile", source_file=str(SOURCE), arg_types=types,
                              compile_flags=flags)

    def core(prev, src, dst, update):
        for _ in range_(tiles // count):
            update(prev.acquire(1), src.acquire(1), dst.acquire(1))
            prev.release(1)
            src.release(1)
            dst.release(1)

    workers = [Worker(core, fn_args=[streams[0][w].cons(), streams[1][w].cons(),
                                     streams[2][w].prod(), kernel],
                      tile=Tile(w // fanout, 2 + w % fanout)) for w in range(count)]
    rows = tiles // columns
    taps = [[TensorAccessPattern((tiles, size), w * rows * size,
                                 [1, 1, rows, size], [0, 0, size, 1])
             for w in range(columns)] for size in row_sizes]

    def sequence(prev, src, dst, *handles):
        for w in range(columns):
            handles[w].fill(prev, taps[0][w])
            handles[columns + w].fill(src, taps[1][w])
        for w in range(columns):
            handles[2 * columns + w].drain(dst, taps[2][w], wait=True)

    full_types = [np.ndarray[(tiles * size,), np.dtype[np.float32]] for size in row_sizes]
    runtime = Runtime(sequence, full_types + [fifo.prod(tile=Tile(col, 0)) for col, fifo in enumerate(buses[0])]
                      + [fifo.prod(tile=Tile(col, 0)) for col, fifo in enumerate(buses[1])]
                      + [fifo.cons(tile=Tile(col, 0)) for col, fifo in enumerate(buses[2])])
    return Program(NPU2(), runtime, workers=workers).resolve_program()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, choices=(4, 8, 16, 24, 32), default=8)
    parser.add_argument("--tile-rows", type=int, choices=(16, 32), default=16)
    parser.add_argument("--movement-only", action="store_true")
    parser.add_argument("--external-gates", action="store_true")
    parser.add_argument("--direct-state", action="store_true")
    parser.add_argument("--fused-readout", action="store_true")
    args = parser.parse_args()
    with iron.set_current_device(NPU2()):
        image, transaction = decode_state.specialize(count=args.workers, tile_rows=args.tile_rows,
                                                     movement_only=args.movement_only,
                                                     external_gates=args.external_gates,
                                                     direct_state=args.direct_state,
                                                     fused_readout=args.fused_readout).compile()
    args.directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(image, args.directory / "decode-state.xclbin")
    shutil.copyfile(transaction, args.directory / "decode-state.txn")


if __name__ == "__main__":
    main()
