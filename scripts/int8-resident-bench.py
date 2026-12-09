"""Measure resident INT8 MMUL on one AIE2P core, independently of repeated DDR fills."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import aie.iron as iron
from aie.dialects.aie import get_target_model
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
import numpy as np


@iron.jit
def resident_mmul(a: In, b: In, c: Out, *, passes: CompileTime[int],
                  cols: CompileTime[int], rows: CompileTime[int], frames: CompileTime[int],
                  depth: CompileTime[int]):
    path = Path(__file__).resolve().parents[1] / "src/int8_resident_mmul.cc"
    inputs = np.ndarray[(1024,), np.dtype[np.int8]]
    outputs = np.ndarray[(256,), np.dtype[np.int32]]
    sizes = (1024, 1024, 256 * rows)
    types = (inputs, inputs, outputs)
    dtypes = (np.dtype[np.int8], np.dtype[np.int8], np.dtype[np.int32])
    buses = [[ObjectFifo(np.ndarray[(size,), dtype], name=f"arg{arg}_col{col}", depth=depth)
              for col in range(cols)] for arg, (size, dtype) in enumerate(zip(sizes, dtypes))]
    memtiles = [Tile(col, 1) for col in range(cols)]
    shims = [Tile(col, 0) for col in range(cols)]
    streams = [[], [], []]
    for arg, (size, ty) in enumerate(zip(sizes, types)):
        for col, bus in enumerate(buses[arg]):
            if rows == 1:
                endpoints = [bus]
            elif arg == 2:
                endpoints = bus.prod().join([row * 256 for row in range(rows)],
                                            tile=memtiles[col], obj_types=[ty] * rows)
            else:
                shared = bus.cons().forward(tile=memtiles[col], obj_type=ty)
                endpoints = [shared] * rows
            streams[arg].extend(endpoints)
    matmul = ExternalFunction("int8_resident_mmul", source_file=str(path),
                              arg_types=[inputs, inputs, outputs],
                              compile_flags=["-O3", f"-DRESIDENT_PASSES={passes}"])

    def core(a, b, c, kernel):
        for _ in range_(frames):
            kernel(a.acquire(1), b.acquire(1), c.acquire(1))
            a.release(1)
            b.release(1)
            c.release(1)

    workers = [Worker(core, fn_args=[streams[0][i].cons(), streams[1][i].cons(),
                                    streams[2][i].prod(), matmul], tile=Tile(i // rows, 2 + i % rows))
               for i in range(cols * rows)]

    taps = [[TensorAccessPattern((cols, frames * size), col * frames * size,
                                [1, 1, 1, frames * size], [0, 0, 0, 1])
             for col in range(cols)] for size in sizes]

    def transfer(a, b, c, *handles):
        for col in range(cols):
            handles[col].fill(a, taps[0][col])
            handles[cols + col].fill(b, taps[1][col])
        for col in range(cols):
            handles[2 * cols + col].drain(c, taps[2][col], wait=True)

    host_types = [np.ndarray[(size * cols * frames,), dtype] for size, dtype in zip(sizes, dtypes)]
    runtime = Runtime(transfer, host_types
                      + [bus.prod(tile=shims[col]) for col, bus in enumerate(buses[0])]
                      + [bus.prod(tile=shims[col]) for col, bus in enumerate(buses[1])]
                      + [bus.cons(tile=shims[col]) for col, bus in enumerate(buses[2])])
    return Program(NPU2(), runtime, workers=workers).resolve_program()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--array", action="store_true", help="sweep the array using its reported geometry")
    mode.add_argument("--stream", action="store_true", help="measure 64 panels with single and double buffers")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    device = NPU2()
    target = get_target_model(device.resolve())
    columns = target.columns()
    compute_rows = target.rows() - 1 - target.get_num_mem_tile_rows()
    layouts = [(1, 1)]
    if args.array:
        layouts += [(1, compute_rows), (columns // 2, compute_rows), (columns, compute_rows)]
    if args.stream:
        layouts = [(columns, compute_rows)]
    frames = 64 if args.stream else 1
    panel_settings = ((1, 1), (1, 2), (64, 1), (64, 2), (1, 1)) if args.stream else (
        (1024, 1), (8192, 1), (16384, 1), (1024, 1))
    with iron.set_current_device(device):
        for cols, rows in dict.fromkeys(layouts):
            count = cols * rows
            panels = cols * frames
            a = rng.integers(-4, 5, size=(panels, 16, 64), dtype=np.int8)
            b = rng.integers(-4, 5, size=(panels, 64, 16), dtype=np.int8)
            expected = a.astype(np.int32) @ b.astype(np.int32)
            expected = expected.reshape(panels, 2, 8, 2, 8).transpose(0, 1, 3, 2, 4)
            expected = np.repeat(expected.reshape(panels, 1, 256), rows, axis=1).ravel()
            left = iron.tensor(a.reshape(panels, 2, 8, 8, 8).transpose(0, 3, 1, 2, 4).copy().ravel(), device="npu")
            right = iron.tensor(b.reshape(panels, 8, 8, 2, 8).transpose(0, 1, 3, 2, 4).copy().ravel(), device="npu")
            out = iron.zeros((count * frames * 256,), dtype=np.int32, device="npu")
            for passes, depth in panel_settings:
                settings = {"passes": passes, "cols": cols, "rows": rows, "frames": frames, "depth": depth}
                resident_mmul.specialize(**settings).compile()
                for _ in range(3):
                    resident_mmul(left, right, out, **settings)
                samples = []
                for _ in range(25):
                    start = perf_counter_ns()
                    resident_mmul(left, right, out, **settings)
                    samples.append(perf_counter_ns() - start)
                np.testing.assert_array_equal(out.numpy(), expected * passes)
                print(json.dumps({"columns": cols, "rows": rows, "tiles": count, "passes": passes,
                                  "frames": frames, "depth": depth,
                                  "median_ns": median(samples),
                                  "operations": 2 * 16 * 64 * 16 * passes * count * frames, "exact": True}), flush=True)


if __name__ == "__main__":
    main()
