"""Verify native INT8 and packed INT4 arithmetic on AIE2P at Olala's input width."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import aie.iron as iron
from aie.iron import CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.device import NPU2
import numpy as np


KERNEL = Path(__file__).resolve().parents[1] / "src/quantized_mmul_tile.cc"
WIDTH = 1536


@iron.jit
def mmul_tile(a: In, b: In, c: Out, *, int4: CompileTime[bool]):
    rows, cols = (4, 16) if int4 else (8, 8)
    types = [
        np.ndarray[(rows * WIDTH,), np.dtype[np.int8]],
        np.ndarray[(WIDTH * cols // (2 if int4 else 1),), np.dtype[np.int8]],
        np.ndarray[(rows * cols,), np.dtype[np.int32]],
    ]
    left, right, result = [ObjectFifo(ty, name=name, depth=1)
                           for ty, name in zip(types, ("activation", "weight", "result"))]
    kernel = ExternalFunction("quantized_mmul_tile", source_file=str(KERNEL), arg_types=types,
                              compile_flags=["-O3", *(["-DPACKED_INT4"] if int4 else [])])

    def core(lhs, rhs, output, matmul):
        matmul(lhs.acquire(1), rhs.acquire(1), output.acquire(1))
        lhs.release(1)
        rhs.release(1)
        output.release(1)

    worker = Worker(core, fn_args=[left.cons(), right.cons(), result.prod(), kernel])

    def transfer(a, b, c, lhs, rhs, output):
        lhs.fill(a)
        rhs.fill(b)
        output.drain(c, wait=True)

    runtime = Runtime(transfer, types + [left.prod(), right.prod(), result.cons()])
    return Program(NPU2(), runtime, workers=[worker]).resolve_program()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    results = {}
    with iron.set_current_device(NPU2()):
        for int4 in (False, True):
            mmul_tile.specialize(int4=int4).compile()
            if args.compile_only:
                continue
            rows, inner, cols = (4, 16, 16) if int4 else (8, 8, 8)
            for vector in range(3):
                a = rng.integers(-128, 128, (rows, WIDTH), dtype=np.int8)
                bound = 8 if int4 else 128
                b = rng.integers(-bound, bound, (WIDTH, cols), dtype=np.int8)
                a_blocks = a.reshape(rows, -1, inner).transpose(1, 0, 2).copy().ravel()
                b_blocks = b.ravel()
                if int4:
                    nibbles = b_blocks.view(np.uint8) & 15
                    b_blocks = (nibbles[::2] | nibbles[1::2] << 4).view(np.int8)
                left = iron.tensor(a_blocks, device="npu")
                right = iron.tensor(b_blocks, device="npu")
                result = iron.zeros((rows * cols,), dtype=np.int32, device="npu")
                mmul_tile(left, right, result, int4=int4)
                np.testing.assert_array_equal(result.numpy().reshape(rows, cols),
                                              a.astype(np.int32) @ b.astype(np.int32))
                if vector == 0:
                    timings = []
                    for _ in range(25):
                        begin = perf_counter_ns()
                        mmul_tile(left, right, result, int4=int4)
                        timings.append((perf_counter_ns() - begin) / 1000)
                    results["int8_x_int4" if int4 else "int8_x_int8"] = {
                        "median_us": median(timings), "shape": [rows, WIDTH, cols],
                        "activation_bytes": a_blocks.nbytes, "weight_bytes": b_blocks.nbytes,
                    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
