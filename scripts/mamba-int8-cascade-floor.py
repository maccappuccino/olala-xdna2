"""Exercise a full Olala-shaped split-K transport and epilogue without MMUL."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import aie.iron as iron
from aie.dialects.aie import get_target_model
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CascadeFlow, CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16
import numpy as np


T = 64
K = 96
RECORD = T * (K + 4)
ROOT = Path(__file__).resolve().parents[1]


@iron.jit
def cascade_floor(a: In, b: In, c: Out, *, cols: CompileTime[int], pairs: CompileTime[int],
                  m_blocks: CompileTime[int], n_blocks: CompileTime[int], half_k: CompileTime[int],
                  compact: CompileTime[bool], fused: CompileTime[bool]):
    rows = 2 * pairs
    panel = np.ndarray[(RECORD,), np.dtype[np.int8]]
    window = half_k * RECORD
    a_lane_size = m_blocks * window
    b_lane_size = n_blocks * 2 * window
    c_lane_size = n_blocks * m_blocks * pairs * T * T
    full_a = np.ndarray[(a_lane_size,), np.dtype[np.int8]]
    full_b = np.ndarray[(2 * window,), np.dtype[np.int8]]
    tile_c = np.ndarray[(T * T,), np.dtype[bfloat16]]
    combined_c = np.ndarray[(pairs * T * T,), np.dtype[bfloat16]]
    partial = np.ndarray[(T * T,), np.dtype[np.int32]]
    tag = np.ndarray[(1,), np.dtype[np.int32]]

    mem = [Tile(i, 1) for i in range(cols)]
    shim = [Tile(i, 0) for i in range(cols)]
    a_cols = [r * cols // rows for r in range(rows)]
    lhs = [ObjectFifo(full_a, depth=1, name=f"a_{r}") for r in range(rows)]
    rhs = [ObjectFifo(full_b, depth=2, name=f"b_{i}") for i in range(cols)]
    out = [ObjectFifo(combined_c, depth=2, name=f"c_{i}") for i in range(cols)]
    a_core = [fifo.cons().forward(tile=mem[col], obj_type=panel, depth=2, repeat_count=n_blocks)
              for fifo, col in zip(lhs, a_cols)]
    b_core = [fifo.cons().split([0, window], tile=mem[i], obj_types=[panel] * 2,
                               repeat_counts=[m_blocks // 2] * 2)
              for i, fifo in enumerate(rhs)]
    c_core = [fifo.prod().join([p * T * T for p in range(pairs)], tile=mem[i], obj_types=[tile_c] * pairs)
              for i, fifo in enumerate(out)]

    def kernel(name, types):
        return ExternalFunction(f"floor_{name}", source_file=str(ROOT / "src/mamba_int8_cascade_floor.cc"),
                                arg_types=types, compile_flags=["-O3", f"-DFLOOR_{name.upper()}",
                                                                *(["-DFLOOR_COMPACT"] if compact else [])])

    clear = kernel("clear", [tag])
    touch = kernel("touch", [panel, panel, tag])
    send = kernel("send", [tag])
    receive = kernel("finish", [panel, panel, tag, tile_c]) if fused else kernel("receive", [tag, partial])
    finish = ExternalFunction("mamba_int8_finish", source_file=str(ROOT / "src/mamba_int8_projection.cc"),
                              arg_types=[panel, panel, partial, tile_c],
                              compile_flags=["-O3", "-DMAMBA_FINISH", f"-DMAMBA_K_PANEL={K}"])

    def core(a, b, out, tags, scratch, clear, touch, transfer, finish):
        for _ in range_(n_blocks * m_blocks // 2):
            for value in tags:
                clear(value)
            for _ in range_(half_k - 1):
                right = b.acquire(1)
                for value in tags:
                    touch(a.acquire(1), right, value)
                    a.release(1)
                b.release(1)
            right = b.acquire(1)
            for value in tags:
                left = a.acquire(1)
                touch(left, right, value)
                if out is None:
                    transfer(value)
                elif fused:
                    transfer(left, right, value, out.acquire(1))
                    out.release(1)
                else:
                    transfer(value, scratch)
                    finish(left, right, scratch, out.acquire(1))
                    out.release(1)
                a.release(1)
            b.release(1)

    workers = []
    for i in range(cols):
        for p in range(pairs):
            stages = []
            for half in range(2):
                args = [a_core[p * 2 + half].cons(), b_core[i][half].cons(),
                        c_core[i][p].prod() if half == 0 else None,
                        [Buffer(type=tag), Buffer(type=tag)],
                        Buffer(type=partial) if half == 0 and not fused else None,
                        clear, touch, receive if half == 0 else send, finish if half == 0 and not fused else None]
                stages.append(Worker(core, args, tile=Tile(i, 2 + p * 2 + half)))
            CascadeFlow(stages[1], stages[0])
            workers.extend(stages)

    def transfer_lane(handle, operand, count, size, lane, drain=False):
        tap = TensorAccessPattern((count, size), lane * size, [1, 1, 1, size], [0, 0, 0, 1])
        if drain:
            handle.drain(operand, tap, wait=True)
        else:
            handle.fill(operand, tap)

    def transfers(a, b, c, *handles):
        for r in range(rows):
            transfer_lane(handles[r], a, rows, a_lane_size, r)
        for i in range(cols):
            transfer_lane(handles[rows + i], b, cols, b_lane_size, i)
        for i in range(cols):
            transfer_lane(handles[rows + cols + i], c, cols, c_lane_size, i, drain=True)

    host = [np.ndarray[(rows * a_lane_size,), np.dtype[np.int8]],
            np.ndarray[(cols * b_lane_size,), np.dtype[np.int8]],
            np.ndarray[(cols * c_lane_size,), np.dtype[bfloat16]]]
    runtime = Runtime(transfers, host + [f.prod(tile=shim[i]) for f, i in zip(lhs, a_cols)]
                      + [f.prod(tile=shim[i]) for i, f in enumerate(rhs)]
                      + [f.cons(tile=shim[i]) for i, f in enumerate(out)])
    return Program(NPU2(), runtime, workers=workers).resolve_program()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compact-cascade", action="store_true",
                      help="send only one vector per tile in the transport control")
    mode.add_argument("--fused-epilogue", action="store_true")
    args = parser.parse_args()
    device = NPU2()
    target = get_target_model(device.resolve())
    cols = target.columns()
    rows = target.rows() - 1 - target.get_num_mem_tile_rows()
    m, k, n = 512, 1536, 7680
    pairs = rows // 2
    m_blocks, n_blocks, half_k = m // (pairs * T), n // (T * cols), k // (2 * K)
    if rows % 2 or cols < rows or m_blocks % 2 or m % (pairs * T) or n % (T * cols):
        raise SystemExit("geometry does not divide the split-K transport")
    rng = np.random.default_rng(42)
    a = rng.integers(-64, 64, (pairs, 2, m_blocks, half_k, RECORD), dtype=np.int8)
    b = rng.integers(-64, 64, (cols, n_blocks, 2, half_k, RECORD), dtype=np.int8)
    scale_a = np.exp2(rng.integers(-4, 0, (pairs, m_blocks, T))).astype("<f4")
    scale_b = np.exp2(rng.integers(-4, 0, (cols, n_blocks, T))).astype("<f4")
    a[..., T * K:] = scale_a.view(np.int8)[:, None, :, None, :]
    b[..., T * K:] = scale_b.view(np.int8)[:, :, None, None, :]
    sums_a = a[..., 0].sum(axis=(1, 3))
    sums_b = b[..., 0].sum(axis=(-1, -2))
    sums = sums_b[:, :, None, None] + sums_a.T[None, None]
    expected = (sums[..., None, None] * scale_b[:, :, None, None, None, :]
                * scale_a.transpose(1, 0, 2)[None, None, :, :, :, None]).astype(bfloat16)
    a = a.reshape(pairs, 2, m_blocks // 2, 2, half_k, RECORD).transpose(0, 1, 2, 4, 3, 5)
    settings = dict(cols=cols, pairs=pairs, m_blocks=m_blocks, n_blocks=n_blocks,
                    half_k=half_k, compact=args.compact_cascade, fused=args.fused_epilogue)
    with iron.set_current_device(device):
        left = iron.tensor(a.copy().ravel(), device="npu")
        right = iron.tensor(b.ravel(), device="npu")
        output = iron.zeros((m * n,), dtype=bfloat16, device="npu")
        cascade_floor.specialize(**settings).compile()
        for _ in range(3):
            cascade_floor(left, right, output, **settings)
        times = []
        for _ in range(25):
            start = perf_counter_ns()
            cascade_floor(left, right, output, **settings)
            times.append(perf_counter_ns() - start)
        actual = output.numpy().reshape(cols, n_blocks, m_blocks, pairs, T, T)
        np.testing.assert_array_equal(actual, expected)
    print(json.dumps({"shape": [m, k, n], "tiles": rows * cols, "output_routes": cols * pairs,
                      "checked_outputs": m * n, "median_us": median(times) / 1000,
                      "fused_epilogue": args.fused_epilogue,
                      "cascade_bytes": m * n * 4 // (T * T // 16 if args.compact_cascade else 1),
                      "activation_bytes": left.nbytes_alloc(), "weight_bytes": right.nbytes_alloc(),
                      "output_bytes": output.nbytes_alloc()}))


if __name__ == "__main__":
    main()
