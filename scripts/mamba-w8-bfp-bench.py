"""Measure resident W8-to-native-BFP16 panel conversion against N7680's budget."""

import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import aie.iron as iron
from aie.iron import Buffer, CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.iron.kernels import fused_mm
from aie.utils import bfp
from ml_dtypes import bfloat16
import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "src/mamba_w8_bfp_panel.cc"
K = 128
N = 64
W8_BYTES = K * N + 2 * N
BFP_BYTES = K * N * 9 // 8


@iron.jit
def resident_decode(a: In, b: Out, *, repeats: CompileTime[int], pow2: CompileTime[bool]):
    w8 = np.ndarray[(K * N + N if pow2 else W8_BYTES,), np.dtype[np.int8]]
    bfp16 = np.ndarray[(BFP_BYTES,), np.dtype[np.uint8]]
    weights = ObjectFifo(w8, name="w8", depth=1)
    output = ObjectFifo(bfp16, name="bfp16", depth=1)
    decode = ExternalFunction("mamba_w8_bfp_panel", source_file=str(SOURCE), arg_types=[w8, bfp16],
                              compile_flags=["-O3", *(["-DMAMBA_W8_POW2"] if pow2 else [])])

    def core(src, dst, kernel):
        inp, out = src.acquire(1), dst.acquire(1)
        for _ in range_(repeats):
            kernel(inp, out)
        src.release(1)
        dst.release(1)

    worker = Worker(core, [weights.cons(), output.prod(), decode])

    def transfers(a, b, src, dst):
        src.fill(a)
        dst.drain(b, wait=True)

    runtime = Runtime(transfers, [w8, bfp16, weights.prod(), output.cons()])
    return Program(NPU2(), runtime, workers=[worker]).resolve_program()


def measure_decode(pow2=False):
    rng = np.random.default_rng(42)
    codes = rng.integers(-127, 128, (N // 8, K // 8, 8, 8), dtype=np.int8)
    scales = rng.uniform(.002, .008, N).astype(bfloat16)
    if pow2:
        shifts = np.ceil(np.log2(scales.astype(np.float32))).astype(np.int32)
        exponents = (shifts + 127 + 6).astype(np.uint8)
        packed = np.concatenate((codes.transpose(0, 1, 3, 2).ravel(), exponents.view(np.int8)))
        expected = np.ldexp(codes.astype(np.float32), shifts.reshape(N // 8, 1, 1, 8))
        expected = expected.transpose(0, 1, 3, 2).ravel()
    else:
        packed = np.concatenate((codes.ravel(), scales.view(np.int8)))
        values = (codes.astype(np.float32) * scales.astype(np.float32).reshape(N // 8, 1, 1, 8)).astype(bfloat16)
        values = values.transpose(0, 1, 3, 2).ravel().astype(np.float32)
        expected = bfp.decode(bfp.encode(values, rounding="conv_even"))
    src = iron.tensor(packed, device="npu")
    dst = iron.zeros((BFP_BYTES,), dtype=np.uint8, device="npu")
    for repeats in (16, 128, 16):
        for _ in range(3):
            resident_decode(src, dst, repeats=repeats, pow2=pow2)
        elapsed = []
        for _ in range(25):
            start = perf_counter_ns()
            resident_decode(src, dst, repeats=repeats, pow2=pow2)
            elapsed.append(perf_counter_ns() - start)
        actual = bfp.decode(dst.numpy())
        error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
        if not error < .005:
            raise RuntimeError(f"BFP16 decoded relative error is too large: {error}")
        print(json.dumps({"operator": "resident-w8-decode", "pow2": pow2, "repeats": repeats,
                          "median_ns": median(elapsed), "w8_bytes": packed.nbytes,
                          "bfp_bytes": BFP_BYTES, "relative_l2": error}), flush=True)


@iron.jit
def resident_matmul(a: In, b: In, c: Out, *, repeats: CompileTime[int], reuse: CompileTime[int],
                    w8: CompileTime[bool], pipeline: CompileTime[bool]):
    op = fused_mm(dim_m=64, dim_k=K, dim_n=N, band_m=32, chunk_k=K, out_chunk=512,
                  mmul_shape=(8, 8, 8), bfp16_b=True)
    a_type, b_type, out_type, *_ = op.arg_types()
    w8_type = np.ndarray[(K * N + N,), np.dtype[np.int8]]
    b_input = w8_type if w8 else b_type
    lhs = ObjectFifo(a_type, depth=1)
    rhs = ObjectFifo(b_input, depth=1)
    result = ObjectFifo(out_type, depth=1)
    decode = ExternalFunction("mamba_w8_bfp_panel", source_file=str(SOURCE), arg_types=[w8_type, b_type],
                              compile_flags=["-O3", "-DMAMBA_W8_POW2"]) if w8 else None

    def core(lhs, rhs, output, scratch, kernel, decode):
        a, b, c = lhs.acquire(1), rhs.acquire(1), output.acquire(1)
        for _ in range_(repeats):
            if w8:
                decode(b, scratch)
            for _ in range(reuse):
                kernel(a, scratch if w8 else b, c, 0, -8388608, 2139095040)
        lhs.release(1)
        rhs.release(1)
        output.release(1)

    if pipeline:
        panels = ObjectFifo(b_type, depth=2, name="decoded")

        def produce(rhs, panels, decode):
            packed = rhs.acquire(1)
            for _ in range_(repeats):
                decode(packed, panels.acquire(1))
                panels.release(1)
            rhs.release(1)

        def consume(lhs, panels, output, kernel):
            a, c = lhs.acquire(1), output.acquire(1)
            for _ in range_(repeats):
                b = panels.acquire(1)
                for _ in range(reuse):
                    kernel(a, b, c, 0, -8388608, 2139095040)
                panels.release(1)
            lhs.release(1)
            output.release(1)

        workers = [Worker(produce, [rhs.cons(), panels.prod(), decode], tile=Tile(0, 3)),
                   Worker(consume, [lhs.cons(), panels.cons(), result.prod(), op], tile=Tile(0, 2))]
    else:
        workers = [Worker(core, [lhs.cons(), rhs.cons(), result.prod(), Buffer(type=b_type) if w8 else None, op, decode])]

    def transfers(a, b, c, lhs, rhs, out):
        lhs.fill(a)
        rhs.fill(b)
        out.drain(c, wait=True)

    runtime = Runtime(transfers, [a_type, b_input, out_type, lhs.prod(), rhs.prod(), result.cons()])
    return Program(NPU2(), runtime, workers=workers).resolve_program()


def measure_native_reuse(overlap=False):
    rng = np.random.default_rng(42)
    a = rng.standard_normal((64, K), dtype=np.float32).astype(bfloat16)
    q = rng.integers(-127, 128, (N // 8, K // 8, 8, 8), dtype=np.int8)
    shifts = rng.integers(-9, -6, N, dtype=np.int32)
    exponents = (shifts + 133).astype(np.uint8)
    q_native = q.transpose(0, 1, 3, 2).copy()
    packed = np.concatenate((q_native.ravel(), exponents.view(np.int8)))
    blocks = np.empty((N // 8, K // 8, 8, 9), dtype=np.uint8)
    blocks[..., 0] = exponents.reshape(N // 8, 1, 8)
    blocks[..., 1:] = q_native.view(np.uint8)
    # Match the fused_mm A layout for a single K chunk.
    a_packed = a.reshape(8, 8, K // 8, 8).transpose(0, 2, 1, 3)
    left = iron.tensor(a_packed.copy().ravel(), device="npu")
    right = (iron.tensor(blocks.ravel(), device="npu"),
             iron.tensor(packed, device="npu"))
    out = iron.zeros((64 * N,), dtype=bfloat16, device="npu")
    for reuse in (2,) if overlap else (1, 2):
        expected = None
        layouts = ((False, False), (True, False), (True, True)) if overlap else ((False, False), (True, False))
        for w8, pipeline in layouts:
            settings = dict(repeats=32, reuse=reuse, w8=w8, pipeline=pipeline)
            for _ in range(3):
                resident_matmul(left, right[w8], out, **settings)
            samples = []
            for _ in range(25):
                start = perf_counter_ns()
                resident_matmul(left, right[w8], out, **settings)
                samples.append(perf_counter_ns() - start)
            actual = out.numpy().copy()
            if expected is None:
                if not np.any(actual):
                    raise RuntimeError("native BFP16 output was zero")
                expected = actual
            else:
                np.testing.assert_array_equal(actual, expected)
            print(json.dumps({"operator": "resident-fused-native-bfp16", "w8_input": w8,
                              "pipeline": pipeline,
                              "panels": 32, "reuse": reuse, "median_ns": median(samples)}), flush=True)
