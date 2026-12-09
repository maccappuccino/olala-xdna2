"""Benchmark one batched Olala projection using BF16 IRON GEMM."""

import argparse
import json
import statistics
import time

import numpy as np
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
from gguf import GGUFReader, dequantize
from iron.common import Precision
from iron.operators import GEMM
from ml_dtypes import bfloat16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--tokens", type=int, choices=(64, 128, 256, 512), default=128)
    args = parser.parse_args()
    reader = GGUFReader(args.model)
    name = "blk.0.ffn_latent_up.weight"
    tensor = next(tensor for tensor in reader.tensors if tensor.name == name)
    weights = np.ascontiguousarray(dequantize(tensor.data, tensor.tensor_type), dtype=bfloat16)
    outputs, inputs = weights.shape
    activation = np.random.default_rng(42).standard_normal((args.tokens, inputs)).astype(bfloat16)
    op = GEMM(M=args.tokens, K=inputs, N=outputs, b_col_maj=True, precision=Precision.HIGHEST)
    op.compile()
    device_a, device_b = HRXTensor(activation), HRXTensor(weights)
    device_c = HRXTensor(op.C.host_shape, dtype=op.C.host_dtype)
    op(device_a, device_b, device_c)
    actual = device_c.numpy().astype(np.float32)
    cpu_a = activation.astype(np.float32)
    cpu_b = weights.astype(np.float32).T
    expected = cpu_a @ cpu_b
    error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    npu_us, cpu_us = [], []
    for _ in range(25):
        start = time.perf_counter_ns()
        op(device_a, device_b, device_c)
        device_c.numpy()
        npu_us.append((time.perf_counter_ns() - start) / 1000)
        start = time.perf_counter_ns()
        cpu_a @ cpu_b
        cpu_us.append((time.perf_counter_ns() - start) / 1000)
    print(json.dumps({
        "tokens": args.tokens,
        "relative_l2": error,
        "npu_sync_call_median_us": statistics.median(npu_us),
        "numpy_f32_median_us": statistics.median(cpu_us),
    }, indent=2))
    if not error < 0.01:
        raise SystemExit("projection exceeded the 1% relative L2 error limit")


if __name__ == "__main__":
    main()
