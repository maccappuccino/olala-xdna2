"""Compare one Olala GGUF projection on XDNA 2 and NumPy."""

import argparse
import json
import statistics
import time

import aie.utils
import numpy as np
from gguf import GGUFReader, dequantize
from iron.operators import GEMV
from ml_dtypes import bfloat16

from hrx_projection import Projection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--tensor", default="blk.0.ffn_latent_up.weight")
    parser.add_argument("--columns", type=int, choices=(2, 4, 8))
    parser.add_argument("--persistent-hrx", action="store_true")
    args = parser.parse_args()

    reader = GGUFReader(args.model)
    tensor = next((tensor for tensor in reader.tensors if tensor.name == args.tensor), None)
    if tensor is None or tensor.shape.size != 2:
        parser.error("the tensor must be a named two-dimensional GGUF weight")
    weights = np.ascontiguousarray(dequantize(tensor.data, tensor.tensor_type), dtype=bfloat16)
    rows, columns = weights.shape
    activation = np.random.default_rng(42).standard_normal(columns).astype(bfloat16)
    tiling = {} if args.columns is None else {"num_aie_columns": args.columns}
    op = GEMV(M=rows, K=columns, **tiling)
    op.compile()
    tensor_class = aie.utils.DEFAULT_TENSOR_CLASS
    device_weights = tensor_class(weights)
    device_activation = tensor_class(activation)
    device_output = tensor_class(op.C.host_shape, dtype=op.C.host_dtype)
    op(device_weights, device_activation, device_output)
    result = device_output.numpy().astype(np.float32)

    reference_weights = weights.astype(np.float32)
    reference_activation = activation.astype(np.float32)
    expected = reference_weights @ reference_activation
    absolute_error = np.abs(result - expected)
    relative_l2 = float(np.linalg.norm(absolute_error) / np.linalg.norm(expected))

    npu_us = []
    cpu_us = []
    for _ in range(25):
        start = time.perf_counter_ns()
        op(device_weights, device_activation, device_output)
        npu_us.append((time.perf_counter_ns() - start) / 1000)
        start = time.perf_counter_ns()
        reference_weights @ reference_activation
        cpu_us.append((time.perf_counter_ns() - start) / 1000)

    persistent_us = []
    if args.persistent_hrx:
        with Projection(weights, args.columns) as project:
            for sample in (-activation, np.zeros_like(activation), activation):
                device_activation.data[:] = sample
                op(device_weights, device_activation, device_output)
                np.testing.assert_array_equal(
                    project(sample), device_output.numpy().astype(np.float32)
                )
            np.testing.assert_array_equal(project(activation), result)
            for _ in range(25):
                start = time.perf_counter_ns()
                persistent_result = project(activation)
                persistent_us.append((time.perf_counter_ns() - start) / 1000)
                np.testing.assert_array_equal(persistent_result, result)

    print(json.dumps({
        "tensor": tensor.name,
        "gguf_type": tensor.tensor_type.name,
        "shape": [rows, columns],
        "aie_columns": op.resolved().num_aie_columns,
        "relative_l2": relative_l2,
        "max_absolute_error": float(absolute_error.max()),
        "npu_sync_call_median_us": statistics.median(npu_us),
        "numpy_f32_median_us": statistics.median(cpu_us),
        "persistent_hrx_call_median_us": statistics.median(persistent_us) if persistent_us else None,
    }, indent=2))
    if not relative_l2 < 0.01:
        raise SystemExit("projection exceeded the 1% relative L2 error limit")


if __name__ == "__main__":
    main()
