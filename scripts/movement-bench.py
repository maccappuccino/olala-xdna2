"""Compare equivalent dispatch schedules with prepared Olala weights and HRX."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from aie.utils.hostruntime.hrxruntime.context import HRXContext
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
from gguf import GGUFReader, dequantize
from ml_dtypes import bfloat16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("programs", type=Path)
    args = parser.parse_args()
    reader = GGUFReader(args.model)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    matrices = [
        tensors["blk.0.ssm_in.weight"],
        tensors["blk.0.ssm_in_dyn.weight"],
    ]
    prepared = np.zeros((7680, 1536), dtype=bfloat16)
    offset = 0
    for matrix in matrices:
        rows = int(matrix.shape[1])
        prepared[offset:offset + rows] = dequantize(matrix.data, matrix.tensor_type)
        offset += rows
    weights = HRXTensor(prepared)
    activation = HRXTensor(np.random.default_rng(42).standard_normal((512, 1536)).astype(bfloat16))
    output = HRXTensor((512, 7680), dtype=bfloat16)
    context = HRXContext.get()
    handles = {}

    def binding(tensor, size):
        return tensor.buffer_object(), 0, size

    for tokens in (128, 512):
        base = args.programs / f"mamba-fused-{tokens}"
        executable = context.create_executable(
            base.with_suffix(".xclbin").read_bytes(),
            base.with_suffix(".txn").read_bytes(), "MLIR_AIE"
        )
        handles[tokens] = executable, context.lookup_export(executable, "MLIR_AIE"), (
            binding(activation, tokens * 1536 * 2),
            binding(weights, prepared.nbytes),
            binding(output, tokens * 7680 * 2),
        )

    def run(schedule, refresh_weights=False):
        start = time.perf_counter_ns()
        for tokens in schedule:
            if refresh_weights:
                np.copyto(weights.data, prepared)
                context.flush_range(*binding(weights, prepared.nbytes))
            context.dispatch(*handles[tokens])
            context.synchronize()
        return (time.perf_counter_ns() - start) / 1000 / len(schedule)

    grouped = (128,) * 8 + (512,) * 8
    alternating = (128, 512) * 8
    modes = [
        ("grouped", grouped, False),
        ("alternating", alternating, False),
        ("grouped_refresh", grouped, True),
    ]
    samples = {name: [] for name, *_ in modes}
    try:
        run(grouped)
        for repeat in range(9):
            for name, schedule, refresh in modes[repeat % 3:] + modes[:repeat % 3]:
                samples[name].append(run(schedule, refresh))
    finally:
        for executable, *_ in handles.values():
            context.release_executable(executable)
    print(json.dumps({
        "pinned_weight_bytes": prepared.nbytes,
        "measured_dispatches_per_sample": len(grouped),
        "median_us_per_dispatch": {name: statistics.median(values) for name, values in samples.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
