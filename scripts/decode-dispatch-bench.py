"""Compare decode DMA/control and recurrence using the same HRX binding sizes."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import statistics
import time

from aie.utils.hostruntime.hrxruntime.context import HRXContext
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recurrence", type=Path)
    parser.add_argument("movement", type=Path)
    args = parser.parse_args()
    context = HRXContext.get()
    tiles, output_size, input_size = 192, 2688, 1104
    state_size, carried_size = 2048, 576
    initial = np.zeros((tiles, output_size), np.float32)
    initial[:, :state_size] = np.arange(tiles, dtype=np.float32)[:, None] / tiles
    inputs = np.zeros((tiles, input_size), np.float32)
    inputs[:, 0] = 0.9
    memory = [HRXTensor(initial), HRXTensor(inputs), HRXTensor(np.zeros_like(initial))]
    bindings = [(tensor.buffer_object(), 0, tensor.nbytes_alloc()) for tensor in memory]
    with ExitStack() as stack:
        results = {}
        for label, directory in (("transfer_only", args.movement), ("full_recurrence", args.recurrence)):
            image = (directory / "decode-state.xclbin").read_bytes()
            insts = (directory / "decode-state.txn").read_bytes()
            executable = context.create_executable(image, insts, "MLIR_AIE")
            stack.callback(context.release_executable, executable)
            command = executable, context.lookup_export(executable, "MLIR_AIE"), bindings
            context.dispatch(*command)
            context.synchronize()
            context.invalidate_range(*bindings[2])
            output = memory[2].data
            if label == "transfer_only":
                np.testing.assert_array_equal(output[:, :state_size + carried_size],
                                              initial[:, :state_size + carried_size])
                np.testing.assert_allclose(output[:, -64:], 0.9)
            else:
                np.testing.assert_allclose(output[:, :state_size], initial[:, :state_size] * 0.9)
                np.testing.assert_array_equal(output[:, state_size:], 0)
            for count in (1, 8):
                samples = []
                for _ in range(25):
                    start = time.perf_counter_ns()
                    context.dispatch_chain([command] * count)
                    context.synchronize()
                    samples.append((time.perf_counter_ns() - start) / (1000 * count))
                results[f"{label}_{count}"] = statistics.median(samples)
    print(json.dumps({"median_us_per_step": results,
                      "bound_bytes_per_step": sum(binding[2] for binding in bindings)}, indent=2))


if __name__ == "__main__":
    main()
