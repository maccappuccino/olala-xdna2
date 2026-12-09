"""Verify an AIE rank-four state tile and measure one- versus eight-step dispatches."""

import json
from contextlib import ExitStack
from pathlib import Path
import statistics
import time

import aie.iron as iron
from aie.iron import CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.device import NPU2
from aie.utils.hostruntime.hrxruntime.context import HRXContext
import numpy as np


WIDTH = 32
RANK = 4
LANES = WIDTH * RANK
STATE = WIDTH * WIDTH + 2 * LANES
GATES = 16
STEP = GATES + 3 * LANES
STEPS = 8
KERNEL = Path(__file__).resolve().parents[1] / "src/mamba_state_tile.cc"


@iron.jit
def state_tile(initial: In, sequence: In, result: Out, *, count: CompileTime[int], vector: CompileTime[bool]):
    initial_type = np.ndarray[(STATE,), np.dtype[np.float32]]
    sequence_type = np.ndarray[(count * STEP,), np.dtype[np.float32]]
    result_type = np.ndarray[(STATE + count * LANES,), np.dtype[np.float32]]
    state_fifo = ObjectFifo(initial_type, name="state", depth=1)
    steps_fifo = ObjectFifo(sequence_type, name="steps", depth=1)
    result_fifo = ObjectFifo(result_type, name="result", depth=1)
    flags = [f"-DSTEPS={count}", "-O3"]
    if vector:
        flags.append("-DVECTOR")
    kernel = ExternalFunction("mamba_state_tile", source_file=str(KERNEL),
                              arg_types=[initial_type, sequence_type, result_type],
                              compile_flags=flags)

    def core(state, steps, result, update):
        state_buffer = state.acquire(1)
        steps_buffer = steps.acquire(1)
        result_buffer = result.acquire(1)
        update(state_buffer, steps_buffer, result_buffer)
        state.release(1)
        steps.release(1)
        result.release(1)

    worker = Worker(core, fn_args=[state_fifo.cons(), steps_fifo.cons(),
                                   result_fifo.prod(), kernel])

    def transfer(initial_data, sequence_data, output_data, state, steps, result):
        state.fill(initial_data)
        steps.fill(sequence_data)
        result.drain(output_data, wait=True)

    runtime = Runtime(transfer, [initial_type, sequence_type, result_type,
                                  state_fifo.prod(), steps_fifo.prod(), result_fifo.cons()])
    return Program(NPU2(), runtime, workers=[worker]).resolve_program()


def main():
    rng = np.random.default_rng(42)
    sequence = rng.standard_normal((STEPS, STEP), dtype=np.float32) * 0.1
    sequence[:, :3] = [0.96, 0.38, 0.59]
    initial = np.zeros(STATE, dtype=np.float32)
    full_input = iron.tensor(sequence.reshape(-1), device="npu")
    one_inputs = [iron.tensor(step.copy(), device="npu") for step in sequence]
    state_in = iron.tensor(initial, device="npu")
    full_output = iron.zeros((STATE + STEPS * LANES,), dtype=np.float32, device="npu")
    one_output = iron.zeros((STATE + LANES,), dtype=np.float32, device="npu")

    def fused(vector=False):
        state_tile(state_in, full_input, full_output, count=STEPS, vector=vector)
        return full_output.numpy().copy()

    def separate(vector=False):
        result = np.empty(STATE + STEPS * LANES, dtype=np.float32)
        state_in.data[:] = initial
        for index, step in enumerate(one_inputs):
            state_tile(state_in, step, one_output, count=1, vector=vector)
            one = one_output.numpy()
            state_in.data[:] = one[:STATE]
            result[STATE + index * LANES:STATE + (index + 1) * LANES] = one[STATE:]
        state_in.data[:] = initial
        result[:STATE] = one[:STATE]
        return result

    state = np.zeros((WIDTH, WIDTH), dtype=np.float32)
    previous = np.zeros_like(state)
    expected = []
    for step in sequence:
        key, value, query = step[GATES:].reshape(3, RANK, WIDTH)
        current = value.T @ key
        state = step[0] * state + step[1] * previous + step[2] * current
        previous = current
        expected.append(query @ state.T)
    reference = np.concatenate((state.ravel(), key.ravel(), value.ravel(), np.ravel(expected)))
    np.testing.assert_allclose(fused(), reference, rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(separate(), reference, rtol=2e-5, atol=1e-6)
    result = {}
    with ExitStack() as stack:
        context = HRXContext.get()
        xclbin, instructions = state_tile.specialize(count=1, vector=True).compile()
        executable = context.create_executable(
            Path(xclbin).read_bytes(), Path(instructions).read_bytes(), "MLIR_AIE"
        )
        stack.callback(context.release_executable, executable)
        ordinal = context.lookup_export(executable, "MLIR_AIE")
        seed = iron.tensor(initial, device="npu")
        outputs = [iron.zeros((STATE + LANES,), dtype=np.float32, device="npu") for _ in one_inputs]
        commands = []
        prior = seed
        for step, output in zip(one_inputs, outputs):
            bindings = [
                (prior.buffer_object(), 0, STATE * 4),
                (step.buffer_object(), 0, STEP * 4),
                (output.buffer_object(), 0, (STATE + LANES) * 4),
            ]
            commands.append((executable, ordinal, bindings))
            prior = output

        def chained():
            context.dispatch_chain(commands)
            context.synchronize()
            for output in outputs:
                context.invalidate_range(output.buffer_object(), 0, output.nbytes_alloc())
            values = [output.data for output in outputs]
            return np.concatenate([values[-1][:STATE], *(value[STATE:] for value in values)])

        for name, run in (
            ("resident_eight_steps", fused),
            ("eight_dispatches_with_host_state", separate),
            ("resident_vectorized_eight_steps", lambda: fused(True)),
            ("eight_vectorized_dispatches_with_host_state", lambda: separate(True)),
            ("eight_vectorized_dispatches_with_device_state", chained),
        ):
            np.testing.assert_allclose(run(), reference, rtol=2e-5, atol=1e-6, err_msg=name)
            samples = []
            for _ in range(25):
                start = time.perf_counter_ns()
                value = run()
                samples.append((time.perf_counter_ns() - start) / 1000)
                np.testing.assert_allclose(value, reference, rtol=2e-5, atol=1e-6, err_msg=name)
            result[name] = {
                "median_us": statistics.median(samples),
                "max_abs_error": float(np.max(np.abs(value - reference))),
            }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
