"""Replay two contiguous Olala M128 fragments, in series and with projection lookahead."""

import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median
from time import perf_counter_ns

import numpy as np


TOKENS = 128
INPUT_WIDTH = 1536
PADDED_OUTPUT_WIDTH = 7680


def load_capture(path, first_token):
    with path.open("rb") as stream:
        shape = tuple(np.fromfile(stream, dtype="<i4", count=4))
        values = np.fromfile(stream, dtype="<f4")
    if (len(shape) != 4 or shape[0] != INPUT_WIDTH or shape[2:] != (1, 1)
            or values.size != shape[0] * shape[1]):
        raise ValueError(f"{path}: unexpected capture shape {shape}")
    stop = first_token + 2 * TOKENS
    if first_token != 0 or stop > shape[1]:
        raise ValueError("the two fragments need a capture containing the prompt's first 256 contiguous tokens")
    return values.reshape(shape[1], INPUT_WIDTH)[first_token:stop].reshape(2, TOKENS, INPUT_WIDTH)


class Projection:
    """Keep immutable B and disjoint A/C buffers per fragment on one stream."""

    def __init__(self, bundle, layer, prepare, arena=None, arena_reference=None):
        from aie.utils.hostruntime.hrxruntime import _bindings as hrx
        from aie.utils.hostruntime.hrxruntime.context import HRXContext
        from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
        from ml_dtypes import bfloat16

        image = (bundle / "mamba-flm-128.xclbin").read_bytes()
        instructions = (bundle / "mamba-flm-128.txn").read_bytes()
        self.hashes = {"image": sha256(image).hexdigest(), "instructions": sha256(instructions).hexdigest()}
        self.context = HRXContext.get()
        if arena is None:
            weights = (bundle / f"layer-{layer}.bfp16").read_bytes()
            if len(weights) != INPUT_WIDTH * PADDED_OUTPUT_WIDTH // 8 * 9:
                raise ValueError("unexpected FastFlowLM M128 BFP16 weight length")
            self.hashes["weights"] = sha256(weights).hexdigest()
            self.weights = HRXTensor(np.frombuffer(weights, np.uint8))
            self.weight_binding = self.binding(self.weights)
        else:
            module = run_path(str(Path(__file__).with_name("olala-weight-arena.py")))
            module["verify"](arena, arena_reference)
            manifest = json.loads((arena / "manifest.json").read_text())
            compiled = manifest["programs"]["128"]
            if self.hashes["image"] != compiled["xclbin"]["sha256"] or self.hashes["instructions"] != compiled["txn"]["sha256"]:
                raise ValueError("arena M128 program does not match the replay bundle")
            entry = manifest["layers"][str(layer)]
            self.hashes["weights"] = entry["sha256"]
            self.weights = HRXTensor((manifest["arena_bytes"],), dtype=np.uint8, device="cpu")
            with (arena / "weights.bin").open("rb") as stream:
                if stream.readinto(memoryview(self.weights.data)) != manifest["arena_bytes"]:
                    raise ValueError("short read into the HRX weight arena")
            self.context.flush_range(*self.binding(self.weights))
            self.weight_binding = (self.weights.buffer_object(), entry["offset_bytes"], entry["length_bytes"])
        self.prepare = prepare
        self.check = hrx._check
        library = hrx.lib._cdll
        self.flush, self.wait, self.query = (getattr(library, f"hrx_stream_{phase}")
                                            for phase in ("flush", "wait", "query"))
        for function in (self.flush, self.wait):
            function.argtypes = [ctypes.c_void_p]
            function.restype = ctypes.c_void_p
        self.query.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_bool)]
        self.query.restype = ctypes.c_void_p
        self.query_flag = ctypes.c_bool()
        self.inputs = [HRXTensor((TOKENS, INPUT_WIDTH), dtype=bfloat16) for _ in range(2)]
        self.outputs = [HRXTensor((TOKENS, PADDED_OUTPUT_WIDTH), dtype=bfloat16) for _ in range(2)]
        self.executable = self.context.create_executable(image, instructions, "MLIR_AIE")
        self.ordinal = self.context.lookup_export(self.executable, "MLIR_AIE")
        self.inflight = None
        self.prepared = [False, False]

    @staticmethod
    def binding(tensor):
        return tensor.buffer_object(), 0, tensor.nbytes_alloc()

    def prepare_input(self, fragment, values, events):
        if self.inflight == fragment or self.prepared[fragment]:
            raise RuntimeError("input buffer is already reserved")
        start = perf_counter_ns()
        src = self.inputs[fragment]
        self.prepare(values, src.data)
        self.context.flush_range(*self.binding(src))
        self.prepared[fragment] = True
        events.append({"stage": "input_prepare", "fragment": fragment,
                       "start_ns": start, "end_ns": perf_counter_ns()})

    def submit(self, fragment, events):
        if self.inflight is not None or not self.prepared[fragment]:
            raise RuntimeError("projection requires a published input and an idle stream")
        ready = perf_counter_ns()
        src, dst = self.inputs[fragment], self.outputs[fragment]
        self.context.dispatch(self.executable, self.ordinal,
                              [self.binding(src), self.weight_binding, self.binding(dst)])
        self.check(self.flush(self.context.stream), "submit M128 projection")
        self.inflight = fragment
        self.prepared[fragment] = False
        events.append({"stage": "projection_submit", "fragment": fragment,
                       "start_ns": ready, "input_ready_ns": ready, "end_ns": perf_counter_ns()})

    def collect(self, fragment, events):
        if self.inflight != fragment:
            raise RuntimeError("projection collection is out of order")
        start = perf_counter_ns()
        self.check(self.wait(self.context.stream), "wait for M128 projection")
        self.inflight = None
        joined = perf_counter_ns()
        dst = self.outputs[fragment]
        dst._sync_from_device()
        events.append({"stage": "projection_collect", "fragment": fragment,
                       "start_ns": start, "wait_end_ns": joined, "end_ns": perf_counter_ns()})
        return dst.data

    def probe(self, stage, events):
        if self.inflight is None:
            raise RuntimeError("probe needs one pending projection")
        start = perf_counter_ns()
        self.check(self.query(self.context.stream, ctypes.byref(self.query_flag)), "query projection stream")
        events.append({"stage": stage, "fragment": self.inflight, "start_ns": start,
                       "end_ns": perf_counter_ns(), "stream_complete": self.query_flag.value})

    def close(self):
        try:
            if self.inflight is not None:
                self.check(self.wait(self.context.stream), "drain replay stream")
                self.inflight = None
        finally:
            self.context.release_executable(self.executable)


def replay(projection, consume, inputs, mode):
    events = []
    start = perf_counter_ns()
    projection.prepare_input(0, inputs[0], events)
    projection.submit(0, events)
    if mode == "early_input":
        projection.probe("before_prepare_fragment_1", events)
        projection.prepare_input(1, inputs[1], events)
        projection.probe("after_prepare_fragment_1", events)
    first = projection.collect(0, events)
    if mode != "serial":
        if mode == "pipeline":
            projection.prepare_input(1, inputs[1], events)
        projection.submit(1, events)
        projection.probe("before_cpu_fragment_0", events)
    cpu_start = perf_counter_ns()
    result0, state0 = consume(first, None)
    events.append({"stage": "cpu_recurrence", "fragment": 0, "start_ns": cpu_start, "end_ns": perf_counter_ns()})
    if mode != "serial":
        projection.probe("after_cpu_fragment_0", events)
    else:
        projection.prepare_input(1, inputs[1], events)
        projection.submit(1, events)
    second = projection.collect(1, events)
    cpu_start = perf_counter_ns()
    result1, state1 = consume(second, state0)
    end = perf_counter_ns()
    events.append({"stage": "cpu_recurrence", "fragment": 1, "start_ns": cpu_start, "end_ns": end})
    return (first, second, result0, result1, *state0, *state1), {
        "mode": mode, "wall_us": (end - start) / 1000, "events": events,
    }


def assert_exact(values, reference):
    for candidate, expected in zip(values, reference, strict=True):
        if candidate.dtype != expected.dtype or candidate.shape != expected.shape:
            raise ValueError("replay shapes or dtypes changed")
        np.testing.assert_array_equal(np.ascontiguousarray(candidate).view(np.uint8),
                                      np.ascontiguousarray(expected).view(np.uint8))


def compare_ggml_readout(path, reference):
    observed = np.concatenate(reference[2:4])
    tokens, heads, width = observed.shape
    with path.open("rb") as stream:
        shape = tuple(np.fromfile(stream, dtype="<i4", count=4))
        if len(shape) != 4 or shape[:2] != (width, heads) or shape[2] < tokens or shape[3] != 1:
            raise ValueError(f"{path}: unexpected GGML readout shape {shape}")
        values = np.fromfile(stream, dtype="<f4", count=tokens * heads * width)
    expected = values.reshape(observed.shape).astype(np.float64)
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(expected)):
        raise ValueError("nonfinite GGML comparison")
    return {
        "readout_relative_l2": float(np.linalg.norm(observed - expected) / np.linalg.norm(expected)),
        "tokens": tokens,
        "heads": heads,
        "capture_sha256": sha256(path.read_bytes()).hexdigest(),
    }


def self_test():
    order = []

    class MockProjection:
        def prepare_input(self, fragment, values, events):
            order.append(f"A{fragment}")

        def submit(self, fragment, events):
            order.append(f"P{fragment}")

        def collect(self, fragment, events):
            order.append(f"W{fragment}")
            return np.array([fragment], dtype=np.float32)

        def probe(self, stage, events):
            pass

    def consume(fragment, previous):
        order.append(f"R{int(fragment[0])}")
        state = fragment + (0 if previous is None else previous[0])
        return state, (state,)

    args = (MockProjection(), consume, (None, None))
    serial, _ = replay(*args, "serial")
    assert order == ["A0", "P0", "W0", "R0", "A1", "P1", "W1", "R1"]
    order.clear()
    pipelined, _ = replay(*args, "pipeline")
    assert order == ["A0", "P0", "W0", "A1", "P1", "R0", "W1", "R1"]
    assert_exact(pipelined, serial)
    order.clear()
    early, _ = replay(*args, "early_input")
    assert order == ["A0", "P0", "A1", "W0", "P1", "R0", "W1", "R1"]
    assert_exact(early, pipelined)
    print("Causal submission order and state propagation verified with a mock backend.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--ggml-readout", type=Path, help="CPU readout capture from the same prompt and layer")
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--weight-arena", type=Path)
    parser.add_argument("--arena-reference", type=Path, help="verified native manifest for the optional arena")
    parser.add_argument("--cpus", type=int, nargs="+", help="one physical CPU per GGML worker")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=2, help="number of ABBA blocks after warmup")
    parser.add_argument("--overlap-input", action="store_true",
                        help="compare two causal schedules, moving only the second input preparation")
    parser.add_argument("--direct-output", action="store_true",
                        help="compare copied output and direct output at the same causal schedule")
    parser.add_argument("--self-test", action="store_true", help="test the scheduler without the device")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if None in (args.bundle, args.capture, args.model, args.native_library, args.cpus) or args.repeats < 1:
        parser.error("replay requires --bundle, --capture, --model, --native-library, --cpus and --repeats >= 1")
    if (args.weight_arena is None) != (args.arena_reference is None):
        parser.error("--weight-arena and --arena-reference must be supplied together")
    inputs = load_capture(args.capture, 0)
    helper = run_path(str(Path(__file__).with_name("causal-prefill-cpu.py")))
    consume = helper["NativeRecurrence"](args.native_library, args.model, args.layer, args.cpus)
    control, candidate = ("pipeline", "early_input") if args.overlap_input else ("serial", "pipeline")
    if args.direct_output:
        consume.enable_direct()
        control, candidate = "copy_output", "direct_output"
    fixed_schedule = "early_input" if args.overlap_input else "pipeline"

    def trial(projection, mode):
        if not args.direct_output:
            return replay(projection, consume, inputs, mode)
        runner = consume.direct if mode == "direct_output" else consume
        results, trace = replay(projection, runner, inputs, fixed_schedule)
        trace["mode"] = mode
        return results, trace

    runs = []
    try:
        projection = Projection(args.bundle, args.layer, consume.prepare, args.weight_arena, args.arena_reference)
        try:
            initial, _ = trial(projection, control)
            reference = tuple(array.copy() for array in initial)
            warm, _ = trial(projection, candidate)
            assert_exact(warm, reference)
            for _ in range(args.repeats):
                for mode in (control, candidate, candidate, control):
                    result, trace = trial(projection, mode)
                    assert_exact(result, reference)
                    runs.append(trace)
        finally:
            projection.close()
    finally:
        consume.close()
    oracle = helper["load_recurrence"](args.model, args.layer)
    oracle0, carried = oracle(reference[0])
    oracle1, _ = oracle(reference[1], carried)
    expected = np.concatenate((oracle0, oracle1)).astype(np.float64)
    actual = np.concatenate(reference[2:4])
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)):
        raise ValueError("nonfinite joint validation")
    print(json.dumps({
        "image_hashes": projection.hashes,
        "capture_sha256": sha256(args.capture.read_bytes()).hexdigest(),
        "layer": args.layer,
        "positions": [[0, 127], [128, 255]],
        "cpu_path": "Olala GGML Mamba kernel with one persistent GGML pool",
        "weight_arena": str(args.weight_arena) if args.weight_arena else None,
        "fixed_schedule": fixed_schedule if args.direct_output else None,
        "cpus": args.cpus,
        "native_library_sha256": sha256(args.native_library.read_bytes()).hexdigest(),
        "oracle_readout_relative_l2": float(np.linalg.norm(actual - expected) / np.linalg.norm(expected)),
        "dispatches_per_replay": 2,
        "output_and_states_exact": True,
        "reference_hashes": [sha256(array.tobytes()).hexdigest() for array in reference],
        "ggml_readout": compare_ggml_readout(args.ggml_readout, reference) if args.ggml_readout else None,
        "median_us": {mode: median(run["wall_us"] for run in runs if run["mode"] == mode)
                      for mode in (control, candidate)},
        "runs": runs,
    }, indent=2))


if __name__ == "__main__":
    main()
