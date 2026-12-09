"""Pair a full Olala Mamba mixer against the native GGML graph on the same captured activations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
from runpy import run_path
from statistics import median
from threading import Event, Thread
from time import monotonic, perf_counter_ns

import aie.iron as iron
from aie.iron.device import NPU2
from aie.utils.npukernel import NPUKernel
from gguf import GGMLQuantizationType, GGUFReader
from ml_dtypes import bfloat16
import numpy as np


SCRIPTS = Path(__file__).resolve().parent
HEADS, TOKENS, INPUT, VALUE, KEY, RANK = 48, 128, 1536, 64, 128, 4
GROUP_HEADS, INNER = 16, HEADS * VALUE
STATE_SIZE = HEADS * (KEY * VALUE + RANK * (KEY + VALUE) + KEY // 4)
EPSILON = np.float32(1e-6)


class NativeLayer:
    def __init__(self, path, model, tensor_f32, cpus, layer):
        self.lib = ctypes.CDLL(str(path.resolve()))
        pointer = ctypes.c_void_p
        self.lib.olala_mamba_layer_create.argtypes = [pointer] * 8 + [
            ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.olala_mamba_layer_create.restype = pointer
        self.lib.olala_mamba_layer_destroy.argtypes = [pointer]
        self.lib.olala_mamba_layer_destroy.restype = None
        self.run = self.lib.olala_mamba_layer_run
        self.run.argtypes = [pointer] * 5
        self.run.restype = ctypes.c_int
        self.bf16 = self.lib.olala_mamba_layer_bf16
        self.bf16.argtypes = [pointer, pointer, ctypes.c_int]
        self.bf16.restype = None
        self.f32 = self.lib.olala_mamba_layer_f32
        self.f32.argtypes = [pointer, pointer, ctypes.c_int]
        self.f32.restype = None
        self.pack = self.lib.olala_mamba_layer_pack_readout
        self.pack.argtypes = [pointer, pointer, ctypes.c_int, ctypes.c_int]
        self.pack.restype = ctypes.c_int

        self.reader = GGUFReader(model)
        entries = {entry.name: entry for entry in self.reader.tensors}
        self.weights = []
        for name, shape in (("ssm_in.weight", (INPUT, 6288)), ("ssm_in_dyn.weight", (INPUT, 1056)),
                            ("attn_output.weight", (INNER, INPUT))):
            entry = entries[f"blk.{layer}." + name]
            if entry.tensor_type != GGMLQuantizationType.BF16 or tuple(entry.shape) != shape:
                raise ValueError(f"{name}: mismatched BF16 weights")
            self.weights.append(entry.data)
        self.weights += [
            np.stack([tensor_f32(f"blk.0.ssm_{name}_bias", (HEADS, RANK, KEY)) for name in ("b", "c")], axis=1),
            np.concatenate([tensor_f32(f"blk.0.ssm_mimo_{name}", (HEADS, RANK, VALUE)) for name in ("x", "z")], axis=1),
            tensor_f32("blk.0.ssm_mimo_o", (HEADS, RANK, VALUE)),
            np.stack([tensor_f32(f"blk.0.ssm_{name}_norm.weight", (KEY,)) for name in ("b", "c")]),
            np.concatenate([tensor_f32(name, (HEADS,)) for name in ("blk.0.ssm_dt_bias", "blk.0.ssm_d")]),
        ]
        mask = (ctypes.c_int * len(cpus))(*cpus)
        self.handle = self.lib.olala_mamba_layer_create(
            *(weight.ctypes.data for weight in self.weights), float(EPSILON), len(cpus), mask)
        if not self.handle:
            raise RuntimeError("could not initialize the native GGML layer")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lib.olala_mamba_layer_destroy(self.handle)


class SelectiveProjection:
    def __init__(self, path, mode, native, hidden, cpus):
        self.lib = ctypes.CDLL(str(path.resolve()))
        pointer = ctypes.c_void_p
        create = self.lib.olala_phase_projection_create
        create.argtypes = [pointer, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        create.restype = pointer
        self.run = self.lib.olala_phase_projection_run
        self.run.argtypes = [pointer] * 3
        self.run.restype = ctypes.c_int
        self.lib.olala_phase_projection_destroy.argtypes = [pointer]
        self.lib.olala_phase_projection_destroy.restype = None
        columns = []
        if mode in ("angles", "both"):
            columns.append(native.weights[1].view(np.uint16).reshape(1056, INPUT)[-32:])
        if mode in ("dt", "both"):
            columns.append(native.weights[0].view(np.uint16).reshape(6288, INPUT)[128::131])
        self.weights = np.ascontiguousarray(np.concatenate(columns))
        stride = len(self.weights)
        self.buffers = [np.empty((TOKENS, stride), dtype=np.float32) for _ in hidden]
        self.inputs = [item.ctypes.data for item in hidden]
        self.output = [item.ctypes.data for item in self.buffers]
        self.exposed_ns = 0
        self.compute_ns = 0
        self.handle = create(self.weights.ctypes.data, stride, len(cpus), (ctypes.c_int * len(cpus))(*cpus))
        if not self.handle:
            raise RuntimeError("could not initialize the selective FP32 projection")

    def run_all(self, sources=None, targets=None):
        start = perf_counter_ns()
        allowed = os.sched_getaffinity(0)
        try:
            for source, target in zip(self.inputs if sources is None else sources,
                                      self.output if targets is None else targets, strict=True):
                if self.run(self.handle, source, target):
                    raise RuntimeError("selective FP32 projection failed")
        finally:
            os.sched_setaffinity(0, allowed)
        self.compute_ns = perf_counter_ns() - start

    def close(self):
        self.lib.olala_phase_projection_destroy(self.handle)


class SocSampler:
    def __init__(self):
        self.path, = Path("/sys/class/drm/renderD128/device").glob("hwmon/hwmon*/power1_input")
        self.points = []
        self.stop = Event()
        self.worker = Thread(target=self._sample, name="olala-soc-telemetry")

    def _read(self):
        self.points.append((monotonic(), {"soc_w": int(self.path.read_text()) * 1e-6}))

    def _sample(self):
        while not self.stop.wait(.1):
            self._read()

    def __enter__(self):
        self._read()
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.worker.join()
        self._read()


def measure(args, pipe, setup, native, hidden, resources, selective=None):
    helpers, _, _, _, projection, lhs, in_weights, projected, _ = setup
    _, collect, _, run_batch, results = pipe["build_schedule"](
        args, setup, 2, simd_gates=True, simd_values=True, selective=selective)
    bundle = args.output_bundle
    output = NPUKernel(bundle / "mamba-flm-out-128.xclbin", bundle / "mamba-flm-out-128.txn", num_host_bos=3)
    readout = [iron.zeros((TOKENS * INNER,), dtype=bfloat16, device="npu") for _ in hidden]
    output_bos = [iron.zeros((TOKENS * INPUT,), dtype=bfloat16, device="npu") for _ in hidden]
    output_queue, output_weights = None, None
    if args.output_chain:
        output_type = run_path(str(SCRIPTS / "mamba-output-transition.py"))["OutputQueue"]
        output_queue = resources.enter_context(output_type(bundle, args.layer, readout, output_bos))
    else:
        output_weights = iron.tensor(np.fromfile(bundle / f"layer-{args.layer}.bfp16", dtype=np.uint8), device="npu")
    heterogeneous_output = np.empty((args.windows, TOKENS, INPUT), dtype=np.float32)
    cpu_output = np.empty_like(heterogeneous_output)
    cpu_state = np.zeros(STATE_SIZE, dtype=np.float32)
    cpu_state_pointer = cpu_state.ctypes.data
    raw_inputs = [row.ctypes.data for row in hidden]
    input_bos = [buffer.data.ctypes.data for buffer in lhs]
    cpu_addresses = [row.ctypes.data for row in cpu_output]
    host_addresses = [row.ctypes.data for row in heterogeneous_output]
    readout_addresses = [buffer.data.ctypes.data for buffer in readout]
    packed_addresses = [[current[0].data.ctypes.data for current in groups] for groups in results]
    device_outputs = [buffer.data.ctypes.data for buffer in output_bos]

    def cast(window, _):
        native.bf16(raw_inputs[window], input_bos[window], TOKENS * INPUT)

    def host():
        start = perf_counter_ns()
        ctypes.memset(cpu_state_pointer, 0, cpu_state.nbytes)
        reset = perf_counter_ns()
        for source, target in zip(raw_inputs, cpu_addresses, strict=True):
            if native.run(native.handle, source, cpu_state_pointer, cpu_state_pointer, target):
                raise RuntimeError("GGML mixer failed")
        stop = perf_counter_ns()
        return [(stop - start) / 1000, (reset - start) / 1000]

    def hybrid(pool):
        start = perf_counter_ns()
        timing = run_batch(pool, anticipate=True, cast=cast)
        body_end = perf_counter_ns()
        for windows, target in zip(packed_addresses, readout_addresses, strict=True):
            for group, source in enumerate(windows):
                if native.pack(source, target, group * GROUP_HEADS, GROUP_HEADS):
                    raise RuntimeError("could not pack the NPU readout")
        packed_end = perf_counter_ns()
        output_times = []
        if output_queue is not None:
            output_times.append(output_queue.run("chain_input_only")["queue_us"])
        else:
            for flattened, result in zip(readout, output_bos, strict=True):
                _, done = output(flattened, output_weights, result)
                output_times.append(done.npu_time / 1000)
                result._sync_from_device()
        output_end = perf_counter_ns()
        for source, target in zip(device_outputs, host_addresses, strict=True):
            native.f32(source, target, TOKENS * INPUT)
        stop = perf_counter_ns()
        return [(stop - start) / 1000, (body_end - start) / 1000, timing[0], timing[3], timing[7], timing[4],
                (packed_end - body_end) / 1000, (output_end - packed_end) / 1000, sum(output_times),
                (stop - output_end) / 1000, timing[8], timing[9],
                selective.compute_ns / 1000 if selective else 0, selective.exposed_ns / 1000 if selective else 0,
                *output_times]

    logs = {"ggml": [], "hybrid": []}
    snapshots = {}
    intervals = {name: [] for name in logs}
    cores = set(args.cpus)
    with (SocSampler() if args.energy else nullcontext()) as telemetry, ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="olala-private", initializer=os.sched_setaffinity, initargs=(0, cores)
    ) as pool:
        pool.submit(lambda: None).result()
        if args.dispatch_diagnostic:
            samples = [hybrid(pool)[-args.windows:] for _ in range(args.samples + args.warmup)][args.warmup:]
            print(json.dumps({"kind": "output_dispatch_diagnostic", "output_hrx_per_window_us": samples,
                              "median_output_hrx_per_window_us": [median(col) for col in zip(*samples, strict=True)]}))
            return
        for mode in ("ggml", "hybrid", "hybrid", "ggml"):
            # The strict GGML pool pins its caller to one core. Restore the
            # allocation between arms, outside the measured layer interval.
            os.sched_setaffinity(0, cores)
            values = []
            run = host if mode == "ggml" else lambda: hybrid(pool)
            for _ in range(args.warmup):
                run()
            begin = monotonic()
            for _ in range(args.samples):
                values.append(run())
            intervals[mode].append((begin, monotonic()))
            logs[mode].append(values)
            data = cpu_output if mode == "ggml" else heterogeneous_output
            if mode in snapshots:
                np.testing.assert_array_equal(data.view(np.uint32), snapshots[mode].view(np.uint32))
            snapshots[mode] = data.copy()
    energy = None
    if telemetry is not None:
        integrate = run_path(str(SCRIPTS / "bench-soc.py"))["measurement"]
        energy = {}
        for mode, spans in intervals.items():
            samples = []
            for begin, end in spans:
                watts = [r for t, r in telemetry.points if begin <= t <= end]
                joules = integrate(telemetry.points, "soc_w", begin, end)
                if joules is None or joules <= 0 or len(watts) < 3:
                    raise ValueError(f"{mode}: use a longer ABBA block for SoC power sampling")
                samples.append({"seconds": end - begin, "samples": len(watts), "soc_j": joules,
                                "tokens_per_joule": args.samples * args.windows * TOKENS / joules})
            energy[mode] = samples

    # Numerical checks for every M128 boundary repeat only the validated CPU
    # fixture. Timing above uses GGML's actual in-place state interface.
    def unpack_ggml(state):
        state_end = HEADS * VALUE * KEY
        key_end = state_end + HEADS * RANK * KEY
        return (helpers["pack"](state[:state_end].reshape(HEADS, 2, VALUE // 2, KEY)),
                state[state_end:key_end].reshape(HEADS, RANK, KEY).copy(),
                state[-HEADS * (KEY // 4):].reshape(HEADS, KEY // 4).copy())

    def carry_errors(current, expected):
        _, state, phase, key = current
        ref_state, ref_key, ref_phase = expected
        return {
            "state_l2_max_head": max(helpers["relative_l2"](a, b) for a, b in zip(state, ref_state, strict=True)),
            "key_l2": helpers["relative_l2"](key.astype(np.float32), ref_key),
            "phase_linf": max(float(np.max(np.abs(phase[:, 0] - np.cos(ref_phase)))),
                              float(np.max(np.abs(phase[:, 1] - np.sin(ref_phase))))),
        }

    state_ggml = []
    cpu_state.fill(0)
    for source, target in zip(raw_inputs, cpu_addresses, strict=True):
        if native.run(native.handle, source, cpu_state_pointer, cpu_state_pointer, target):
            raise RuntimeError("GGML verifier failed")
        state_ggml.append(unpack_ggml(cpu_state))
    np.testing.assert_array_equal(cpu_output.view(np.uint32), snapshots["ggml"].view(np.uint32))
    numeric = [{"output_l2": helpers["relative_l2"](a, b), **carry_errors(collect(window), state_ggml[window])}
               for window, (a, b) in enumerate(zip(snapshots["hybrid"], snapshots["ggml"], strict=True))]
    if any(not all(np.isfinite(v) for v in row.values()) or row["output_l2"] >= .02 for row in numeric):
        raise ValueError(f"excessive mixer output deviation from native GGML: {numeric}")

    native_recurrence = ctypes.CDLL(str(args.ggml_recurrence_library.resolve()))
    pointer = ctypes.c_void_p
    native_recurrence.causal_mamba_create.argtypes = [pointer] * 5 + [
        ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    native_recurrence.causal_mamba_create.restype = pointer
    native_recurrence.causal_mamba_run_view.argtypes = [pointer] * 5
    native_recurrence.causal_mamba_run_view.restype = ctypes.c_int
    native_recurrence.causal_mamba_destroy.argtypes = [pointer]
    native_recurrence.causal_mamba_destroy.restype = None
    cpus = (ctypes.c_int * args.threads)(*args.cpus)
    recurrence_handle = native_recurrence.causal_mamba_create(
        *(weight.ctypes.data for weight in native.weights[3:]), float(EPSILON), args.threads, cpus)
    if not recurrence_handle:
        raise RuntimeError("could not initialize the same-projection GGML diagnostic")
    same_projection = []
    cpu_state.fill(0)
    expected_readout = np.empty((TOKENS, HEADS, VALUE), dtype=np.float32)
    try:
        for window, source in enumerate(projected):
            source_address = source.numpy().ctypes.data
            if native_recurrence.causal_mamba_run_view(
                recurrence_handle, source_address, cpu_state_pointer, cpu_state_pointer, expected_readout.ctypes.data
            ):
                raise RuntimeError("same-projection GGML diagnostic failed")
            current = collect(window)
            actual_readout = current[0].transpose(2, 0, 1, 3).reshape(TOKENS, HEADS, VALUE)
            same_projection.append({"readout_l2": helpers["relative_l2"](actual_readout, expected_readout),
                                    **carry_errors(current, unpack_ggml(cpu_state))})
    finally:
        native_recurrence.causal_mamba_destroy(recurrence_handle)
    if not selective and any(not all(np.isfinite(v) and v < .02 for v in row.values()) for row in same_projection):
        raise ValueError(f"excessive recurrent deviation at identical projection: {same_projection}")
    selective_numeric = None
    if selective is not None:
        projected_words = [source.numpy().view(np.uint16).reshape(TOKENS, -1) for source in projected]
        readouts, states, phases, keys = pipe["reference_outputs"](
            projected_words, helpers, setup[2], selective.buffers)
        selective_numeric = []
        for window in range(args.windows):
            now = collect(window)
            row = {"readout_l2": helpers["relative_l2"](now[0], readouts[window]),
                   **carry_errors(now, (states[window], keys[window], phases[window]))}
            if not all(np.isfinite(value) and value < .02 for value in row.values()):
                raise ValueError(f"selective recurrence diverges from its FP32 oracle: {row}")
            selective_numeric.append(row)

    # Dispatch either projection consecutively so image switching and the CPU
    # consumer are outside these same-input service-time measurements.
    os.sched_setaffinity(0, cores)
    intrinsic = {"input": [], "output": []}
    for name in intrinsic:
        for i in range(12):
            window = i % args.windows
            if name == "input":
                _, timing = projection(lhs[window], in_weights, projected[window])
                microseconds = timing.npu_time / 1000
            elif output_queue is not None:
                parts = output_queue.run("serial")["stages_us"]
                microseconds = sum(parts[-1])
            else:
                _, timing = output(readout[window], output_weights, output_bos[window])
                microseconds = timing.npu_time / 1000
            if i >= 3:
                intrinsic[name].append(microseconds)
    medians = {name: pipe["summarize"](blocks) for name, blocks in logs.items()}
    hybrid_us = medians["hybrid"]
    arithmetic = {"input": 2 * TOKENS * INPUT * 7344, "output": 2 * TOKENS * INNER * INPUT}
    print(json.dumps({
        "kind": "full_mamba_mixer", "layer": args.layer, "windows": args.windows, "threads": args.threads,
        "cpu_mask": args.cpus, "first_token": args.first_token, "selective_phase": args.selective_phase,
        "output_chain": args.output_chain,
        "columns_us": {
            "ggml": ["chain_wall", "reset_state"],
            "hybrid": ["chain_wall", "input_and_recurrence_wall", "input_projection_wall", "recurrence_wall",
                       "input_projection_hrx", "recurrence_hrx", "readout_pack", "output_projection_wall",
                       "output_projection_hrx", "output_widen", "first_group_admission", "later_groups_admission",
                       "selective_projection_cpu", "selective_projection_exposed",
                       *(["output_chain_us"] if args.output_chain else
                         [f"output_hrx_window_{window}" for window in range(args.windows)])],
        },
        "blocks": logs, "median_us": medians, "numeric_per_window": numeric,
        "against_uncorrected_bf16_numeric" if selective else "same_bf16_projection_numeric_per_window": same_projection,
        "same_selective_projection_oracle": selective_numeric,
        "soc_energy_blocks": energy,
        "intrinsic_samples_us": intrinsic,
        "intrinsic_tflops_useful": {name: arithmetic[name] / median(samples) / 1e6 for name, samples in intrinsic.items()},
        "hrx_share_of_wall": (hybrid_us[4] + hybrid_us[5] + hybrid_us[8]) / hybrid_us[0],
        "useful_recurrence_head_tokens_per_ms": args.windows * HEADS * TOKENS * 1000 / hybrid_us[5],
        "capture_sha256": sha256(args.capture.read_bytes()).hexdigest(),
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "model", "projection-bundle", "output-bundle",
                 "private-library", "ggml-library", "ggml-recurrence-library", "artifacts"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--first-token", type=int, default=0)
    parser.add_argument("--selective-phase", choices=("angles", "dt", "both"))
    parser.add_argument("--selective-library", type=Path)
    parser.add_argument("--energy", action="store_true", help="integrate SoC power over each sustained ABBA block")
    parser.add_argument("--output-chain", action="store_true", help="use one HRX command chain and publish only new inputs")
    parser.add_argument("--parameter-archive", type=Path, help="optionally check the layer's exported gain/bias records")
    parser.add_argument("--windows", type=int, default=3, choices=(2, 3, 4))
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--dispatch-diagnostic", action="store_true",
                        help="report individual output-projection HRX calls without repeating the GGML comparison")
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    args = parser.parse_args()
    args.threads = len(args.cpus)
    if args.samples < 1 or args.warmup < 1 or len(set(args.cpus)) != args.threads:
        parser.error("samples and warmup must be positive, and CPU ids distinct")
    pipe = run_path(str(SCRIPTS / "mamba-wave-pipeline.py"))
    if args.selective_phase and args.selective_library is None:
        parser.error("--selective-phase requires --selective-library")
    if args.output_chain and args.dispatch_diagnostic:
        parser.error("the per-window dispatch diagnostic requires separate output submissions")
    hidden = pipe["load_capture"](args.capture, args.windows, args.first_token)
    with iron.set_current_device(NPU2()):
        setup = pipe["setup"](args)
        with ExitStack() as resources:
            native = resources.enter_context(NativeLayer(args.ggml_library, args.model, setup[2], args.cpus, args.layer))
            selective = (SelectiveProjection(args.selective_library, args.selective_phase, native, hidden, args.cpus)
                         if args.selective_phase else None)
            if selective is not None:
                resources.callback(selective.close)
            measure(args, pipe, setup, native, hidden, resources, selective)


if __name__ == "__main__":
    main()
