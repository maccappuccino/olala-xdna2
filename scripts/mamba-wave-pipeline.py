"""Measure grouped private preparation and continuous Olala M128 recurrences."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from runpy import run_path
from statistics import median
from time import perf_counter_ns

import aie.iron as iron
from aie.iron.device import NPU2
from aie.utils.npukernel import NPUKernel
from gguf import GGMLQuantizationType, GGUFReader
from ml_dtypes import bfloat16
import numpy as np


SCRIPTS = Path(__file__).resolve().parent
HEADS, LANES, TOKENS, WIDTH, RANK, FRAGMENT = 48, 8, 128, 128, 4, 32
PROJECTION_WIDTH, PROJECTION_INPUT = 7680, 1536
BLOCKS, SIDECAR, PARAMETERS, STATIC, PACKET = 16, 3488, 11520, 1280, 256
RECORDS = BLOCKS + WIDTH // 8
EPSILON = np.float32(1e-6)


def load_capture(path, windows, first_token=0):
    with path.open("rb") as stream:
        width, rows, one, one2 = np.fromfile(stream, dtype="<i4", count=4)
        if ((width, one, one2) != (PROJECTION_INPUT, 1, 1) or first_token < 0
                or rows < first_token + windows * TOKENS):
            raise ValueError(f"{path} does not contain {windows} contiguous M128 activations")
        stream.seek(first_token * PROJECTION_INPUT * 4, 1)
        return np.fromfile(stream, dtype="<f4", count=windows * TOKENS * PROJECTION_INPUT).reshape(
            windows, TOKENS * PROJECTION_INPUT)


def setup(args):
    helpers = run_path(str(SCRIPTS / "mamba-block-correlation.py"))
    producer = run_path(str(SCRIPTS / "mamba-private-native.py"))["PrivateProducer"]
    reader = GGUFReader(args.model)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    layer = getattr(args, "layer", 0)

    @lru_cache(maxsize=None)
    def tensor_f32(name, shape):
        if name.startswith("blk.0."):
            name = f"blk.{layer}." + name.removeprefix("blk.0.")
        entry = tensors[name]
        data = entry.data.view(bfloat16) if entry.tensor_type == GGMLQuantizationType.BF16 else entry.data
        return data.reshape(shape).astype(np.float32)

    eps = reader.fields["olala.attention.layer_norm_rms_epsilon"]
    if eps.parts[eps.data[0]][0] != EPSILON:
        raise ValueError("the Olala RMS epsilon differs from the precompiled images")
    norms = np.concatenate([tensor_f32(f"blk.0.ssm_{name}_norm.weight", (WIDTH,)) for name in ("b", "c")])
    biases = np.stack([tensor_f32(f"blk.0.ssm_{name}_bias", (HEADS, RANK, WIDTH))
                       for name in ("b", "c")], axis=1).reshape(HEADS, -1)
    expected = np.concatenate((np.broadcast_to(norms, (HEADS, 2 * WIDTH)), biases), axis=1)
    if args.parameter_archive is None:
        constants = expected
    else:
        constants = np.fromfile(args.parameter_archive / "parameters.f32", dtype="<f4").reshape(HEADS, STATIC)
        np.testing.assert_array_equal(constants.view(np.uint32), expected.view(np.uint32))

    hidden = load_capture(args.capture, args.windows, getattr(args, "first_token", 0))

    bundle = args.projection_bundle
    projection = NPUKernel(bundle / "mamba-flm-128.xclbin", bundle / "mamba-flm-128.txn", num_host_bos=3)
    lhs = [iron.tensor(row.astype(bfloat16), device="npu") for row in hidden]
    rhs = iron.tensor(np.fromfile(bundle / f"layer-{layer}.bfp16", dtype=np.uint8), device="npu")
    projected = [iron.zeros((TOKENS * PROJECTION_WIDTH,), dtype=bfloat16, device="npu") for _ in lhs]
    source = [buffer.data.view(np.uint16).reshape(TOKENS, PROJECTION_WIDTH) for buffer in projected]
    return helpers, producer, tensor_f32, constants, projection, lhs, rhs, projected, source


def private_buffers(constants, group_waves, lanes=LANES):
    heads = lanes * group_waves
    operands, params, operands_view, params_view = [], [], [], []
    for group in range(len(constants) // heads):
        op = iron.zeros((heads * BLOCKS * 2 * SIDECAR,), dtype=bfloat16, device="npu")
        coeff = iron.zeros((heads * PARAMETERS,), dtype=np.float32, device="npu")
        view = coeff.data.reshape(heads, PARAMETERS)
        view[:, :STATIC] = constants[group * heads:(group + 1) * heads]
        dims = (BLOCKS, lanes, 2, SIDECAR)
        operands_view.append(op.data.view(np.uint16).reshape(dims if group_waves == 1 else (group_waves, *dims)))
        params_view.append(view)
        operands.append(op)
        params.append(coeff)
    return operands, params, operands_view, params_view


def summarize(blocks):
    return [median(column) for column in zip(*(row for block in blocks for row in block), strict=True)]


def profile_private(args, setup_data):
    _, cls, tensor_f32, constants, projection, lhs, rhs, projected, source = setup_data
    projection(lhs[0], rhs, projected[0])
    projected[0]._sync_from_device()

    old_params = iron.zeros((HEADS * PARAMETERS,), dtype=np.float32, device="npu")
    old_operands = iron.zeros((HEADS * BLOCKS * 2 * SIDECAR,), dtype=bfloat16, device="npu")
    old_coeff = old_params.data.reshape(HEADS, PARAMETERS)
    old_coeff[:, :STATIC] = constants
    old_sidecar = old_operands.data.view(np.uint16).reshape(HEADS // LANES, BLOCKS, LANES, 2, SIDECAR)
    producer = cls(args.private_library, tensor_f32, EPSILON, HEADS, LANES, args.threads)
    old = producer.bind(source[0], old_sidecar, old_coeff)
    group_ops, group_params, packed, coeffs = private_buffers(constants, args.group_waves)
    grouped = producer.bind_grouped(source[0], packed, coeffs, group_size=args.group_waves)
    if args.compare_simd:
        simd = producer.bind_grouped(source[0], packed, coeffs, group_size=args.group_waves, simd_gates=True)
    stages = producer.bind_grouped(source[0], packed, coeffs, group_size=args.group_waves, profile=True,
                                  simd_gates=args.compare_simd)

    def prepare_groups(plan):
        plan.prepare_shared()
        for group in range(len(group_ops)):
            plan.produce(group)

    old()
    prepare_groups(simd if args.compare_simd else grouped)
    heads = LANES * args.group_waves
    for group, (ops, pars) in enumerate(zip(packed, coeffs, strict=True)):
        np.testing.assert_array_equal(ops.reshape(-1).view(np.uint16),
                                      old_sidecar[group * args.group_waves:(group + 1) * args.group_waves].ravel())
        np.testing.assert_array_equal(pars.view(np.uint32), old_coeff[group * heads:(group + 1) * heads].view(np.uint32))

    group_buffers = (*group_ops, *group_params)
    if args.compare_simd:
        mode = {"scalar": (lambda: prepare_groups(grouped), group_buffers),
                "avx512": (lambda: prepare_groups(simd), group_buffers)}
    else:
        mode = {"original": (old, (old_operands, old_params)),
                "grouped": (lambda: prepare_groups(grouped), group_buffers)}
    control, candidate = mode
    logs = {name: [] for name in mode}
    for name in (control, candidate, candidate, control):
        prepare, buffers = mode[name]
        samples = []
        for i in range(args.samples + args.warmup):
            t0 = perf_counter_ns()
            prepare()
            t1 = perf_counter_ns()
            for buffer in buffers:
                buffer._sync_to_device()
            t2 = perf_counter_ns()
            if i >= args.warmup:
                samples.append([(t1 - t0) / 1000, (t2 - t1) / 1000, (t2 - t0) / 1000])
        logs[name].append(samples)
    cpu_phases = []
    for _ in range(args.samples):
        prepare_groups(stages)
        cpu_phases.append([float(stages.shared_ns) / 1000, *(stages.profile_ns.sum(axis=0) / 1000)])
    print(json.dumps({"kind": "private", "columns_us": ["prepare", "flush", "total"],
                      "blocks": logs, "median_us": {name: summarize(blocks) for name, blocks in logs.items()},
                      "profile_fields": ["shared_tanh_wall", "traps_cpu", "phase_cpu", "coeff_pack_cpu",
                                         "value_pack_cpu", "gate_pack_cpu"],
                      "profile_us": cpu_phases, "same_packets_bits": True,
                      "private_bytes": old_operands.nbytes, "params_bytes": old_params.nbytes,
                      "static_param_bytes": HEADS * STATIC * 4}))


def reference_outputs(source, helpers, tensor_f32, selective=None):
    data = np.concatenate([window.view(bfloat16).astype(np.float32) for window in source])
    if selective is not None:
        corrected = np.concatenate(selective)
        stride = corrected.shape[1]
        if stride != 48:
            data[:, 7312:7344] = corrected[:, :32]
        if stride > 32:
            data[:, 128:6288:131] = corrected[:, -HEADS:]
    q, k, v, gate, angles, raw = helpers["fastflow_operands_from_data"](data, tensor_f32, EPSILON)
    bias = tensor_f32("blk.0.ssm_dt_bias", (HEADS,))
    decays = helpers["prepare_recurrence_operands"](q, k, angles, raw, bias)
    dt = np.logaddexp(np.float32(0), raw[:, :, 0] + bias)
    phase = np.cumsum(dt[:, :, None] * (np.tanh(angles)[:, None, :] * np.float32(np.pi)), axis=0)
    sequential = run_path(str(SCRIPTS / "mamba-block-recurrence.py"))["sequential"]
    skip = tensor_f32("blk.0.ssm_d", (HEADS,))
    mimo = tensor_f32("blk.0.ssm_mimo_o", (HEADS, RANK, 64))
    readouts = np.empty((len(source), HEADS, 2, TOKENS, FRAGMENT), dtype=np.float32)
    states = np.empty((len(source), HEADS, 2, WIDTH * FRAGMENT), dtype=np.float32)
    for head in range(HEADS):
        keys = np.pad(k[:, head], ((1, 0), (0, 0), (0, 0)))
        for side in range(2):
            fragment = slice(side * FRAGMENT, (side + 1) * FRAGMENT)
            values = np.pad(v[:, head, :, fragment], ((1, 0), (0, 0), (0, 0)))
            state = np.zeros((FRAGMENT, WIDTH), dtype=np.float32)
            for window in range(len(source)):
                start, stop = window * TOKENS, (window + 1) * TOKENS
                span, extended = slice(start, stop), slice(start, stop + 1)
                state, readout = sequential(state, keys[extended], values[extended], q[span, head],
                                            *(decay[span, head] for decay in decays))
                z = gate[span, head, :, fragment]
                gate_coeff = (z * np.exp(-np.logaddexp(np.float32(0), -z))) * mimo[head, :, fragment]
                readouts[window, head, side] = ((readout + skip[head] * values[start + 1:stop + 1])
                                                * gate_coeff).sum(axis=1)
                states[window, head, side] = helpers["pack"](state)
    return readouts, states, phase[TOKENS - 1::TOKENS], k[TOKENS - 1::TOKENS]


def build_schedule(args, setup_data, group_waves, simd_gates=False, threads=None, simd_values=False,
                   selective=None, initial_state=None, previous_value=None, recurrence_dispatch=None, lanes=LANES,
                   carry_out_stride=640):
    _, cls, tensor_f32, constants, projection, lhs, rhs, projected, source = setup_data
    group_heads = group_waves * lanes
    if HEADS % group_heads:
        raise ValueError("the recurrence group must divide the 48 Olala heads")
    if carry_out_stride != 640 and (len(source) != 1 or initial_state is None):
        raise ValueError("the strided return requires an explicit canonical carry for each window")
    groups = range(HEADS // group_heads)
    image = args.artifacts / f"packed_w{group_waves}"
    if recurrence_dispatch is None:
        kernel = NPUKernel(image.with_suffix(".xclbin"), image.with_suffix(".txn"), num_host_bos=7)

        def recurrence_dispatch(group, *tensors):
            return kernel(*tensors)
    original = private_buffers(constants, group_waves, lanes)
    # Only the first group's BOs need a second slot. Other groups finish their
    # NPU read before their BOs are reused by the next M128 window.
    first_group = private_buffers(constants[:group_heads], group_waves, lanes)
    alternate = tuple(extra + base[1:] for extra, base in zip(first_group, original, strict=True))
    layouts = (original, alternate)
    producer = cls(args.private_library, tensor_f32, EPSILON, HEADS, lanes, threads or args.threads)

    def bind(window, index, previous, incoming_v=None):
        _, _, packed, coeffs = layouts[index % 2]
        options = {"simd_values": True} if simd_values else {}
        if selective is not None:
            options["selective_projection"] = selective.buffers[index]
        if incoming_v is not None:
            options["previous_value"] = incoming_v
        return producer.bind_grouped(window, packed, coeffs, group_size=group_waves, previous_projection=previous,
                                     simd_gates=simd_gates, **options)

    plans = [bind(window, index, None if index == 0 else source[index - 1][-1],
                  previous_value if index == 0 else None)
             for index, window in enumerate(source)]

    def use_input_phase():
        # A nonzero block marker instructs the existing Q/K kernel to consume
        # the supplied BF16 key and FP32 phase even at a dispatch boundary.
        for layout in layouts:
            for parameters in layout[3]:
                parameters[:, STATIC + 513] = 1.0

    use_input_phase()

    def new_results(initial=False):
        state = iron.zeros((group_heads * RECORDS * 2 * PACKET,), dtype=np.float32, device="npu")
        carry = iron.zeros((group_heads * (640 if initial else carry_out_stride),), dtype=np.float32, device="npu")
        if initial:
            carry.data.reshape(group_heads, 640)[:, :WIDTH // 4] = 1.0
        return state, carry

    zero = new_results(initial=True)
    initial = [zero for _ in groups] if initial_state is None else initial_state
    if len(initial) != len(groups):
        raise ValueError("initial state must supply one BO pair per wave group")
    results = [[new_results() for _ in groups] for _ in source]

    def arguments(window, group, reset=False):
        group_ops, group_params, _, _ = layouts[window % 2]
        previous = zero if reset else initial[group] if window == 0 else results[window - 1][group]
        return (projected[window], group_params[group], group_ops[group], *previous, *results[window][group])

    def prepare(plan, group, source_address=None):
        start = perf_counter_ns()
        plan.produce(group, source_address)
        return start, perf_counter_ns()

    def project(window):
        start = perf_counter_ns()
        _, projection_timing = projection(lhs[window], rhs, projected[window])
        projected[window]._sync_from_device()
        return perf_counter_ns() - start, projection_timing.npu_time

    def prepare_first(plan, source_address=None):
        start = perf_counter_ns()
        plan.prepare_shared(source_address)
        return prepare(plan, 0, source_address), perf_counter_ns() - start

    def recur(window, mode, pool, initial_ready=None, prefill_next=False, detail=None, direct_projection=None):
        plan = plans[window]
        prep_times, graph_times = [], []
        admission = []
        graph_hrx = 0
        shared_ns = 0
        upcoming = None
        source_address, binding = direct_projection if direct_projection is not None else (None, None)
        if mode == "overlap":
            ready = initial_ready if initial_ready is not None else pool.submit(prepare_first, plan, source_address)
        else:
            shared_start = perf_counter_ns()
            plan.prepare_shared()
            shared_ns = perf_counter_ns() - shared_start
            prep_times = [pool.submit(prepare, plan, group).result() for group in groups]
        for group in groups:
            if mode == "overlap":
                wait_start = perf_counter_ns()
                if group == 0:
                    times, first_ns = ready.result()
                    shared_ns = first_ns - (times[1] - times[0])
                else:
                    times = ready.result()
                prep_times.append(times)
                admission.append(perf_counter_ns() - wait_start)
                if group + 1 < len(groups):
                    ready = pool.submit(prepare, plan, group + 1, source_address)
                elif prefill_next:
                    upcoming = pool.submit(prepare_first, plans[window + 1])
            graph_start = perf_counter_ns()
            if binding is None:
                _, result = recurrence_dispatch(group, *arguments(window, group))
            else:
                _, result = recurrence_dispatch(group, *arguments(window, group), projection_binding=binding)
            graph_stop = perf_counter_ns()
            graph_times.append((graph_start, graph_stop))
            graph_hrx += result.npu_time
            if detail is not None:
                detail["rec_hrx_groups_ns"].append(result.npu_time)
                detail["rec_wall_groups_ns"].append(graph_stop - graph_start)
        drain_start = perf_counter_ns() if detail is not None else 0
        for group in groups:
            for output in results[window][group]:
                output._sync_from_device()
        if detail is not None:
            detail["rec_drain_ns"] += perf_counter_ns() - drain_start
        return (shared_ns, graph_hrx, prep_times, graph_times, admission, upcoming)

    def measurements(projection_wall, projection_hrx, runs, wall):
        prep_times = [span for run in runs for span in run[2]]
        graph_times = [span for run in runs for span in run[3]]
        overlap = sum(max(0, min(p1, n1) - max(p0, n0)) for p0, p1 in prep_times for n0, n1 in graph_times)
        measured = [projection_wall, sum(run[0] for run in runs), sum(b - a for a, b in prep_times),
                    sum(b - a for a, b in graph_times), sum(run[1] for run in runs), overlap, wall,
                    projection_hrx, sum(next(iter(run[4]), 0) for run in runs), sum(sum(run[4][1:]) for run in runs)]
        return [v / 1000 for v in measured]

    def run_window(window, mode, pool):
        start = perf_counter_ns()
        projection_wall, projection_hrx = project(window)
        run = recur(window, mode, pool)
        return measurements(projection_wall, projection_hrx, [run], perf_counter_ns() - start)

    def run_batch(pool, anticipate, cast=None, consume_window=None, budget=None, after_projection=None,
                  projection_ready=False, direct_projection=None):
        start = perf_counter_ns()
        projection_wall, projection_hrx = 0, 0
        selective_wait = cast_ns = 0
        if budget is not None:
            budget.update(rec_drain_ns=0, rec_hrx_groups_ns=[], rec_wall_groups_ns=[])
        if direct_projection is not None and (len(source) != 1 or not projection_ready or anticipate):
            raise ValueError("the direct Wi panel is tied to one prepared causal window")
        selective_ready = pool.submit(selective.run_all) if selective is not None and not projection_ready else None
        if not projection_ready:
            for window in range(len(source)):
                if cast is not None:
                    before_cast = perf_counter_ns() if budget is not None else 0
                    cast(window, lhs[window])
                    if budget is not None:
                        cast_ns += perf_counter_ns() - before_cast
                wall, hrx = project(window)
                projection_wall += wall
                projection_hrx += hrx
        if after_projection is not None:
            after_projection()
        if selective_ready is not None:
            wait_start = perf_counter_ns()
            selective_ready.result()
            selective.exposed_ns = perf_counter_ns() - wait_start
            selective_wait = selective.exposed_ns
        runs = []
        consumers = []
        upcoming = None
        for window in range(len(source)):
            run = recur(window, "overlap", pool, initial_ready=upcoming,
                        prefill_next=anticipate and window + 1 < len(source), detail=budget,
                        direct_projection=direct_projection)
            upcoming = run[-1]
            runs.append(run)
            if consume_window is not None:
                consumers.append(pool.submit(consume_window, window))
        for consumer in consumers:
            consumer.result()
        timing = measurements(projection_wall, projection_hrx, runs, perf_counter_ns() - start)
        if budget is not None:
            budget.update(cast_ns=cast_ns, selective_wait_ns=selective_wait,
                          selective_compute_ns=selective.compute_ns if selective_ready is not None else 0,
                          wi_wall_ns=projection_wall, wi_hrx_ns=projection_hrx,
                          private_shared_ns=round(1000 * timing[1]), private_group_ns=round(1000 * timing[2]),
                          overlap_ns=round(1000 * timing[5]), first_wait_ns=round(1000 * timing[8]),
                          later_wait_ns=round(1000 * timing[9]))
        return timing

    def collect(window):
        raw_state, raw_carry = zip(*results[window], strict=True)
        data = np.concatenate([buffer.data.reshape(group_heads, 2, RECORDS, PACKET) for buffer in raw_state])
        carry = np.concatenate([buffer.data.reshape(group_heads, 640) for buffer in raw_carry])
        return (data[:, :, :BLOCKS].reshape(HEADS, 2, TOKENS, FRAGMENT),
                data[:, :, BLOCKS:].reshape(HEADS, 2, WIDTH * FRAGMENT),
                carry[:, :64].reshape(HEADS, 2, WIDTH // 4),
                carry[:, 64:320].view(bfloat16).reshape(HEADS, RANK, WIDTH))

    def reset_last():
        last = args.windows - 1
        reset = bind(source[last], last, None)
        use_input_phase()
        reset.prepare_shared()
        for group in groups:
            reset.produce(group)
            recurrence_dispatch(group, *arguments(last, group, reset=True))
            for output in results[last][group]:
                output._sync_from_device()
        return collect(last)

    return run_window, collect, reset_last, run_batch, results


def check_avx512_packets(args, setup_data):
    _, cls, tensor_f32, constants, _, _, _, _, source = setup_data
    scalar_buffers = private_buffers(constants, args.group_waves)
    vector_buffers = private_buffers(constants, args.group_waves)
    _, _, scalar_ops, scalar_coeffs = scalar_buffers
    _, _, vector_ops, vector_coeffs = vector_buffers
    producer = cls(args.private_library, tensor_f32, EPSILON, HEADS, LANES, args.threads)
    for index, window in enumerate(source):
        previous = source[index - 1][-1] if index else None
        methods = ((scalar_ops, scalar_coeffs, False), (vector_ops, vector_coeffs, True))
        for ops, coeffs, simd in methods:
            options = {"simd_values": True} if simd and (args.compare_values or args.compare_lookahead) else {}
            plan = producer.bind_grouped(window, ops, coeffs, previous_projection=previous,
                                         group_size=args.group_waves, simd_gates=simd, **options)
            plan.prepare_shared()
            for group in range(len(ops)):
                plan.produce(group)
        for scalar, vector in zip((*scalar_ops, *scalar_coeffs), (*vector_ops, *vector_coeffs), strict=True):
            np.testing.assert_array_equal(scalar.view(np.uint16), vector.view(np.uint16))


def run_pipeline(args, setup_data):
    helpers, cls, tensor_f32, constants, _, _, _, projected, source = setup_data
    group_waves = args.group_waves
    control_waves = args.compare_group_waves or group_waves
    thread_compare = args.compare_simd_threads is not None
    simd_pipeline = args.compare_simd or thread_compare or args.compare_values or args.compare_lookahead
    candidate = build_schedule(args, setup_data, group_waves, simd_gates=simd_pipeline,
                               threads=args.compare_simd_threads, simd_values=args.compare_values or args.compare_lookahead)
    control = (candidate if control_waves == group_waves and not simd_pipeline
               else build_schedule(args, setup_data, control_waves,
                                   simd_gates=thread_compare or args.compare_values or args.compare_lookahead,
                                   simd_values=args.compare_lookahead))
    control_label, candidate_label = "serial", "overlap"
    if args.compare_simd:
        control_label, candidate_label = "scalar", "avx512"
    if thread_compare:
        control_label, candidate_label = f"avx512_{args.threads}t", f"avx512_{args.compare_simd_threads}t"
    if args.compare_values:
        control_label, candidate_label = "scalar_values", "avx512_values"
    if args.compare_lookahead:
        control_label, candidate_label = "batch", "lookahead"
    schedules = {control_label: control, candidate_label: candidate}
    grouped = {name: [] for name in schedules}
    snapshots = {}
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="olala-private") as pool:
        for mode in (control_label, candidate_label, candidate_label, control_label):
            run_window, collect, _, run_batch, _ = schedules[mode]
            dispatch_mode = "overlap" if simd_pipeline else mode
            block = []
            for i in range(args.samples + args.warmup):
                if args.compare_lookahead:
                    samples = [run_batch(pool, mode == candidate_label)]
                else:
                    samples = [run_window(window, dispatch_mode, pool) for window in range(args.windows)]
                if i >= args.warmup:
                    block.append([sum(column) for column in zip(*samples, strict=True)])
            grouped[mode].append(block)
            actual = tuple(collect(window) for window in range(args.windows))
            if snapshots:
                for got, expected in zip(actual, next(iter(snapshots.values())), strict=True):
                    for current, reference in zip(got, expected, strict=True):
                        np.testing.assert_array_equal(current.view(np.uint16), reference.view(np.uint16))
            snapshots[mode] = actual

    if simd_pipeline:
        check_avx512_packets(args, setup_data)
    readouts, states, phase, keys = reference_outputs(source, helpers, tensor_f32)
    report = []
    for window, (read, state, rotation, key) in enumerate(snapshots[candidate_label]):
        phase_linf = max(float(np.max(np.abs(rotation[:, 0] - np.cos(phase[window])))),
                         float(np.max(np.abs(rotation[:, 1] - np.sin(phase[window])))))
        key_l2 = helpers["relative_l2"](key.astype(np.float32), keys[window])
        read_l2 = max(helpers["relative_l2"](a, b) for a, b in zip(read, readouts[window], strict=True))
        state_l2 = max(helpers["relative_l2"](a, b) for a, b in zip(state, states[window], strict=True))
        if not all(np.isfinite(v) and v < .02 for v in (phase_linf, key_l2, read_l2, state_l2)):
            raise ValueError(f"window {window}: phase {phase_linf}, K {key_l2}, readout {read_l2}, state {state_l2}")
        report.append({"phase_linf": phase_linf, "key_l2": key_l2, "readout_l2_max_head": read_l2,
                       "state_l2_max_head": state_l2})
    checked_reference = args.zero_reference is not None
    if checked_reference:
        image = args.zero_reference
        reference = NPUKernel(image.with_suffix(".xclbin"), image.with_suffix(".txn"), num_host_bos=4)
        ref_sidecars, ref_params, ref_sidecar_view, ref_param_view = private_buffers(constants, HEADS // LANES)
        producer = cls(args.private_library, tensor_f32, EPSILON, HEADS, LANES, args.threads)
        ref_plan = producer.bind_grouped(source[0], ref_sidecar_view, ref_param_view, group_size=HEADS // LANES)
        ref_plan.prepare_shared()
        ref_plan.produce(0)
        ref_state = iron.zeros((HEADS * RECORDS * 2 * PACKET,), dtype=np.float32, device="npu")
        reference(projected[0], ref_params[0], ref_sidecars[0], ref_state)
        data = ref_state.numpy().reshape(HEADS // LANES, RECORDS, LANES, 2, PACKET)
        data = data.transpose(0, 2, 3, 1, 4).reshape(HEADS, 2, RECORDS, PACKET)
        read, state, _, _ = snapshots[candidate_label][0]
        np.testing.assert_array_equal(data[:, :, :BLOCKS].reshape(read.shape).view(np.uint32), read.view(np.uint32))
        np.testing.assert_array_equal(data[:, :, BLOCKS:].reshape(state.shape).view(np.uint32), state.view(np.uint32))
    reset_results = candidate[2]()
    reset_delta = {name: helpers["relative_l2"](value.astype(np.float32), reference.astype(np.float32))
                   for name, value, reference in zip(("readout", "state", "phase", "key"),
                                                      reset_results, snapshots[candidate_label][-1], strict=True)}
    if not all(np.isfinite(v) and v > .02 for v in reset_delta.values()):
        raise ValueError(f"the reset control did not distinguish carried inputs: {reset_delta}")
    print(json.dumps({"kind": "pipeline", "windows": args.windows, "group_waves": group_waves,
                      "control_group_waves": control_waves,
                      "columns_us": ["projection_wall", "shared_private", "private_cpu_elapsed",
                                     "recurrence_wall", "recurrence_hrx", "cpu_recurrence_overlap_wall",
                                     "chain_wall", "projection_hrx", "first_group_admission_wait",
                                     "later_groups_admission_wait"],
                      "blocks": grouped, "median_us": {name: summarize(blocks) for name, blocks in grouped.items()},
                      "oracle_per_window": report, "reset_relative_l2_last": reset_delta,
                      "all_windows_private_packet_bits": simd_pipeline,
                      "same_readout_state_phase_key_bits": True, "first_window_exact_vs_zero_bank": checked_reference}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--projection-bundle", type=Path, required=True)
    parser.add_argument("--private-library", type=Path, required=True)
    parser.add_argument("--parameter-archive", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--zero-reference", type=Path, help="basename of the existing eight-lane zero-start image and TXN")
    parser.add_argument("--profile-private", action="store_true")
    simd = parser.add_mutually_exclusive_group()
    simd.add_argument("--compare-simd", action="store_true",
                      help="compare scalar and AVX-512 SiLU with the same wave grouping and schedule")
    simd.add_argument("--compare-simd-threads", type=int,
                      help="compare this many AVX-512 threads with the AVX-512 --threads control")
    simd.add_argument("--compare-values", action="store_true", help="compare scalar and packed SIMD V with AVX-512 gates")
    simd.add_argument("--compare-lookahead", action="store_true",
                      help="compare batch projection with and without prefetching the next first head group")
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--group-waves", type=int, choices=(1, 2, 3, 6), default=1)
    parser.add_argument("--compare-group-waves", type=int, choices=(1, 2, 3, 6),
                        help="use this many waves per dispatch in the serial control")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    if args.samples < 1 or args.warmup < 0 or args.windows < 1 or args.threads < 1:
        parser.error("windows, threads and samples must be positive, and warmup nonnegative")
    if args.compare_simd_threads is not None and (
        args.compare_simd_threads < 1 or args.compare_simd_threads == args.threads or args.profile_private
    ):
        parser.error("compare-simd-threads requires a different positive thread count and pipeline timing")
    if (args.compare_simd or args.compare_simd_threads is not None or args.compare_values or args.compare_lookahead
            ) and args.compare_group_waves is not None:
        parser.error("the SIMD comparison requires identical group sizes")
    if args.profile_private and (args.compare_values or args.compare_lookahead):
        parser.error("compare-values and compare-lookahead require pipeline timing")
    if not args.profile_private and (args.artifacts is None or args.windows < 2):
        parser.error("the pipeline requires compiled artifacts and at least two M128 windows")
    with iron.set_current_device(NPU2()):
        setup_data = setup(args)
        if args.profile_private:
            profile_private(args, setup_data)
        else:
            run_pipeline(args, setup_data)


if __name__ == "__main__":
    main()
