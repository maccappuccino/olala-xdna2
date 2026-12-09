"""Compare FastFlowLM weight bindings and replay progressive fragment admission.

The progressive replay accepts an Olala causal replay report or a JSON object
with a 'fragments' array. Each fragment has id, sequence, layer, position,
capture_first, rows and ready_us. The optional depends_on array lists fragment
ids that must have finished before it can enter the accelerator. For simulation,
provide a 'service_us' object keyed by dispatch shape or import coalesced timings.
Co-arrival supplied by a hand-written trace is a synthetic scenario.

The virtual clock starts at zero relative to the explicit readiness times.
Hardware replay advances it by measured service without sleeping between runs.
All outputs from a joined dispatch become available at its final synchronization
and BO invalidation.
"""

import argparse
import ctypes
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median
from time import perf_counter_ns

import numpy as np


@dataclass(frozen=True)
class Fragment:
    id: str
    sequence: str
    layer: int
    position: int
    capture_first: int
    rows: int
    ready_us: float
    depends_on: tuple[str, ...] = ()


def read_ready_trace(path, run_index):
    """Load explicit fragment readiness or adapt an existing causal replay report."""
    data = json.loads(path.read_text())
    if "fragments" in data:
        rows = [Fragment(**{**row, "depends_on": tuple(row.get("depends_on", ()))})
                for row in data["fragments"]]
        return rows, data.get("capture_sha256"), data.get("service_us", {})

    runs = data["runs"]
    run = (runs[run_index] if run_index is not None
           else next(run for run in runs if run["mode"] == "pipeline"))
    ready = {event["fragment"]: event["input_ready_ns"] for event in run["events"]
             if event["stage"] == "projection_submit" and "input_ready_ns" in event}
    ready.update({event["fragment"]: event["end_ns"] for event in run["events"]
                  if event["stage"] == "input_prepare"})
    if set(ready) != set(range(len(data["positions"]))):
        raise ValueError("the causal report does not publish readiness for every fragment")
    origin = min(ready.values())
    rows = [Fragment(str(index), "captured-sequence", data["layer"], first,
                     first - data["positions"][0][0], last - first + 1,
                     (ready[index] - origin) / 1000)
            for index, (first, last) in enumerate(data["positions"])]
    serial_samples = {}
    for sample in runs:
        if sample["mode"] != "serial":
            continue
        submit = {event["fragment"]: event["input_ready_ns"] for event in sample["events"]
                  if event["stage"] == "projection_submit" and "input_ready_ns" in event}
        submit.update({event["fragment"]: event["end_ns"] for event in sample["events"]
                       if event["stage"] == "input_prepare"})
        for event in sample["events"]:
            if event["stage"] == "projection_collect" and event["fragment"] in submit:
                index = event["fragment"]
                serial_samples.setdefault(rows[index].rows, []).append(
                    (event["end_ns"] - submit[index]) / 1000)
    return rows, data.get("capture_sha256"), {
        str(size): median(samples) for size, samples in serial_samples.items()
    }


def replay_ready(fragments, dispatch, *, progressive):
    """Advance a virtual clock using service times, never wait to fill a batch."""
    if not fragments:
        raise ValueError("the readiness trace is empty")
    pending = {item.id: item for item in fragments}
    if len(pending) != len(fragments):
        raise ValueError("duplicate fragment id in readiness trace")
    for item in fragments:
        if (item.rows not in (128, 256, 512) or item.position < 0 or item.capture_first < 0
                or not isfinite(item.ready_us) or item.ready_us < 0
                or item.id in item.depends_on or not set(item.depends_on) <= pending.keys()):
            raise ValueError(f"{item.id}: invalid dimensions, readiness or dependency")
    streams = {}
    for item in sorted(fragments, key=lambda row: row.position):
        preceding = streams.setdefault((item.sequence, item.layer), [])
        if preceding and preceding[-1].position + preceding[-1].rows > item.position:
            raise ValueError(f"{item.id}: overlapping positions in a sequence and layer")
        preceding.append(item)

    events = []
    completed = set()
    clock = 0.0
    while pending:
        heads = [stream[0] for stream in streams.values() if stream]
        eligible = [item for item in heads if set(item.depends_on) <= completed]
        if not eligible:
            raise ValueError("readiness trace has a dependency cycle or a position-order conflict")
        first = min(eligible, key=lambda item: (item.ready_us, item.layer, item.position, item.id))
        clock = max(clock, first.ready_us)
        stream = streams[first.sequence, first.layer]
        group = [first]
        total = first.rows
        by_size = {total: group.copy()}
        if progressive:
            for item in stream[1:4]:
                if (item.ready_us > clock or not set(item.depends_on) <= completed
                        or item.position != first.position + total
                        or item.capture_first != first.capture_first + total
                        or total + item.rows > 512):
                    break
                group.append(item)
                total += item.rows
                if total in (256, 512):
                    by_size[total] = group.copy()
        size = max(by_size)
        group = by_size[size]
        service_us = dispatch(group, size)
        if not isfinite(service_us) or service_us <= 0:
            raise ValueError(f"invalid service time for M{size}")
        events.append({"fragments": [item.id for item in group], "layer": first.layer,
                       "positions": [first.position, first.position + size - 1], "rows": size,
                       "start_us": clock, "service_us": service_us,
                       "output_ready_us": clock + service_us,
                       "input_wait_us": {item.id: clock - item.ready_us for item in group}})
        clock += service_us
        for item in group:
            del pending[item.id]
            completed.add(item.id)
        del stream[:len(group)]
    return {"virtual_elapsed_us": clock, "dispatch_count": len(events),
            "service_us": sum(event["service_us"] for event in events), "events": events}


def replay_progressive(context, bundle, manifest, bindings, a, c, k, width, fragments):
    """Replay the same ready trace using separate and progressive admission."""
    programs = {}
    reference = {}
    samples = {"separate": [], "progressive": []}
    try:
        for rows in (128, 256, 512):
            image = (bundle / f"mamba-flm-{rows}.xclbin").read_bytes()
            txn = (bundle / f"mamba-flm-{rows}.txn").read_bytes()
            program = manifest["programs"][str(rows)]
            if (sha256(image).hexdigest() != program["xclbin"]["sha256"]
                    or sha256(txn).hexdigest() != program["txn"]["sha256"]):
                raise ValueError(f"M{rows} program does not match the manifest")
            executable = context.create_executable(image, txn, "MLIR_AIE")
            programs[rows] = executable, context.lookup_export(executable, "MLIR_AIE")

        def execute(group, rows):
            first = group[0]
            executable, ordinal = programs[rows]
            length = rows * width * 2
            start = perf_counter_ns()
            context.dispatch(executable, ordinal, [
                (a[0], first.capture_first * k * 2, rows * k * 2), bindings[str(first.layer)],
                (c[0], 0, length),
            ])
            context.synchronize()
            synced = perf_counter_ns()
            context.invalidate_range(c[0], 0, length)
            published = perf_counter_ns()
            offset = 0
            for item in group:
                end = offset + item.rows * width * 2
                output = bytes(c[1][offset:end])
                if item.id in reference and reference[item.id] != output:
                    raise ValueError(f"{item.id}: BF16 output differs from separate dispatch")
                reference.setdefault(item.id, output)
                offset = end
            dispatch_times.append((synced - start) / 1000)
            return (published - start) / 1000

        for mode in ("separate", "progressive", "progressive", "separate"):
            for attempt in range(13):
                dispatch_times = []
                report = replay_ready(fragments, execute, progressive=(mode == "progressive"))
                report["hrx_us"] = sum(dispatch_times)
                report["logical_weight_bytes"] = sum(
                    bindings[str(event["layer"])][2] for event in report["events"])
                if attempt >= 3:
                    samples[mode].append(report)
    finally:
        for executable, _ in programs.values():
            context.release_executable(executable)
    return {
        "timing": "virtual readiness clock, measured dispatch to host-visible output service",
        "exact_fragments": len(reference),
        "exact_bf16_words": sum(len(output) // 2 for output in reference.values()),
        "modes": {mode: {"hrx_us": median(item["hrx_us"] for item in runs),
                         "virtual_elapsed_us": median(item["virtual_elapsed_us"] for item in runs),
                         "runs": runs} for mode, runs in samples.items()},
    }


def compare_batches(context, bundle, weight, a, c, k, width):
    """Compare two ready fragments with the same fragments in one transaction."""
    programs = {}
    outputs = {}
    samples = {"separate_m256": [], "joined_m512": []}
    try:
        for rows in (256, 512):
            executable = context.create_executable(
                (bundle / f"mamba-flm-{rows}.xclbin").read_bytes(),
                (bundle / f"mamba-flm-{rows}.txn").read_bytes(), "MLIR_AIE")
            programs[rows] = executable, context.lookup_export(executable, "MLIR_AIE")

        def execute(rows, first):
            executable, ordinal = programs[rows]
            context.dispatch(executable, ordinal, [
                (a[0], first * k * 2, rows * k * 2), weight,
                (c[0], first * width * 2, rows * width * 2),
            ])
            context.synchronize()

        for mode in ("separate_m256", "joined_m512", "joined_m512", "separate_m256"):
            for attempt in range(13):
                start = perf_counter_ns()
                if mode == "separate_m256":
                    execute(256, 0)
                    execute(256, 256)
                else:
                    execute(512, 0)
                joined = perf_counter_ns()
                context.invalidate_range(c[0], 0, len(c[1]))
                if attempt >= 3:
                    samples[mode].append((joined - start) / 1000)
            output = bytes(c[1])
            if mode in outputs and output != outputs[mode]:
                raise ValueError(f"{mode}: output changed across passes")
            outputs[mode] = output
    finally:
        for executable, _ in programs.values():
            context.release_executable(executable)
    reference = np.frombuffer(outputs["separate_m256"], dtype=np.uint16)
    combined = np.frombuffer(outputs["joined_m512"], dtype=np.uint16)
    return {"hrx_us": {mode: median(values) for mode, values in samples.items()},
            "exact_bf16_words": int(np.count_nonzero(reference == combined)),
            "total_bf16_words": 512 * width, "samples_us": samples,
            "logical_unique_b_bytes": {"separate_m256": 2 * weight[2], "joined_m512": weight[2]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--native-library", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--coalesced", action="store_true", help="compare two M256 fragments with one M512")
    modes.add_argument("--progressive", type=Path,
                       help="replay explicit JSON fragment readiness or an Olala causal replay report")
    parser.add_argument("--plan-only", action="store_true", help="simulate admission without opening HRX")
    parser.add_argument("--trace-run", type=int, help="select a run in an Olala causal replay report")
    parser.add_argument("--coalesced-timings", type=Path,
                        help="use measured M256/M512 service times from an earlier --coalesced result")
    args = parser.parse_args()
    if not args.progressive and (args.plan_only or args.trace_run is not None or args.coalesced_timings):
        parser.error("--plan-only, --trace-run and --coalesced-timings require --progressive")
    if args.progressive:
        fragments, capture_hash, service = read_ready_trace(args.progressive, args.trace_run)
        if args.coalesced_timings:
            timings = json.loads(args.coalesced_timings.read_text())["hrx_us"]
            service = {"256": timings["separate_m256"] / 2, "512": timings["joined_m512"], **service}
        if args.plan_only:
            def projected_service(_group, rows):
                if str(rows) not in service:
                    raise ValueError(f"no estimate for M{rows}; supply service_us in the trace "
                                     "or use --coalesced-timings")
                return float(service[str(rows)])

            print(json.dumps({"timing": "simulation only", "trace": str(args.progressive),
                              "capture_sha256": capture_hash, "service_estimates_us": service,
                              "modes": {mode: replay_ready(fragments, projected_service,
                                                           progressive=(mode == "progressive"))
                                        for mode in ("separate", "progressive")}}))
            return
    for argument in ("arena", "bundle", "reference", "capture", "native_library"):
        if getattr(args, argument) is None:
            parser.error(f"--{argument.replace('_', '-')} is required for hardware replay")
    run_path(str(Path(__file__).with_name("olala-weight-arena.py")))["verify"](args.arena, args.reference)
    manifest = json.loads((args.arena / "manifest.json").read_text())
    layers = sorted(manifest["layers"], key=int)
    width = manifest["layout"]["output"]
    k = manifest["layout"]["input"]

    from aie.utils.hostruntime.hrxruntime.context import HRXContext

    context = HRXContext.get()
    handles = []

    def allocate(length):
        start = perf_counter_ns()
        handle, address = context.allocate_persistent(length)
        handles.append(handle)
        return handle, memoryview((ctypes.c_ubyte * length).from_address(address)).cast("B"), (perf_counter_ns() - start) / 1000

    metrics = {m: {"allocate_us": 0.0, "read_us": 0.0, "copy_us": 0.0, "flush_us": 0.0}
               for m in ("separate", "arena")}
    bindings = {"separate": {}, "arena": {}}
    try:
        separate = metrics["separate"]
        for layer in () if (args.coalesced or args.progressive) else layers:
            entry = manifest["layers"][layer]
            length = entry["length_bytes"]
            handle, view, elapsed = allocate(length)
            separate["allocate_us"] += elapsed
            start = perf_counter_ns()
            payload = (args.bundle / f"layer-{layer}.bfp16").read_bytes()
            read = perf_counter_ns()
            view[:] = payload
            copied = perf_counter_ns()
            context.flush_range(handle, 0, length)
            separate["read_us"] += (read - start) / 1000
            separate["copy_us"] += (copied - read) / 1000
            separate["flush_us"] += (perf_counter_ns() - copied) / 1000
            if sha256(payload).hexdigest() != entry["sha256"]:
                raise ValueError(f"separate weights do not match arena layer {layer}")
            bindings["separate"][layer] = (handle, 0, length)
        size = manifest["arena_bytes"]
        arena = metrics["arena"]
        handle, view, arena["allocate_us"] = allocate(size)
        start = perf_counter_ns()
        with (args.arena / "weights.bin").open("rb") as stream:
            if stream.readinto(view) != size:
                raise ValueError("short read into the HRX arena")
        read = perf_counter_ns()
        context.flush_range(handle, 0, size)
        arena["read_us"] = (read - start) / 1000
        arena["flush_us"] = (perf_counter_ns() - read) / 1000
        for layer in layers:
            entry = manifest["layers"][layer]
            bindings["arena"][layer] = (handle, entry["offset_bytes"], entry["length_bytes"])

        with args.capture.open("rb") as stream:
            shape = tuple(np.fromfile(stream, dtype="<i4", count=4))
            activation = np.fromfile(stream, dtype="<f4")
        allowed_rows = (128, 256, 512) if args.progressive else (512,)
        if (len(shape) != 4 or shape[1] not in allowed_rows
                or shape != (k, shape[1], 1, 1) or activation.size != shape[1] * k):
            raise ValueError(f"expected an Olala activation capture of {allowed_rows} rows")
        if args.progressive:
            if capture_hash and sha256(args.capture.read_bytes()).hexdigest() != capture_hash:
                raise ValueError("activation capture does not match the readiness trace")
            for item in fragments:
                if (str(item.layer) not in bindings["arena"] or item.capture_first < 0
                        or item.capture_first % 128 or item.capture_first + item.rows > shape[1]):
                    raise ValueError(f"{item.id}: missing arena layer or invalid activation capture slice")
        library = ctypes.CDLL(str(args.native_library.resolve()))
        convert = library.causal_mamba_prepare
        convert.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        convert.restype = None

        a_handle, a, _ = allocate(activation.size * 2)
        convert(activation.ctypes.data, ctypes.addressof(ctypes.c_char.from_buffer(a)), activation.size)
        context.flush_range(a_handle, 0, len(a))
        c_handle, c, _ = allocate(512 * width * 2)
        if args.progressive:
            print(json.dumps({**replay_progressive(context, args.bundle, manifest,
                                                  bindings["arena"], (a_handle, a), (c_handle, c),
                                                  k, width, fragments),
                              "trace": str(args.progressive),
                              "capture_sha256": sha256(args.capture.read_bytes()).hexdigest(),
                              "capture_layers_requested": sorted({item.layer for item in fragments})}))
            return
        if args.coalesced:
            for m in (256, 512):
                program = manifest["programs"][str(m)]
                for extension in ("xclbin", "txn"):
                    path = args.bundle / f"mamba-flm-{m}.{extension}"
                    if sha256(path.read_bytes()).hexdigest() != program[extension]["sha256"]:
                        raise ValueError(f"{path}: executable or transaction does not match the manifest")
            print(json.dumps(compare_batches(context, args.bundle, bindings["arena"][layers[0]],
                                             (a_handle, a), (c_handle, c), k, width)))
            return
        results = {}
        for m in (128, 256, 512):
            image = (args.bundle / f"mamba-flm-{m}.xclbin").read_bytes()
            txn = (args.bundle / f"mamba-flm-{m}.txn").read_bytes()
            program = manifest["programs"][str(m)]
            if (sha256(image).hexdigest() != program["xclbin"]["sha256"]
                    or sha256(txn).hexdigest() != program["txn"]["sha256"]):
                raise ValueError(f"M{m} executable or transaction does not match the manifest")
            executable = context.create_executable(image, txn, "MLIR_AIE")
            try:
                ordinal = context.lookup_export(executable, "MLIR_AIE")
                c_length = m * width * 2

                def run(binding):
                    start = perf_counter_ns()
                    context.dispatch(executable, ordinal, [(a_handle, 0, m * k * 2), binding,
                                                           (c_handle, 0, c_length)])
                    context.synchronize()
                    joined = perf_counter_ns()
                    context.invalidate_range(c_handle, 0, c_length)
                    ready = perf_counter_ns()
                    return (joined - start) / 1000, (ready - start) / 1000

                run(bindings["separate"][layers[0]])
                samples = {"separate": [], "arena": []}
                for index, layer in enumerate(layers):
                    expected = None
                    order = ("separate", "arena") if index % 2 == 0 else ("arena", "separate")
                    for mode in order:
                        samples[mode].append(run(bindings[mode][layer]))
                        if expected is None:
                            expected = bytes(c[:c_length])
                        elif c[:c_length] != expected:
                            raise ValueError(f"M{m} layer {layer}: non-identical output")
                results[m] = {"exact_layers": len(layers), "modes": {
                    mode: {"hrx_us": median(item[0] for item in values),
                           "ready_us": median(item[1] for item in values)}
                    for mode, values in samples.items()
                }}
            finally:
                context.release_executable(executable)
        print(json.dumps({"preparation": metrics, "projections": results,
                          "allocations_weights": {"separate": len(layers), "arena": 1},
                          "host_staging_copy_bytes": {"separate": size, "arena": 0},
                          "logical_weight_bytes_per_dispatch": manifest["layers"][layers[0]]["length_bytes"]}))
    finally:
        for handle in reversed(handles):
            context.release_buffer(handle)


if __name__ == "__main__":
    main()
