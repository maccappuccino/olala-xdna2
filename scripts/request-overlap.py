"""Measure two decode streams and one independent prefill on a shared model."""

import argparse
import json
import os
from pathlib import Path
from runpy import run_path
from statistics import median
import subprocess
import time

import numpy as np


measurement = run_path(str(Path(__file__).with_name("bench-soc.py")))["measurement"]


def cpu_affinity(args, needs_overlap, allowed, sysfs=Path("/sys/devices/system/cpu")):
    physical = {}
    frequencies = {}
    for cpu in sorted(allowed):
        root = sysfs / f"cpu{cpu}"
        try:
            core = (root / "topology/core_cpus_list").read_text().strip()
        except OSError as error:
            raise ValueError(f"cannot identify physical core for CPU {cpu}") from error
        physical[cpu] = core
        try:
            frequency = int((root / "cpufreq/cpuinfo_max_freq").read_text())
        except (OSError, ValueError):
            continue
        frequencies[core] = max(frequencies.get(core, 0), frequency)

    def parse_mask(value):
        if value is None:
            return None
        cpus = [int(cpu) for cpu in value.split(",")]
        if len(cpus) != len(set(cpus)) or not set(cpus) <= allowed:
            raise ValueError(f"CPU mask {value} contains duplicates or CPUs outside process affinity")
        return cpus

    def representatives(cpus):
        return list({physical[cpu]: cpu for cpu in reversed(sorted(cpus))}.values())[::-1]

    prefill, decode, serial = map(parse_mask, (args.prefill_cpus, args.decode_cpus, args.serial_cpus))
    cores = representatives(allowed)
    if prefill is None and decode is None:
        tiers = sorted({frequencies.get(physical[cpu], 0) for cpu in cores})
        # Two well-separated maximum clock tiers give a placement hint, independent
        # of Ryzen model, core counts, CPU numbering and current power policy.
        if len(tiers) == 2 and tiers[0] > 0 and tiers[1] >= 1.15 * tiers[0]:
            prefill = [cpu for cpu in cores if frequencies[physical[cpu]] == tiers[1]]
            decode = [cpu for cpu in cores if frequencies[physical[cpu]] == tiers[0]]
            policy = "max-frequency-tiers"
        else:
            middle = (len(cores) + 1) // 2
            prefill, decode = cores[:middle], cores[middle:]
            policy = "physical-core-split"
    else:
        policy = "explicit"
        if prefill is None:
            decode_cores = {physical[cpu] for cpu in decode}
            prefill = [cpu for cpu in cores if physical[cpu] not in decode_cores]
        if decode is None:
            prefill_cores = {physical[cpu] for cpu in prefill}
            decode = [cpu for cpu in cores if physical[cpu] not in prefill_cores]
    if needs_overlap and (not prefill or not decode):
        raise ValueError("concurrent prefill and decode require two nonempty physical core groups")
    if {physical[cpu] for cpu in prefill} & {physical[cpu] for cpu in decode}:
        raise ValueError("prefill and decode masks share a physical core")
    return {
        "prefill_cpus": prefill, "decode_cpus": decode,
        "serial_cpus": serial if serial is not None else representatives(prefill + decode),
        "policy": policy, "allowed_cpus": sorted(allowed),
        "physical_cores": [{"cpu": cpu, "max_khz": frequencies.get(physical[cpu])} for cpu in cores],
    }


def summary(rows, energy_samples):
    results = []
    for row in rows:
        ps, pe = row["prefill_start"], row["prefill_end"]
        ds, de = row["decode_start"], row["decode_end"]
        begin, end = min(ps, ds), max(pe, de)
        seconds = (end - begin) * 1e-9
        token_count = row["prefill_tokens"] + row["decode_tokens"]
        gaps = [gap for times in row["output_times"] for gap in np.diff([ds, *times])]
        energy = measurement(energy_samples, "soc_w", begin * 1e-9, end * 1e-9)
        if energy_samples and energy is None:
            raise RuntimeError("missing samples around the benchmark window")
        results.append({
            "wall_s": seconds,
            "aggregate_tokens_s": token_count / seconds,
            "decode_tokens_s": row["decode_tokens"] / ((de - ds) * 1e-9),
            "prefill_latency_ms": (pe - ps) * 1e-6,
            "first_prefill_ready_ms": (row.get("prefill_ready", [pe])[0] - ps) * 1e-6,
            "first_decode_ready_ms": (min(times[0] for times in row["output_times"]) - begin) * 1e-6,
            "decode_gap_p95_ms": float(np.percentile(gaps, 95) * 1e-6),
            "phase_overlap_ms": max(0, min(pe, de) - max(ps, ds)) * 1e-6,
            "deferred_batches": row.get("deferred_batches", 0),
            "prefill_gate_wait_ms": row.get("deferred_ns", 0) * 1e-6,
            "peak_rss_mib": row["peak_rss_kib"] / 1024,
            **({"soc_j_per_token": energy / token_count} if energy is not None else {}),
        })
    return {key: median(row[key] for row in results) for key in results[0]}


def compare_logits(reference, actual):
    if reference.shape != actual.shape or not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise RuntimeError("invalid logit comparison")

    def log_softmax(logits):
        diff = logits.astype(np.float64) - np.max(logits, axis=-1, keepdims=True)
        return diff - np.log(np.exp(diff).sum(axis=-1, keepdims=True))

    base = log_softmax(reference)
    test = log_softmax(actual)
    return {"last_prefill_top_match": bool(np.array_equal(np.argmax(reference, axis=-1), np.argmax(actual, axis=-1))),
            "last_prefill_kl": float(np.mean(np.sum(np.exp(base) * (base - test), axis=-1)))}


def run_profile(args, profile, power):
    label, mode, npu, batch, prefill = profile
    prefix = args.directory / label
    overridden = {"OLALA_NO_FUSED_MOE", "OLALA_PORTABLE", "GOMP_CPU_AFFINITY",
                  "OMP_PROC_BIND", "OMP_PLACES", "OMP_NUM_THREADS"}
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("OLALA_XDNA2_") and key not in overridden}
    if npu:
        environment.update(OLALA_XDNA2_NATIVE_BF16="1", OLALA_XDNA2_NATIVE_MAMBA_FUSED="1",
                           OLALA_XDNA2_NATIVE_LAYERS="36", OLALA_XDNA2_NATIVE_LIBRARY=str(args.library),
                           OLALA_XDNA2_NATIVE_PROGRAMS=str(args.programs), OLALA_XDNA2_NATIVE_PROFILE="1")
        if prefill == "split":
            environment["OLALA_XDNA2_NATIVE_ADAPTIVE"] = "1"
        if args.flm_bundle:
            environment.update(OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16=str(args.flm_bundle),
                               OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256=str(args.flm_bundle),
                               OLALA_XDNA2_EXPERIMENTAL_MAMBA_BF16_BOUNDARY="1",
                               OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A_SIMD="1")
        if args.flm_m128:
            environment.update(OLALA_XDNA2_NATIVE_ADAPTIVE="1", OLALA_XDNA2_EXPERIMENTAL_FLM_EXACT128="1")
    masks = (args.serial_cpus, args.serial_cpus) if mode == "serial" else (args.prefill_cpus, args.decode_cpus)
    command = [str(args.bench), str(args.model), mode, *masks, str(batch), str(args.steps),
               str(args.repeats), str(prefix.with_suffix(".f32")), prefill]
    if args.flm_m128:
        command.extend(["128", str(args.prefill_lead), str(args.decode_window_ms)])
    samples = []

    def sample():
        if power is not None:
            samples.append((time.monotonic(), {"soc_w": int(power.read_text()) * 1e-6}))

    with prefix.with_suffix(".jsonl").open("w") as out, prefix.with_suffix(".log").open("w") as log:
        sample()
        with subprocess.Popen(command, stdout=out, stderr=log, env=environment) as process:
            while process.poll() is None:
                sample()
                time.sleep(0.10)
            sample()
            if process.returncode:
                raise RuntimeError(f"{label} exited with {process.returncode}, see {log.name}")
    rows = [json.loads(line) for line in prefix.with_suffix(".jsonl").read_text().splitlines()]
    if len(rows) != args.repeats:
        raise RuntimeError(f"{label}: incomplete measurements")
    log = prefix.with_suffix(".log").read_text()
    if npu:
        n128 = 4 * 29 * (args.repeats + 1) if args.flm_m128 else 0
        n512 = 0 if prefill == "split" or args.flm_m128 else 29 * (args.repeats + 1)
        n256 = 58 * (args.repeats + 1) if prefill == "split" else 0
        expected = f"29 resident layers, dispatches {{1: 0, 128: {n128}, 256: {n256}, 512: {n512}}}"
        if expected not in log:
            raise RuntimeError(f"{label}: missing {expected}")
        if args.flm_bundle and f"Native XDNA 2 mamba-flm: {expected}" not in log:
            raise RuntimeError(f"{label}: missing FastFlowLM execution, see {prefix}.log")
    elif any(f"Native XDNA 2 {name}:" in log for name in ("mamba-fused", "mamba-flm")):
        raise RuntimeError(f"{label}: unexpected XDNA 2 dispatch")
    prefix.with_suffix(".telemetry.json").write_text(json.dumps(samples) + "\n")
    n_prefills = 1 if prefill == "single" else 2
    logits = np.fromfile(prefix.with_suffix(".f32"), dtype=np.float32).reshape(n_prefills, -1)
    return rows, summary(rows, samples), logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("directory", "bench", "model", "library", "programs"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--prefill-cpus", help="override the automatically selected prefill CPUs")
    parser.add_argument("--decode-cpus", help="override the automatically selected decode CPUs")
    parser.add_argument("--serial-cpus", help="override the serial control's physical core union")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile", action="append", help="run only the named profile, repeatable")
    parser.add_argument("--reference", type=Path, help="directory with the matching serial-cpu-b2 results")
    parser.add_argument("--prefill-pair", action="store_true", help="compare two separate or batched 256-token prefills")
    parser.add_argument("--flm-bundle", type=Path, help="use a verified FastFlowLM bundle with the BF16 boundary build")
    parser.add_argument("--flm-m128", action="store_true", help="use four M128 microbatches for a 512-token prefill")
    parser.add_argument("--prefill-lead", type=int, choices=range(4), default=0,
                        help="complete this many M128 batches before starting concurrent decode")
    parser.add_argument("--decode-window-ms", type=int, default=0,
                        help="wait for a decode step before admitting a prefill batch if the last step is older")
    args = parser.parse_args()
    if args.flm_m128 and (not args.flm_bundle or args.prefill_pair):
        parser.error("--flm-m128 requires --flm-bundle and a single prefill")
    if args.prefill_lead and not args.flm_m128:
        parser.error("--prefill-lead requires --flm-m128")
    if args.decode_window_ms < 0 or (args.decode_window_ms and (not args.flm_m128 or args.prefill_lead)):
        parser.error("--decode-window-ms requires --flm-m128 without --prefill-lead")
    work = Path(__file__).resolve().parents[1] / ".work"
    if not args.directory.resolve().is_relative_to(work):
        parser.error("output must remain inside .work")
    candidates = sorted(Path("/sys/class/drm/renderD128/device").glob("hwmon/hwmon*/power1_input"))
    power = candidates[0] if len(candidates) == 1 and os.access(candidates[0], os.R_OK) else None
    if args.prefill_pair:
        if args.reference:
            parser.error("--reference is for the single-prefill profiles")
        profiles = [
            ("pair-cpu-batched", "overlap", False, 2, "batched"),
            ("pair-npu-split", "overlap", True, 2, "split"),
            ("pair-npu-batched", "overlap", True, 2, "batched"),
        ]
    else:
        profiles = [
            ("serial-cpu-b2", "serial", False, 2, "single"),
            ("serial-npu-b2", "serial", True, 2, "single"),
            ("overlap-cpu-b2", "overlap", False, 2, "single"),
            ("overlap-npu-b2", "overlap", True, 2, "single"),
            ("overlap-cpu-b1", "overlap", False, 1, "single"),
            ("overlap-npu-b1", "overlap", True, 1, "single"),
        ]
    if args.profile:
        selected = set(args.profile)
        if selected - {p[0] for p in profiles}:
            parser.error("unknown --profile")
        profiles = [p for p in profiles if p[0] in selected]
    try:
        placement = cpu_affinity(args, any(profile[1] == "overlap" for profile in profiles), os.sched_getaffinity(0))
    except ValueError as error:
        parser.error(str(error))
    for key in ("prefill_cpus", "decode_cpus", "serial_cpus"):
        setattr(args, key, ",".join(map(str, placement[key])))
    (args.directory / "affinity.json").write_text(json.dumps(placement, indent=2) + "\n")
    (args.directory / "workload.json").write_text(json.dumps({
        "model": str(args.model), "flm_bundle": str(args.flm_bundle) if args.flm_bundle else None,
        "flm_m128": args.flm_m128, "prefill_lead": args.prefill_lead,
        "decode_window_ms": args.decode_window_ms, "steps": args.steps, "repeats": args.repeats,
        "profiles": [profile[0] for profile in profiles],
    }, indent=2) + "\n")
    print(f"CPU affinity ({placement['policy']}): prefill={args.prefill_cpus}, "
          f"decode={args.decode_cpus}, serial={args.serial_cpus}", flush=True)
    reference = generated = None
    if args.reference:
        reference = np.fromfile(args.reference / "serial-cpu-b2.f32", dtype=np.float32).reshape(1, -1)
        with (args.reference / "serial-cpu-b2.jsonl").open() as source:
            generated = json.loads(next(source))["generated"]
    report = {}
    for profile in profiles:
        label = profile[0]
        rows, metrics, logits = run_profile(args, profile, power)
        if reference is None:
            reference = logits
            generated = rows[0]["generated"]
        report[label] = metrics | compare_logits(reference, logits) | {
            "matching_decode_sequences_across_repetitions":
                sum(a == b for row in rows for a, b in zip(row["generated"], generated)),
            "decode_sequences_across_repetitions": 2 * len(rows),
        }
        (args.directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"{label}: {metrics['aggregate_tokens_s']:.2f} tokens/s", flush=True)


if __name__ == "__main__":
    main()
