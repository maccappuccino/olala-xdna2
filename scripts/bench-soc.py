"""Sample the Radeon driver's SoC telemetry during one llama-bench workload."""

import argparse
import bisect
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time


def measurement(samples, name, begin, end):
    points = [(stamp, values[name]) for stamp, values in samples if name in values]
    stamps = [stamp for stamp, _ in points]
    if len(stamps) < 2 or begin < stamps[0] or end > stamps[-1]:
        return None

    def at(stamp):
        after = bisect.bisect_left(stamps, stamp)
        if stamps[after] == stamp:
            return points[after][1]
        a, va = points[after - 1]
        b, vb = points[after]
        return va + (vb - va) * (stamp - a) / (b - a)

    left = bisect.bisect_right(stamps, begin)
    right = bisect.bisect_left(stamps, end)
    window = [(begin, at(begin)), *points[left:right], (end, at(end))]
    return sum((b - a) * (va + vb) / 2 for (a, va), (b, vb) in zip(window, window[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-seconds", type=float)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.sample_seconds is not None and (args.sample_seconds <= 0 or args.command):
        parser.error("--sample-seconds requires a positive duration and no workload command")
    if args.sample_seconds is None and not args.command:
        parser.error("provide a llama-bench command with one workload and JSON output")
    work = Path(__file__).resolve().parents[1] / ".work"
    prefix = args.prefix.resolve()
    if not prefix.is_relative_to(work):
        parser.error("the output prefix must be in .work")
    device = Path("/sys/class/drm/renderD128/device")
    hwmon, = device.glob("hwmon/hwmon*")
    power = hwmon / "power1_input"
    int(power.read_text())
    sensors = {
        "soc_w": (power, 1e-6),
        "gpu_busy_pct": (device / "gpu_busy_percent", 1),
        "gfx_mhz": (hwmon / "freq1_input", 1e-6),
        "memory_mhz": (hwmon / "freq2_input", 1e-6),
        "gpu_temp_c": (hwmon / "temp1_input", 1e-3),
    }
    for hwmon_name in Path("/sys/class/hwmon").glob("hwmon*/name"):
        if hwmon_name.read_text().strip() == "k10temp":
            sensors["cpu_tctl_c"] = (hwmon_name.with_name("temp1_input"), 1e-3)
            break
    clock_root = Path("/sys/devices/system/cpu/cpufreq")
    selected = os.environ.get("BENCH_CPU_CLOCKS")
    policies = ([clock_root / f"policy{cpu}" for cpu in selected.split(",")] if selected
                else sorted(clock_root.glob("policy*")))
    clock_paths = [policy / "scaling_cur_freq" for policy in policies]
    average_paths = [policy / "cpuinfo_avg_freq" for policy in policies]
    samples = []

    def sample():
        values = {}
        for name, (path, scale) in sensors.items():
            try:
                values[name] = int(path.read_text()) * scale
            except OSError:
                continue
        for key, paths in (("cpu_mhz", clock_paths), ("cpu_avg_mhz", average_paths)):
            if paths:
                try:
                    values[key] = statistics.mean(int(p.read_text()) for p in paths) / 1000
                except OSError:
                    pass
        samples.append((time.monotonic(), values))

    if args.sample_seconds is not None:
        deadline = time.monotonic() + args.sample_seconds
        with prefix.with_suffix(".samples.jsonl").open("w", buffering=1) as output:
            while time.monotonic() < deadline:
                sample()
                output.write(json.dumps(samples.pop()) + "\n")
                time.sleep(0.10)
        return

    starts = {}
    generation_starts = {}
    progress = re.compile(r": (prompt|generation) run (\d+)/\d+$")
    with prefix.with_suffix(".json").open("w") as out, prefix.with_suffix(".log").open("w") as log:
        sample()
        with subprocess.Popen([*args.command, "--progress"], stdout=out, stderr=subprocess.PIPE, text=True) as process:
            def read_progress():
                for line in process.stderr:
                    match = progress.search(line.rstrip())
                    if match:
                        phase, index = match.groups()
                        stamp = time.monotonic()
                        starts.setdefault(int(index), stamp)
                        if phase == "generation":
                            generation_starts.setdefault(int(index), stamp)
                    log.write(line)

            reader = threading.Thread(target=read_progress)
            reader.start()
            while process.poll() is None:
                sample()
                time.sleep(0.10)
            sample()
            reader.join()
            if process.returncode:
                raise SystemExit(process.returncode)
    entry, = json.loads(prefix.with_suffix(".json").read_text())
    tokens = entry["n_prompt"] + entry["n_gen"]
    runs = []
    for index, ns in enumerate(entry["samples_ns"], 1):
        begin = starts[index]
        duration = ns * 1e-9
        end = begin + duration
        values = {name: measurement(samples, name, begin, end)
                  for name in (*sensors, "cpu_mhz", "cpu_avg_mhz")}
        energy = values.pop("soc_w")
        if energy is None:
            raise RuntimeError(f"missing power samples around repetition {index}")
        result = {"seconds": duration, "soc_j": energy, "soc_j_per_token": energy / tokens,
                  "soc_mean_w": energy / duration,
                  **{name: integral / duration for name, integral in values.items() if integral is not None}}
        temperatures = [values["cpu_tctl_c"] for stamp, values in samples
                        if begin <= stamp <= end and "cpu_tctl_c" in values]
        if temperatures:
            result["cpu_peak_tctl_c"] = max(temperatures)
        generation = generation_starts.get(index, begin)
        if entry["n_prompt"] and entry["n_gen"] and begin < generation < end:
            result["estimated_prefill_tokens_s"] = entry["n_prompt"] / (generation - begin)
            result["estimated_decode_tokens_s"] = entry["n_gen"] / (end - generation)
        runs.append(result)
    prefix.with_suffix(".telemetry.json").write_text(json.dumps({"runs": runs, "samples": samples}, indent=2) + "\n")


if __name__ == "__main__":
    main()
