#!/usr/bin/env python3
"""Summarize AIE trace events for the two-wave B/C pack worker."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(path, waits=False, wave_count=2):
    events = json.loads(Path(path).read_text())
    pending = {}
    durations = defaultdict(list)
    per_core = defaultdict(lambda: defaultdict(list))
    markers = defaultdict(dict)
    copies = defaultdict(list)
    stalls = defaultdict(list)
    first_marker = {}
    names = {event["pid"]: event["args"]["name"] for event in events
             if event.get("name") == "process_name"}
    for event in events:
        if "ts" not in event:
            continue
        key = (event.get("pid"), event.get("tid"), event["name"])
        if event.get("ph") == "B":
            pending[key] = event["ts"]
            if event["name"] in ("INSTR_EVENT_0", "INSTR_EVENT_1"):
                first_marker.setdefault(event["pid"], event["name"])
            if event["name"] == "INSTR_EVENT_0":
                markers[event["pid"]]["start"] = event["ts"]
            elif event["name"] == "INSTR_EVENT_1" and "start" in markers[event["pid"]]:
                copies[event["pid"]].append((markers[event["pid"]].pop("start"), event["ts"]))
        elif event.get("ph") == "E" and key in pending:
            begin = pending.pop(key)
            elapsed = event["ts"] - begin
            durations[event["name"]].append(elapsed)
            per_core[event.get("pid")][event["name"]].append(elapsed)
            if event["name"] == "LOCK_STALL":
                stalls[event["pid"]].append((begin, event["ts"]))

    def stats(values):
        return {"count": len(values), "total_cycles": sum(values),
                "median_cycles": median(values) if values else 0,
                "max_cycles": max(values, default=0)}

    def clipped_stalls(core, start, end):
        return sum(max(0, min(stop, end) - max(begin, start)) for begin, stop in stalls[core])

    if waits:
        return summarize_waits(names, copies, first_marker, clipped_stalls, wave_count)

    wave_report = {}
    for core, intervals in copies.items():
        if len(intervals) not in (16, 32):
            raise ValueError(f"{names[core]} has {len(intervals)} copy markers, expected 16 or 32")
        count = len(intervals) // 2
        waves = [intervals[:count], intervals[count:]]
        wave_report[names[core]] = {
            "waves": [
                {"copy": stats([end - begin for begin, end in wave]),
                 "span_cycles": wave[-1][1] - wave[0][0],
                 "lock_stall_cycles": clipped_stalls(core, wave[0][0], wave[-1][1])}
                for wave in waves
            ],
            "between_waves_cycles": waves[1][0][0] - waves[0][-1][1],
            "between_waves_lock_cycles": clipped_stalls(core, waves[0][-1][1], waves[1][0][0]),
        }
    return {"events": {name: stats(values) for name, values in durations.items()},
            "cores": {str(core): {name: stats(values) for name, values in counters.items()}
                      for core, counters in per_core.items()},
            "copy_waves": wave_report,
            "unclosed_events": len(pending)}


def summarize_waits(names, markers, first_marker, clipped_stalls, wave_count):
    results = {}
    for core, spans in markers.items():
        name = names[core]
        if name.endswith("tile2,4"):
            pattern = ["static_parameters"] * 2 + ["phase", "window", "output_credit"] * 16
        elif name.endswith("tile2,5"):
            pattern = ["qk_panel", "private_panel", "output_credit", "recurrence_compute"] * 16
        elif name.endswith(("tile4,7", "tile5,7")):
            pattern = ["memtile_pair", "output_credit", "output_credit"] * 4
        elif name.endswith("tile2,7"):
            pattern = ["unpack_window", "qk_credit"] * 16
        else:
            raise ValueError(f"unrecognized trace actor {name}")
        if len(spans) == wave_count * len(pattern) - 1 and first_marker[core] == "INSTR_EVENT_1":
            # The worker may start waiting before trace capture arms.
            spans = [None, *spans]
        if len(spans) != wave_count * len(pattern):
            raise ValueError(f"{name} has {len(spans)} complete waits, expected {wave_count * len(pattern)}")
        waves = []
        for wave in range(wave_count):
            events = defaultdict(list)
            incomplete = defaultdict(int)
            for kind, span in zip(pattern, spans[wave * len(pattern):(wave + 1) * len(pattern)], strict=True):
                if span is None:
                    incomplete[kind] += 1
                    continue
                start, end = span
                events[kind].append((end - start, clipped_stalls(core, start, end)))
            waves.append({kind: {"count": len(values),
                                 "incomplete": incomplete[kind],
                                 "interval_cycles": sum(duration for duration, _ in values),
                                 "lock_stall_cycles": sum(stall for _, stall in values),
                                 "max_interval_cycles": max(duration for duration, _ in values)}
                          for kind, values in events.items()})
        results[name] = waves
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--waits", action="store_true", help="decode per-FIFO wait markers")
    parser.add_argument("--waves", type=int, default=2, help="number of causal head waves")
    args = parser.parse_args()
    print(json.dumps(summarize(args.trace, args.waits, args.waves), separators=(",", ":")))


if __name__ == "__main__":
    main()
