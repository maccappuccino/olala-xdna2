#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data" XDG_STATE_HOME="$work/state"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
python3 -B scripts/check-accelerators.py npu
exec 9>"$work/results/decode-state.lock"
flock -w 180 9

run=$(mktemp -d "$work/results/xdna-energy.XXXXXXXX")
printf '%s\n' "$run"
uname -sr > "$run/kernel.log"
for variable in "${!OLALA_XDNA2_@}"; do
    unset "$variable"
done
unset OLALA_PORTABLE OLALA_NO_FUSED_MOE GGML_SCHED_DEBUG
export OLALA_XDNA2_NATIVE_LIBRARY="$work/libolala-native-mamba.so"
export OLALA_XDNA2_NATIVE_PROGRAMS="$work/native-programs-v2"
bench="$work/build-hybrid/bin/llama-bench"
model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
repeats=${REPEATS:-4}
flags=(-m "$model" --device none -ngl 0 -t 6 -fa on --repack 0 -b 1024 -ub 512
       -p 0 -n 0 -pg 512,32 -r "$repeats" -o json)
for profile in cpu-a npu-a npu-b cpu-b; do
    unset OLALA_XDNA2_NATIVE_LAYERS OLALA_XDNA2_NATIVE_MAMBA_FUSED
    if [[ "$profile" == npu-* ]]; then
        export OLALA_XDNA2_NATIVE_LAYERS=36 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1
    fi
    python3 -B scripts/bench-soc.py "$run/$profile" "$bench" "${flags[@]}"
    if [[ "$profile" == npu-* ]]; then
        grep -F "29 resident layers, dispatches {1: 0, 128: 0, 256: 0, 512: $((29 * (repeats + 1)))}" "$run/$profile.log"
    fi
done

python3 -B - "$run" <<'PY'
import json
from pathlib import Path
from statistics import mean
import sys

directory = Path(sys.argv[1])
for profile in ("cpu-a", "npu-a", "npu-b", "cpu-b"):
    workload, = json.loads((directory / f"{profile}.json").read_text())
    samples = json.loads((directory / f"{profile}.telemetry.json").read_text())["runs"]
    energy = mean(sample["soc_j_per_token"] for sample in samples)
    print(f"{profile}: {workload['avg_ts']:.2f} tokens/s, {energy:.4f} SoC J/token")
PY
