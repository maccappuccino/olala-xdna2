#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state" NPU_CACHE_HOME="$work/cache/npu"
export PYTHONPATH="$work/bf16-boundary/llama.cpp/gguf-py"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"

exec 9>"$work/results/decode-state.lock"
flock -w 180 9
python3 -B scripts/check-accelerators.py npu
run=$(mktemp -d "$work/results/causal-prefill.XXXXXXXX")
printf '%s\n' "$run"
sdk="$work/fastflow/fastflow-sdk-linux-x86_64/bin/fastflow"
record_profiles() {
    powerprofilesctl get
    "$sdk" powermode
}
record_profiles > "$run/profiles-before.txt"
timeout 180 "$work/iron/bin/python" -B scripts/causal-prefill-replay.py "$@" \
    > "$run/replay.jsonl" 2> "$run/replay.log"
record_profiles > "$run/profiles-after.txt"
cmp "$run/profiles-before.txt" "$run/profiles-after.txt"
cat "$run/replay.jsonl"
