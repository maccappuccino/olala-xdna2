#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state" NPU_CACHE_HOME="$work/cache/npu"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
python3 -B scripts/check-accelerators.py npu
exec 9>"$work/results/decode-state.lock"
flock -w 180 9

run=$(mktemp -d "$work/results/quantized-tile.XXXXXXXX")
printf '%s\n' "$run"
export OLALA_PROJECTION_TRACE_DIR="$run"
uname -sr > "$run/kernel.log"
args=()
case ${1:-} in
    "") benchmark=scripts/quantized-tile-bench.py ;;
    --resident-int8) benchmark=scripts/int8-resident-bench.py ;;
    --resident-array) benchmark=scripts/int8-resident-bench.py; args=(--array) ;;
    --stream-array) benchmark=scripts/int8-resident-bench.py; args=(--stream) ;;
    --mamba-int8) benchmark=scripts/mamba-int8-projection.py; args=("${@:2}") ;;
    --mamba-correlation) export PYTHONPATH="$work/bf16-boundary/llama.cpp/gguf-py"; benchmark=scripts/mamba-block-correlation.py; args=("${@:2}") ;;
    --mamba-prepare-qk) export PYTHONPATH="$work/bf16-boundary/llama.cpp/gguf-py"; benchmark=scripts/mamba-prepare-qk.py; args=("${@:2}") ;;
    --mamba-cascade) benchmark=scripts/mamba-int8-cascade.py ;;
    --mamba-cascade-floor) benchmark=scripts/mamba-int8-cascade-floor.py; args=("${@:2}") ;;
    *) exit 2 ;;
esac
timeout 180 "$work/iron/bin/python" -B "$benchmark" "${args[@]}" > "$run/tile.json" 2> "$run/tile.log"
cat "$run/tile.json"
