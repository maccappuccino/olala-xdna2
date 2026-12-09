#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state" NPU_CACHE_HOME="$work/cache/npu"
export OPENBLAS_NUM_THREADS=1
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
exec 9>"$work/results/decode-state.lock"
flock -w 600 9

run=$(mktemp -d "$work/results/xdna-hardware.XXXXXXXX")
printf '%s\n' "$run"
device=${XDNA_DEVICE:-/dev/accel/accel0}
cc -std=c17 -O2 -Wall -Wextra -Werror -I/usr/include/drm src/xdna_read_info.c -o "$run/xdna-read-info"
"$run/xdna-read-info" "$device" > "$run/before.jsonl"
"$run/xdna-read-info" "$device" 1800 > "$run/telemetry.jsonl" &
sampler=$!
stop_sampler() {
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
}
trap stop_sampler EXIT
timeout 150 "$work/iron/bin/python" -B scripts/xdna-hardware-bench.py "$@" \
    > "$run/kernels.jsonl" 2> "$run/kernels.log"
stop_sampler
trap - EXIT
"$run/xdna-read-info" "$device" > "$run/after.jsonl"
cat "$run/kernels.jsonl"
