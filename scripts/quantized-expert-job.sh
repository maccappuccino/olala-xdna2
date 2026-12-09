#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state" NPU_CACHE_HOME="$work/cache/npu"
export PYTHONPATH="$work/llama.cpp/gguf-py"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
exec 9>"$work/results/decode-state.lock"
flock -w 600 9

run=$(mktemp -d "$work/results/quantized-expert.XXXXXXXX")
printf '%s\n' "$run"
bf16="$work/models/Olala-v1.0-mini-7A1B-bf16.gguf"
python="$work/iron/bin/python"
test -r "$bf16"
"$work/fastflow/fastflow-sdk-linux-x86_64/bin/fastflow" probe --json > "$run/probe.json"
"$python" -B scripts/pack-xdna-experts.py "$bf16" "$run/weights" --layer 0
timeout 300 "$python" -B scripts/quantized-expert-bench.py "$bf16" "$run/weights/manifest.json" "$run/probe.json" "$@" \
    > "$run/projection.json" 2> "$run/projection.log"
cat "$run/projection.json"
