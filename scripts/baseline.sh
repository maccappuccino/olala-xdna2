#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work="$root/.work"
backend=${1:-cpu}
threads=${THREADS:-6}
model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
run="$work/results/$backend-t$threads"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state"

case "$backend" in
    cpu) placement=(-ngl 0) ;;
    vulkan) placement=(--device "${VULKAN_DEVICE:-Vulkan0}" -ngl 99) ;;
    *) printf 'Usage: %s [cpu|vulkan]\n' "$0" >&2; exit 2 ;;
esac
bin="$work/build-$backend/bin"
mkdir -p "$run" "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME"
if [[ "$backend" == vulkan ]]; then
    "$bin/llama-cli" --list-devices > "$run/devices.log" 2>&1
    grep -Fi "${VULKAN_DEVICE:-Vulkan0}:" "$run/devices.log" | grep -Ei 'AMD|Radeon'
fi

"$bin/llama-bench" -m "$model" "${placement[@]}" -t "$threads" -fa on --repack 0 \
    -p 512 -n 128 -r 5 -o json > "$run/bench.json" 2> "$run/bench.log"

chat=("$bin/llama-cli" -m "$model" "${placement[@]}" -t "$threads" -fa on -nr -c 4096
    --reasoning-effort disabled --temp 0 --seed 42 -n 64 -st)
"${chat[@]}" -p 'Calcule 17 × 23. Réponds uniquement avec le nombre.' \
    > "$run/quality-fr.log" 2>&1
"${chat[@]}" -p 'Sort the following numbers in ascending order: 12, 3, 7. Respond only with the three numbers separated by commas.' \
    > "$run/quality-en.log" 2>&1
