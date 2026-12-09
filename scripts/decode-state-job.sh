#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
exec 9>"$work/results/decode-state.lock"
flock -w 600 9

python3 -B "$root/scripts/check-accelerators.py" npu

run=$(mktemp -d "$work/results/decode-state.XXXXXXXX")
printf '%s\n' "$run"
export OLALA_XDNA2_NATIVE_LIBRARY="${OLALA_XDNA2_NATIVE_LIBRARY:-$work/libolala-native-decode.so}"
export OLALA_XDNA2_DECODE_PROGRAMS="${OLALA_XDNA2_DECODE_PROGRAMS:-$work/decode-state-program}"
unset OLALA_XDNA2_NATIVE_LAYERS OLALA_XDNA2_DECODE_LAYERS OLALA_XDNA2_DECODE_VERIFY OLALA_XDNA2_KEEP_DECODE_STATE
unset OLALA_XDNA2_NATIVE_MAMBA_FUSED OLALA_XDNA2_NATIVE_ADAPTIVE OLALA_NO_FUSED_MOE

bench="$work/build-hybrid/bin/llama-bench"
model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
common=(-m "$model" -ngl 0 -t 6 -fa on --repack 0 -p 0 -o json)
verify_layers="${VERIFY_LAYERS:-36}"
OLALA_XDNA2_DECODE_LAYERS="$verify_layers" OLALA_XDNA2_DECODE_VERIFY=1 OLALA_XDNA2_KEEP_DECODE_STATE=1 \
    "$bench" "${common[@]}" -pg 128,4 -n 0 -r 1 > "$run/verify.json" 2> "$run/verify.log"
grep -E 'recurrence: [1-9][0-9]* whole-layer steps, [1-9][0-9]* persistent-state reuses' "$run/verify.log"
grep 'recurrence: max sampled relative L2' "$run/verify.log"

if [[ $# -eq 0 ]]; then set -- 0 1 4 36; fi
for layers do
    unset OLALA_XDNA2_DECODE_LAYERS
    if [[ "$layers" == 0 ]]; then
        "$bench" "${common[@]}" -n "${DECODE_TOKENS:-16}" -r "${REPEATS:-3}" \
            > "$run/cpu.json" 2> "$run/cpu.log"
        continue
    fi
    export OLALA_XDNA2_DECODE_LAYERS="$layers"
    for mode in mirrored persistent; do
        unset OLALA_XDNA2_KEEP_DECODE_STATE
        if [[ "$mode" == persistent ]]; then export OLALA_XDNA2_KEEP_DECODE_STATE=1; fi
        "$bench" "${common[@]}" -n "${DECODE_TOKENS:-16}" -r "${REPEATS:-3}" \
            > "$run/$mode-$layers.json" 2> "$run/$mode-$layers.log"
        grep -E 'recurrence: [1-9][0-9]* whole-layer steps' "$run/$mode-$layers.log"
    done
done
