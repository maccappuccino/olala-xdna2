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

run=$(mktemp -d "$work/results/mixed-device.XXXXXXXX")
printf '%s\n' "$run"
python3 -B scripts/check-accelerators.py both > "$run/access.log"
bench="$work/build-vulkan/bin/llama-bench"
model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
"$bench" --list-devices > "$run/devices.log" 2>&1
grep -E 'Vulkan0:.*(AMD|Radeon)' "$run/devices.log"
export OLALA_XDNA2_NATIVE_LIBRARY="$work/libolala-native-mamba.so"
export OLALA_XDNA2_NATIVE_PROGRAMS="$work/native-programs-v2"
unset OLALA_XDNA2_NATIVE_LAYERS OLALA_XDNA2_DECODE_LAYERS OLALA_NO_FUSED_MOE
unset OLALA_XDNA2_NATIVE_MAMBA OLALA_XDNA2_NATIVE_ADAPTIVE OLALA_XDNA2_NATIVE_VERIFY
unset OLALA_XDNA2_PREFILL_ONLY OLALA_XDNA2_PROJECTION_V2_FD OLALA_XDNA2_NATIVE_LATENT_PREFILL
unset OLALA_XDNA2_ACT_Q8 OLALA_XDNA2_SINGLE_IMAGE OLALA_XDNA2_NATIVE_MAMBA_FUSED
flags=(-m "$model" -t 6 -fa on --repack 0 -b 512 -ub 512 -p 0 -n 64 -pg 512,64 -r 3 -o json)
vulkan=(--device Vulkan0 --no-host "${VULKAN_NO_HOST:-0}")
if [[ $# -eq 0 ]]; then set -- 0 4 12 24 99; fi
for layers do
    "$bench" "${flags[@]}" "${vulkan[@]}" -ngl "$layers" > "$run/vulkan-$layers.json" 2> "$run/vulkan-$layers.log"
    if [[ "$layers" != 99 ]]; then
        export OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_XDNA2_NATIVE_LAYERS=36
        "$bench" "${flags[@]}" "${vulkan[@]}" -ngl "$layers" > "$run/npu-$layers.json" 2> "$run/npu-$layers.log"
        unset OLALA_XDNA2_NATIVE_MAMBA_FUSED OLALA_XDNA2_NATIVE_LAYERS
        grep -E 'mamba-fused: [1-9][0-9]* resident layers, dispatches.*512: [1-9][0-9]*' "$run/npu-$layers.log"
    fi
done
"$bench" "${flags[@]}" --device none -ngl 0 > "$run/cpu.json" 2> "$run/cpu.log"
export OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_XDNA2_NATIVE_LAYERS=36
"$bench" "${flags[@]}" --device none -ngl 0 > "$run/npu-cpu.json" 2> "$run/npu-cpu.log"
grep -E 'mamba-fused: 29 resident layers, dispatches.*512: 116' "$run/npu-cpu.log"
