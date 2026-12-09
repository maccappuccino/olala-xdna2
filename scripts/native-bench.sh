#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work="$root/.work"
mode=${1:-mamba}
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state"
export OLALA_XDNA2_NATIVE_LIBRARY="${OLALA_XDNA2_NATIVE_LIBRARY:-$work/libolala-native-mamba.so}"
export OLALA_XDNA2_NATIVE_PROGRAMS="${OLALA_XDNA2_NATIVE_PROGRAMS:-$work/native-programs-v2}"
unset OLALA_XDNA2_NATIVE_LAYERS OLALA_XDNA2_NATIVE_MAMBA OLALA_XDNA2_NATIVE_MAMBA_FUSED OLALA_XDNA2_PREFILL_ONLY
unset OLALA_XDNA2_NATIVE_VERIFY OLALA_XDNA2_PROJECTION_V2_FD OLALA_NO_FUSED_MOE
unset OLALA_XDNA2_NATIVE_ADAPTIVE
unset OLALA_XDNA2_NATIVE_LATENT_PREFILL

case "$mode" in
    mamba)
        export OLALA_XDNA2_NATIVE_MAMBA=1
        workload=(-p 128,512 -n 0)
        ;;
    mamba-fused)
        export OLALA_XDNA2_NATIVE_MAMBA_FUSED=1
        workload=(-p 128,512 -n 0)
        ;;
    mamba-adaptive)
        export OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_XDNA2_NATIVE_ADAPTIVE=1
        workload=(-p 96,129,192,257,320,500 -n 0)
        ;;
    combined-prefill)
        export OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_XDNA2_NATIVE_LATENT_PREFILL=1
        export OLALA_XDNA2_PREFILL_ONLY=1 OLALA_NO_FUSED_MOE=1
        workload=(-p 128,512 -n 0)
        ;;
    combined-reference)
        export OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_NO_FUSED_MOE=1
        workload=(-p 128,512 -n 0)
        ;;
    latent-prefill)
        export OLALA_XDNA2_PREFILL_ONLY=1 OLALA_NO_FUSED_MOE=1
        workload=(-p 128,512 -n 0)
        ;;
    latent-decode)
        export OLALA_NO_FUSED_MOE=1
        workload=(-p 0 -n 64)
        ;;
    *) printf 'Usage: %s [MODE] [layer-count ...]\n' "$0" >&2; exit 2 ;;
esac
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -eq 0 ]]; then set -- 0 1 4 12 36; fi
run="$work/results/native-$mode${NATIVE_RESULT_SUFFIX:-}"
mkdir -p "$run" "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME"
bench="$work/build-hybrid/bin/llama-bench"
model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
for layers do
    unset OLALA_XDNA2_NATIVE_LAYERS
    if [[ "$layers" != 0 ]]; then
        export OLALA_XDNA2_NATIVE_LAYERS="$layers"
    fi
    "$bench" -m "$model" -ngl 0 -t 6 -fa on --repack 0 "${workload[@]}" -r 3 -o json \
        > "$run/run-$layers.json" 2> "$run/run-$layers.log"
    if [[ "$layers" != 0 ]]; then
        grep 'Native XDNA 2 .*resident layers' "$run/run-$layers.log"
    fi
done
