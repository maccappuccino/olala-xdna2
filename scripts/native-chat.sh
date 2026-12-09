#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME"

export OLALA_XDNA2_NATIVE_LIBRARY="$work/libolala-native-mamba.so"
export OLALA_XDNA2_NATIVE_PROGRAMS="$work/native-programs-v2"
export OLALA_XDNA2_NATIVE_LAYERS=36 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_XDNA2_NATIVE_ADAPTIVE=1
unset OLALA_XDNA2_NATIVE_MAMBA OLALA_XDNA2_NATIVE_VERIFY OLALA_XDNA2_PREFILL_ONLY
unset OLALA_XDNA2_PROJECTION_V2_FD OLALA_NO_FUSED_MOE
unset OLALA_XDNA2_NATIVE_LATENT_PREFILL OLALA_XDNA2_ACT_Q8
unset OLALA_XDNA2_NATIVE_PROFILE OLALA_XDNA2_SINGLE_IMAGE
unset OLALA_XDNA2_DECODE_LAYERS OLALA_XDNA2_DECODE_VERIFY OLALA_XDNA2_KEEP_DECODE_STATE

model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
exec "$work/build-hybrid/bin/llama-cli" -t 6 -fa on -nr -b 512 -ub 512 "$@" -ngl 0 -m "$model"
