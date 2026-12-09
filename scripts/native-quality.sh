#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
run=$(mktemp -d "$work/results/native-quality.XXXXXXXX")
corpus="$work/corpus/wiki.test.raw"
printf '%s  %s\n' 173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08 "$corpus" | sha256sum -c -
export OLALA_XDNA2_NATIVE_LIBRARY="$work/libolala-native-mamba.so"
export OLALA_XDNA2_NATIVE_PROGRAMS="$work/native-programs-v2"
export OLALA_XDNA2_NATIVE_MAMBA_FUSED=1
unset OLALA_XDNA2_NATIVE_LAYERS OLALA_XDNA2_NATIVE_MAMBA OLALA_XDNA2_NATIVE_ADAPTIVE OLALA_XDNA2_NATIVE_VERIFY
unset OLALA_XDNA2_PREFILL_ONLY OLALA_XDNA2_PROJECTION_V2_FD OLALA_NO_FUSED_MOE
unset OLALA_XDNA2_NATIVE_LATENT_PREFILL OLALA_XDNA2_ACT_Q8

tool="$work/build-hybrid/bin/llama-perplexity"
model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
common=(-m "$model" -f "$corpus" -t 6 -fa on -nr -ngl 0 -c 512 -b 512 -ub 512 -np 1 --chunks "${CHUNKS:-8}")
"$tool" "${common[@]}" --kl-divergence-base "$run/cpu.kld" > "$run/cpu.log" 2>&1
OLALA_XDNA2_NATIVE_LAYERS=36 "$tool" "${common[@]}" --kl-divergence \
    --kl-divergence-base "$run/cpu.kld" > "$run/npu.log" 2>&1
grep 'Native XDNA 2 .*resident layers' "$run/npu.log"
printf '%s\n' "$run"
