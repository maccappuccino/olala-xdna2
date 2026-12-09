#!/usr/bin/env bash
set -euo pipefail

mode=${1:-compare}
if [[ "$mode" != compare && "$mode" != tune && "$mode" != quality ]]; then
    printf 'Usage: %s [compare|quality|tune]\n' "$0" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data" XDG_STATE_HOME="$work/state"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
python3 -B scripts/check-accelerators.py hip
exec 9>"$work/results/decode-state.lock"
flock -w 600 9

run=$(mktemp -d "$work/results/hip-decode.XXXXXXXX")
printf '%s\n' "$run"
amd="$work/radeon/amd-rocm/root/opt/rocm/core-7.14"
bin="$work/radeon/build-hip-amd/bin"
export ROCM_PATH="$amd"
export LD_LIBRARY_PATH="$amd/lib:$amd/lib/host-math:$amd/llvm/lib:$work/tools/usr/lib/x86_64-linux-gnu"
unset HSA_OVERRIDE_GFX_VERSION
for variable in "${!OLALA_HIP_@}"; do
    unset "$variable"
done
unset OLALA_PORTABLE OLALA_NO_FUSED_MOE GGML_SCHED_DEBUG

model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
corpus="$work/corpus/wiki.test.raw"
test -r "$model"
timeout 30 "$bin/llama-bench" --list-devices > "$run/devices.log" 2>&1
grep -m 1 'gfx1152' "$run/devices.log"
device=$(awk '$1 ~ /^ROCm[0-9]+:$/ && /Radeon 840M/ {sub(/:$/, "", $1); print $1}' "$run/devices.log")
: "${device:?Radeon 840M ROCm device missing}"

flags=(-m "$model" -t 6 -fa on --device "$device" -ngl 99 -b 1024 -ub 512)
if [[ "$mode" == tune ]]; then
    for config in 128:2:before 64:4:candidate 128:4:candidate 128:2:after; do
        IFS=: read -r block split label <<< "$config"
        result="$run/block-$block-split-$split-$label"
        OLALA_HIP_M3_DECODE=1 OLALA_HIP_M3_BLOCK="$block" OLALA_HIP_M3_SPLIT="$split" \
            timeout 240 "$bin/llama-bench" "${flags[@]}" -p 0 -n 32 -r "${REPEATS:-3}" -o json \
            > "$result.json" 2> "$result.log"
    done
    exit
fi

test -r "$corpus"
OLALA_HIP_M3_DECODE=1 OLALA_HIP_M3_DEBUG=1 timeout 120 "$bin/llama-bench" "${flags[@]}" \
    -p 0 -n 0 -pg 128,2 -r 1 -v -o json > "$run/trace.json" 2> "$run/trace.log"
grep -m 1 'offloaded .* layers to GPU' "$run/trace.log"
grep -m 1 '\[M3 V2\] NATIVE DECODE' "$run/trace.log"

if [[ "$mode" == compare ]]; then
    bench=(-p 512 -n 32 -pg 512,32 -r "${REPEATS:-3}" -o json)
    profiles=(generic native)
    for decode in 0 1; do
        profile=${profiles[decode]}
        OLALA_HIP_M3_DECODE="$decode" timeout 240 "$bin/llama-bench" "${flags[@]}" "${bench[@]}" \
            > "$run/$profile.json" 2> "$run/$profile.log"
    done
fi
quality=(-f "$corpus" -c 128 -b 1 -ub 1 -np 1 --chunks 1 -nr)

OLALA_HIP_M3_DECODE=0 timeout 240 "$bin/llama-perplexity" -m "$model" -t 6 -fa on \
    --device none -ngl 0 "${quality[@]}" --kl-divergence-base "$run/cpu.kld" > "$run/quality-cpu.log" 2>&1
profiles=(generic native)
for decode in 0 1; do
    profile=${profiles[decode]}
    OLALA_HIP_M3_DECODE="$decode" timeout 240 "$bin/llama-perplexity" -m "$model" -t 6 -fa on \
        --device "$device" -ngl 99 "${quality[@]}" --kl-divergence --kl-divergence-base "$run/cpu.kld" \
        > "$run/quality-$profile.log" 2>&1
    printf '%s\n' "$profile"
    grep -E '^[[:space:]]+1[[:space:]]+[0-9].*%' "$run/quality-$profile.log"
done
