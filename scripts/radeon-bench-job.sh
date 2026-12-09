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

run=$(mktemp -d "$work/results/radeon.XXXXXXXX")
printf '%s\n' "$run"
python3 -B scripts/check-accelerators.py both > "$run/access.log"
model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
vulkan="$work/build-vulkan/bin/llama-bench"
hybrid="$work/build-hybrid/bin/llama-bench"
community="$work/radeon/build-kiki/bin/llama-bench"
if [[ ! -x "$community" ]]; then
    printf 'Missing community benchmark binary: %s\n' "$community" >&2
    exit 1
fi
"$vulkan" --list-devices > "$run/devices.log" 2>&1
grep 'Vulkan0: AMD Radeon 840M' "$run/devices.log"
unset OLALA_PORTABLE OLALA_NO_FUSED_MOE OLALA_XDNA2_NATIVE_LAYERS OLALA_XDNA2_DECODE_LAYERS
unset OLALA_XDNA2_NATIVE_MAMBA OLALA_XDNA2_NATIVE_MAMBA_FUSED OLALA_XDNA2_NATIVE_LATENT_PREFILL
unset OLALA_XDNA2_PREFILL_ONLY OLALA_XDNA2_PROJECTION_V2_FD OLALA_XDNA2_NATIVE_VERIFY
unset OLALA_XDNA2_NATIVE_ADAPTIVE OLALA_XDNA2_SINGLE_IMAGE OLALA_XDNA2_ACT_Q8
export OLALA_XDNA2_NATIVE_LIBRARY="$work/libolala-native-mamba.so"
export OLALA_XDNA2_NATIVE_PROGRAMS="$work/native-programs-v2"
model_flags=(-m "$model" -t 6 -fa on --repack 0 -b 1024 -ub 512)
flags=("${model_flags[@]}" -p 512 -n 32 -pg 512,32 -r "${REPEATS:-3}" -o json)
experts=(--device Vulkan0 -ngl 0 --no-host 1 -ot 'ffn_(up|down)_exps\.weight=Vulkan0')

"$hybrid" "${flags[@]}" -ngl 0 > "$run/cpu.json" 2> "$run/cpu.log"
OLALA_XDNA2_NATIVE_LAYERS=36 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 \
    "$hybrid" "${flags[@]}" -ngl 0 > "$run/npu.json" 2> "$run/npu.log"
"$vulkan" "${flags[@]}" --device Vulkan0 -ngl 99 > "$run/vulkan-ovh.json" 2> "$run/vulkan-ovh.log"
OLALA_NO_FUSED_MOE=1 "$hybrid" "${flags[@]}" -ngl 0 > "$run/cpu-portable-moe.json" 2> "$run/cpu-portable-moe.log"
OLALA_NO_FUSED_MOE=1 "$vulkan" "${flags[@]}" "${experts[@]}" > "$run/vulkan-experts.json" 2> "$run/vulkan-experts.log"
OLALA_NO_FUSED_MOE=1 OLALA_XDNA2_NATIVE_LAYERS=36 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 \
    "$vulkan" "${flags[@]}" "${experts[@]}" > "$run/npu-vulkan-experts.json" 2> "$run/npu-vulkan-experts.log"

OLALA_NO_FUSED_MOE=1 OLALA_XDNA2_NATIVE_LAYERS=36 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 GGML_SCHED_DEBUG=2 \
    "$vulkan" "${model_flags[@]}" "${experts[@]}" -p 0 -n 0 -pg 512,2 -r 1 -v -o json \
    > "$run/trace.json" 2> "$run/trace.log"
grep -m 1 'MUL_MAT_ID.*ffn_moe_up.*\[Vulka' "$run/trace.log"
grep -m 1 'MUL_MAT_ID.*ffn_moe_down.*\[Vulka' "$run/trace.log"
grep -m 1 'MAMBA3_MIM.*\[ *CPU' "$run/trace.log"
grep -m 1 'mamba-fused: 29 resident layers, dispatches.*512: 58' "$run/trace.log"
dispatches=$((29 * 2 * (${REPEATS:-3} + 1)))
for profile in npu npu-vulkan-experts; do
    grep -E "mamba-fused: 29 resident layers, dispatches.*512: $dispatches\}" "$run/$profile.log"
done

# The community fork stalled during token generation on RADV Krackan.
timeout 120 "$community" "${model_flags[@]}" --device Vulkan0 -ngl 99 \
    -p 512 -n 0 -r "${REPEATS:-3}" -o json \
    > "$run/vulkan-community.json" 2> "$run/vulkan-community.log"
