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
flock -w 180 9

run=$(mktemp -d "$work/results/accelerator-audit.XXXXXXXX")
printf '%s\n' "$run"
python3 -B scripts/check-accelerators.py both | tee "$run/access.log"
uname -sr > "$run/kernel.log"
sdk="$work/fastflow/fastflow-sdk-linux-x86_64"
(
    cd "$sdk"
    ./bin/fastflow probe --json > "$run/fastflow-probe.json"
    ./bin/fastflow self-test > "$run/fastflow-test.log" 2>&1
)
grep -F 'self_test.output' "$run/fastflow-test.log"
vulkan="$work/build-vulkan/bin"
model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
"$vulkan/llama-cli" --list-devices > "$run/vulkan-devices.log" 2>&1
grep -E 'Vulkan0:.*(AMD|Radeon)' "$run/vulkan-devices.log"
vulkan_flags=(-v -m "$model" --device Vulkan0 -ngl 99 -t 6 -fa on -p 4 -n 2 -r 1 -o json)
GGML_SCHED_DEBUG=2 "$vulkan/llama-bench" "${vulkan_flags[@]}" > "$run/vulkan.json" 2> "$run/vulkan.log"
grep -m 1 'offloaded .* layers to GPU' "$run/vulkan.log"
grep -m 1 'MAMBA3_MIM.*\[Vulka' "$run/vulkan.log"

export OLALA_XDNA2_NATIVE_LIBRARY="$work/libolala-native-mamba.so"
export OLALA_XDNA2_NATIVE_PROGRAMS="$work/native-programs-v2"
export OLALA_XDNA2_NATIVE_MAMBA_FUSED=1
unset OLALA_XDNA2_NATIVE_LAYERS OLALA_XDNA2_DECODE_LAYERS OLALA_NO_FUSED_MOE
unset OLALA_XDNA2_NATIVE_MAMBA OLALA_XDNA2_NATIVE_ADAPTIVE OLALA_XDNA2_NATIVE_VERIFY
unset OLALA_XDNA2_PREFILL_ONLY OLALA_XDNA2_PROJECTION_V2_FD OLALA_XDNA2_NATIVE_LATENT_PREFILL
unset OLALA_XDNA2_ACT_Q8 OLALA_XDNA2_SINGLE_IMAGE
bench="$work/build-hybrid/bin/llama-bench"
flags=(-m "$model" -ngl 0 -t 6 -fa on --repack 0 -b 1024 -ub 512 -r 3 -o json)
for profile in cpu npu; do
    unset OLALA_XDNA2_NATIVE_LAYERS
    if [[ "$profile" = npu ]]; then export OLALA_XDNA2_NATIVE_LAYERS=36; fi
    "$bench" "${flags[@]}" -p 128,512,1024 -n 0 > "$run/prefill-$profile.json" 2> "$run/prefill-$profile.log"
    "$bench" "${flags[@]}" -p 0 -n 0 -pg 512,128 -pg 1024,64 > "$run/e2e-$profile.json" 2> "$run/e2e-$profile.log"
done
grep -E 'mamba-fused: 29 resident layers, dispatches.*128: 116.*512: 348' "$run/prefill-npu.log"
grep -E 'mamba-fused: 29 resident layers, dispatches.*512: 348' "$run/e2e-npu.log"
