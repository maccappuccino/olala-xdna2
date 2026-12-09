#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
python3 -B scripts/check-accelerators.py npu
exec 9>"$work/results/decode-state.lock"
flock -w 600 9

experiment="$work/bf16-xdna"
bin="$experiment/build/bin"
sdk="$work/fastflow/fastflow-sdk-linux-x86_64"
run=$(mktemp -d "$work/results/xdna-unpack.XXXXXXXX")
printf '%s\n' "$run"
library="$run/libolala-unpack.so"
g++ -std=c++17 -Wall -Wextra -Werror -O3 -fPIC -shared -DOLALA_EXPERIMENT_AVX2_UNPACK src/native_hrx.cpp \
    -I"$sdk/include" -I"$experiment/llama.cpp/ggml/include" -L"$sdk/lib" -L"$bin" \
    -Wl,-rpath,"$sdk/lib:$bin" -lhrx -lggml-base -lggml-cpu -o "$library"
for variable in "${!OLALA_XDNA2_@}"; do unset "$variable"; done
unset OLALA_PORTABLE OLALA_NO_FUSED_MOE OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY
export OLALA_XDNA2_NATIVE_BF16=1 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_XDNA2_NATIVE_LAYERS=36
export OLALA_XDNA2_NATIVE_LIBRARY="$library" OLALA_XDNA2_NATIVE_PROGRAMS="$work/native-programs-v2"
export OLALA_XDNA2_NATIVE_PROFILE=1
model="$work/models/Olala-v1.0-mini-7A1B-bf16.gguf"
flags=(-m "$model" --device none -ngl 0 -t 6 -fa on --repack 0 -p 512 -n 0 -r 3 -o json)
for profile in generic-a avx2-a avx2-b generic-b; do
    unset OLALA_XDNA2_NATIVE_AVX2_UNPACK
    if [[ "$profile" == avx2-* ]]; then export OLALA_XDNA2_NATIVE_AVX2_UNPACK=1; fi
    taskset -c "${CPU_SET:-0-5}" "$bin/llama-bench" "${flags[@]}" > "$run/$profile.json" 2> "$run/$profile.log"
    grep -F '29 resident layers, dispatches {1: 0, 128: 0, 256: 0, 512: 116}' "$run/$profile.log"
    grep -F 'us/dispatch' "$run/$profile.log"
done
