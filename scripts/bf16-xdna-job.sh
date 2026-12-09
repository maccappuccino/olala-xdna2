#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data" XDG_STATE_HOME="$work/state"
export PATH="$work/tools/usr/bin:$PATH"
export LD_LIBRARY_PATH="$work/tools/usr/lib/x86_64-linux-gnu"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
exec 9>"$work/results/decode-state.lock"
flock -w 600 9

experiment="$work/bf16-xdna"
src="$experiment/llama.cpp"
build="$experiment/build"
sdk="$work/fastflow/fastflow-sdk-linux-x86_64"
library="$experiment/libolala-bf16-hrx.so"
compile_library() {
    g++ -std=c++17 -Wall -Wextra -Werror -O3 -fPIC -shared src/native_hrx.cpp \
        -I"$sdk/include" -I"$src/ggml/include" -L"$sdk/lib" -L"$build/bin" \
        -Wl,-rpath,"$sdk/lib:$build/bin" -lhrx -lggml-base -lggml-cpu -o "$1"
}
if [[ ${1:-} == --build-only ]]; then
    mkdir -p "$src"
    if [[ ! -f "$src/CMakeLists.txt" ]]; then
        cp -a --reflink=auto "$work/llama.cpp/." "$src/"
    fi
    if ! cmp -s src/projection_ipc.hpp "$src/src/models/projection_ipc.hpp"; then
        cp src/projection_ipc.hpp "$src/src/models/projection_ipc.hpp"
    fi
    cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
        -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF > "$experiment/build.log" 2>&1
    cmake --build "$build" -j "${BUILD_JOBS:-8}" --target llama-bench llama-perplexity >> "$experiment/build.log" 2>&1
    compile_library "$library"
    exit
fi

python3 -B scripts/check-accelerators.py npu
test -r "$library"
run=$(mktemp -d "$work/results/bf16-xdna.XXXXXXXX")
printf '%s\n' "$run"
for variable in "${!OLALA_XDNA2_@}"; do unset "$variable"; done
unset OLALA_PORTABLE OLALA_NO_FUSED_MOE
export OLALA_XDNA2_NATIVE_LIBRARY="$library" OLALA_XDNA2_NATIVE_PROGRAMS="$work/native-programs-v2"
model="$work/models/Olala-v1.0-mini-7A1B-bf16.gguf"
common=(-m "$model" --device none -ngl 0 -t "${CPU_THREADS:-6}" -fa on --repack 0 -b 1024 -ub 512)
pin=(taskset -c "${CPU_SET:-0-5}")
bench="$build/bin/llama-bench"
if [[ ${1:-} == --profile-weights ]]; then
    export OLALA_XDNA2_NATIVE_BF16=1 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_XDNA2_NATIVE_LAYERS=36
    export OLALA_XDNA2_WEIGHT_PROFILE=1
    for model in "$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf" "$model"; do
        name=${model##*/}
        "${pin[@]}" "$bench" "${common[@]:2}" -m "$model" -p 512 -n 0 -r 1 -o json \
            > "$run/$name.json" 2> "$run/$name.log"
        grep -F '29 resident layers, dispatches {1: 0, 128: 0, 256: 0, 512: 58}' "$run/$name.log"
        grep -F 'weight staging' "$run/$name.log"
    done
    exit
fi
profiles=(cpu-a npu-a npu-b cpu-b)
quality_profiles=(npu)
if [[ ${1:-} == --compare-precision ]]; then
    profiles=(cpu-a highest-a medium-a medium-b highest-b)
    quality_profiles=(highest medium)
    export BENCH_CPU_CLOCKS="${CPU_SET:-0-5}"
fi
dispatch_name=mamba-fused
record_power=0
if [[ ${1:-} == --compare-precision || ${1:-} == --experimental-flm || ${1:-} == --compact-flm ]]; then
    record_power=1
fi
if [[ ${1:-} == --experimental-flm || ${1:-} == --compact-flm ]]; then
    export NPU_CACHE_HOME="$work/cache/npu"
    export OLALA_XDNA2_NATIVE_LIBRARY="$run/libolala-flm.so"
    export BENCH_CPU_CLOCKS="${CPU_SET:-0-5}"
    compile_library "$OLALA_XDNA2_NATIVE_LIBRARY"
    packing=()
    if [[ ${1:-} == --compact-flm ]]; then
        reference=${FLM_REFERENCE:?set FLM_REFERENCE to the original FastFlowLM run}
        test -r "$reference/packed/mamba-flm-512.xclbin"
        packing=(--compact)
    fi
    PYTHONPATH="$src/gguf-py" OPENBLAS_NUM_THREADS=1 \
        "$work/iron/bin/python" -B scripts/export-flm-mamba.py "$model" "$run/packed" "${packing[@]}" \
        > "$run/export.log" 2>&1
    export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16="$run/packed"
    profiles=(flm)
    quality_profiles=(flm)
    dispatch_name=mamba-flm
    if [[ ${1:-} == --compact-flm ]]; then
        profiles=(flm-a compact-a compact-b flm-b)
        quality_profiles=(flm compact)
    fi
fi

select_programs() {
    export OLALA_XDNA2_NATIVE_PROGRAMS="$work/native-programs-v2"
    if [[ $1 == medium* ]]; then
        export OLALA_XDNA2_NATIVE_PROGRAMS="$work/native-programs-medium"
    fi
    if [[ ${1:-} == compact* ]]; then
        export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16="$run/packed" OLALA_XDNA2_EXPERIMENTAL_FLM_COMPACT=1
        dispatch_name=mamba-flm-compact
    elif [[ -n ${reference:-} ]]; then
        unset OLALA_XDNA2_EXPERIMENTAL_FLM_COMPACT
        export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16="$reference/packed"
        dispatch_name=mamba-flm
    fi
}

record_modes() {
    powerprofilesctl get > "$run/$1.ubuntu-mode"
    "$sdk/bin/fastflow" powermode --json > "$run/$1.npu-mode.json"
}

if ((record_power)); then record_modes before; fi
for profile in "${profiles[@]}"; do
    select_programs "$profile"
    unset OLALA_XDNA2_NATIVE_BF16 OLALA_XDNA2_NATIVE_LAYERS OLALA_XDNA2_NATIVE_MAMBA_FUSED
    if [[ "$profile" != cpu-* ]]; then
        export OLALA_XDNA2_NATIVE_BF16=1 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_XDNA2_NATIVE_LAYERS=36
    fi
    "${pin[@]}" "$bench" "${common[@]}" -p 512 -n 0 -r 3 -o json > "$run/$profile.json" 2> "$run/$profile.log"
    python3 -B scripts/bench-soc.py "$run/energy-$profile" "${pin[@]}" "$bench" "${common[@]}" \
        -p 0 -n 0 -pg 512,32 -r 3 -o json
    if [[ "$profile" != cpu-* ]]; then
        for log in "$run/$profile.log" "$run/energy-$profile.log"; do
            grep -F "$dispatch_name: 29 resident layers, dispatches {1: 0, 128: 0, 256: 0, 512: 116}" "$log"
        done
    fi
done
if ((record_power)); then
    record_modes after
    cmp "$run/before.ubuntu-mode" "$run/after.ubuntu-mode"
    cmp "$run/before.npu-mode.json" "$run/after.npu-mode.json"
fi

quality=(-m "$model" --device none -ngl 0 -t "${CPU_THREADS:-6}" -fa on -nr
         -f "$work/corpus/wiki.test.raw" -c 512 -b 512 -ub 512 -np 1 --chunks 4)
perplexity="$build/bin/llama-perplexity"
unset OLALA_XDNA2_NATIVE_BF16 OLALA_XDNA2_NATIVE_LAYERS OLALA_XDNA2_NATIVE_MAMBA_FUSED
"${pin[@]}" "$perplexity" "${quality[@]}" --kl-divergence-base "$run/bf16.kld" > "$run/quality-cpu.log" 2>&1
for profile in "${quality_profiles[@]}"; do
    select_programs "$profile"
    log="$run/quality-$profile.log"
    OLALA_XDNA2_NATIVE_BF16=1 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_XDNA2_NATIVE_LAYERS=36 \
        "${pin[@]}" "$perplexity" "${quality[@]}" --kl-divergence --kl-divergence-base "$run/bf16.kld" \
        > "$log" 2>&1
    grep -E 'Native XDNA 2|^Mean +KLD:|^Same top p:' "$log"
    grep -F "$dispatch_name: 29 resident layers, dispatches {1: 0, 128: 0, 256: 0, 512: 116}" "$log"
    grep -E '^Mean +KLD: +[0-9]' "$log" > /dev/null
done
