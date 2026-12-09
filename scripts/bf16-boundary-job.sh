#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
work="$PWD/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data" XDG_STATE_HOME="$work/state"
export PATH="$work/tools/usr/bin:$PATH"
export LD_LIBRARY_PATH="$work/tools/usr/lib/x86_64-linux-gnu"
experiment="$work/bf16-boundary"
src="$experiment/llama.cpp"
build="$experiment/build"
sdk="$work/fastflow/fastflow-sdk-linux-x86_64"
library="$experiment/libolala-bf16-hrx${BF16_BOUNDARY_LIBRARY_SUFFIX:-}.so"
if [[ ${1:-} == --build ]]; then
    mkdir -p "$src"
    if [[ ! -f "$src/CMakeLists.txt" ]]; then
        cp -a --reflink=auto "$work/bf16-xdna/llama.cpp/." "$src/"
    fi
    cp src/projection_ipc.hpp "$src/src/models/projection_ipc.hpp"
    python3 -B scripts/patch-bf16-boundary.py "$src"
    python3 -B scripts/patch-bf16-boundary-ggml.py "$src"
    cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
        -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF > "$experiment/build.log" 2>&1
    cmake --build "$build" -j "${BUILD_JOBS:-8}" --target llama-bench llama-perplexity >> "$experiment/build.log" 2>&1
    g++ -std=c++17 -Wall -Wextra -Werror -O3 -DOLALA_EXPERIMENT_RESIDENT_A_SIMD -fPIC -shared src/native_hrx.cpp \
        -I"$sdk/include" -I"$src/ggml/include" -L"$sdk/lib" -L"$build/bin" \
        -Wl,-rpath,"$sdk/lib:$build/bin" -lhrx -lggml-base -lggml-cpu -o "$library"
    exit
fi
python3 -B scripts/check-accelerators.py npu
exec 9>"$work/results/decode-state.lock"
flock -w 600 9
run=$(mktemp -d "$work/results/bf16-boundary.XXXXXXXX")
printf '%s\n' "$run"
for variable in "${!OLALA_XDNA2_@}"; do unset "$variable"; done
unset OLALA_PORTABLE OLALA_NO_FUSED_MOE OLALA_M_PRIM OLALA_M_CHUNK_SIZE OLALA_GGML_OP OLALA_DUMP_DIR
export OLALA_XDNA2_NATIVE_LIBRARY="$library" OLALA_XDNA2_NATIVE_PROGRAMS="$work/native-programs-v2"
export OLALA_XDNA2_NATIVE_BF16=1 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_XDNA2_NATIVE_LAYERS=36
export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16="$work/results/bf16-xdna.GaFCPU4I/packed"
export OLALA_XDNA2_NATIVE_PROFILE=1 BENCH_CPU_CLOCKS=0-5
model="$work/models/Olala-v1.0-mini-7A1B-bf16.gguf"
if [[ ${1:-} == --export-short ]]; then
    prior=$(realpath -- "${2:?provide a verified 256/512 shared bundle}")
    [[ $prior == "$work/results/"* ]]
    export OPENBLAS_NUM_THREADS=1 NPU_CACHE_HOME="$work/cache/npu"
    PYTHONPATH="$src/gguf-py" "$work/iron/bin/python" -B scripts/export-flm-mamba.py "$model" "$run/short" --tokens 128 \
        > "$run/export-short.log" 2>&1
    mkdir "$run/shared"
    for weight in "$run"/short/layer-*.bfp16; do
        name=${weight##*/}
        cmp "$weight" "$prior/$name"
        ln -s "$prior/$name" "$run/shared/$name"
    done
    for ext in xclbin txn; do
        ln -s "$run/short/mamba-flm-128.$ext" "$run/shared/"
        for count in 256 512; do ln -s "$prior/mamba-flm-$count.$ext" "$run/shared/"; done
    done
    exit
fi
pin=(taskset -c 0-5)
common=(-m "$model" --device none -ngl 0 -t 6 -fa on)
if [[ ${1:-} == --profile-short ]]; then
    bundle=$(realpath -- "${2:?provide a verified 128/256/512 shared bundle}")
    [[ $bundle == "$work/results/"* ]]
    export GGML_OP_PROFILE=1 GGML_OP_PROFILE_TOP=24 GGML_OP_PROFILE_SKIP=1 OLALA_XDNA2_NATIVE_PROFILE=1
    export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16="$bundle"
    export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256="$bundle"
    export OLALA_XDNA2_EXPERIMENTAL_FLM_EXACT128=1
    export OLALA_XDNA2_EXPERIMENTAL_MAMBA_BF16_BOUNDARY=1 OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A_SIMD=1
    bench=("${pin[@]}" "$build/bin/llama-bench" "${common[@]}" --repack 0 -b 512 -ub 128 -r 3 -o json)
    "${bench[@]}" -p 128 -n 0 > "$run/prefill-flm.json" 2> "$run/prefill-flm.log"
    unset OLALA_XDNA2_NATIVE_LAYERS
    "${bench[@]}" -p 128 -n 0 > "$run/prefill-cpu.json" 2> "$run/prefill-cpu.log"
    "${bench[@]}" -p 0 -n 32 > "$run/decode-cpu.json" 2> "$run/decode-cpu.log"
    grep -E '^== ggml CPU op profile|^Native XDNA 2 .*dispatches' "$run"/*.log
    exit
fi
if [[ ${1:-} == --quality-static ]]; then
    bundle=$(realpath -- "${2:?provide a verified 128/256/512 shared bundle}")
    candidate=$(realpath -- "${3:?provide the verified static Q8_0 model}")
    kld=$(realpath -- "${4:?provide a BF16 KLD reference at microbatch 128}")
    [[ $bundle == "$work/results/"* && $candidate == "$work/results/"*/Olala-v1.0-mini-7A1B-bf16-mamba-static-q8.gguf ]]
    [[ $kld == "$work/results/"* ]]
    read -r expected recorded < "${candidate%/*}/mixed.sha256"
    [[ $recorded == "$candidate" ]]
    printf '%s  %s\n' "$expected" "$candidate" | sha256sum --status -c -
    export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16="$bundle"
    export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256="$bundle"
    export OLALA_XDNA2_EXPERIMENTAL_FLM_EXACT128=1 OLALA_XDNA2_EXPERIMENTAL_FLM_STATIC_Q8=1
    export OLALA_XDNA2_EXPERIMENTAL_MAMBA_BF16_BOUNDARY=1 OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A_SIMD=1
    "${pin[@]}" "$build/bin/llama-perplexity" -m "$candidate" "${common[@]:2}" -nr \
        -f "$work/corpus/wiki.test.raw" -c 512 -b 512 -ub 128 -np 1 --chunks 4 \
        --kl-divergence --kl-divergence-base "$kld" > "$run/quality-static.log" 2>&1
    grep -E '^Mean +KLD|^Same top p:|mamba-flm: .*dispatches' "$run/quality-static.log"
    exit
fi
if [[ ${1:-} == --quality-short ]]; then
    bundle=$(realpath -- "${2:?provide a verified 128/256/512 shared bundle}")
    [[ $bundle == "$work/results/"* ]]
    export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16="$bundle"
    export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256="$bundle"
    export OLALA_XDNA2_EXPERIMENTAL_MAMBA_BF16_BOUNDARY=1 OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A_SIMD=1
    quality=("${common[@]}" -nr -f "$work/corpus/wiki.test.raw" -c 512 -b 512 -ub 128 -np 1 --chunks 4)
    OLALA_XDNA2_EXPERIMENTAL_FLM_PAD128=1 "${pin[@]}" "$build/bin/llama-perplexity" "${quality[@]}" \
        --kl-divergence-base "$run/padded.kld" > "$run/padded.log" 2>&1
    OLALA_XDNA2_EXPERIMENTAL_FLM_EXACT128=1 "${pin[@]}" "$build/bin/llama-perplexity" "${quality[@]}" \
        --kl-divergence --kl-divergence-base "$run/padded.kld" > "$run/dedicated.log" 2>&1
    grep -E '^Mean +KLD|^Same top p:|mamba-flm: .*dispatches' "$run/dedicated.log"
    exit
fi
baseline="$OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16"
profiles=(fp32-a bf16-a bf16-b fp32-b)
quality_profiles=(fp32 bf16)
tokens=512
context=512
quality_base="$work/results/bf16-xdna.aOj3dwe7/bf16.kld"
dispatch_counts='256: 0, 512: 116'
if [[ ${1:-} == --compare-m256 || ${1:-} == --smoke-m256 || ${1:-} == --smoke-mixed || ${1:-} == --compare-mixed ]]; then
    tokens=256
    dispatch_counts='256: 116, 512: 0'
    export OPENBLAS_NUM_THREADS=1 NPU_CACHE_HOME="$work/cache/npu"
    if [[ -n ${2:-} ]]; then
        bundle_root=$(realpath -- "$2")
        [[ $bundle_root == "$work/results/"* ]]
        baseline="$bundle_root/standard"
        resident_bundle="$bundle_root/resident"
    else
        baseline="$run/standard"
        resident_bundle="$run/resident"
        PYTHONPATH="$src/gguf-py" "$work/iron/bin/python" -B scripts/export-flm-mamba.py "$model" "$baseline" --tokens 256 \
            > "$run/export-standard.log" 2>&1
        PYTHONPATH="$src/gguf-py" "$work/iron/bin/python" -B scripts/export-flm-mamba.py "$model" "$resident_bundle" --tokens 256 --resident-a \
            > "$run/export-resident.log" 2>&1
    fi
    profiles=(cpu-a bf16-a resident-a resident-b bf16-b cpu-b)
    quality_profiles=(bf16 resident)
fi
if [[ ${1:-} == --compare-resident || ${1:-} == --compare-resident-simd || ${1:-} == --compare-resident-matched ]]; then
    export OPENBLAS_NUM_THREADS=1 NPU_CACHE_HOME="$work/cache/npu"
    resident_bundle=${BF16_BOUNDARY_RESIDENT_BUNDLE:-"$run/resident"}
    if [[ -z ${BF16_BOUNDARY_RESIDENT_BUNDLE:-} ]]; then
        PYTHONPATH="$src/gguf-py" "$work/iron/bin/python" -B scripts/export-flm-mamba.py "$model" "$run/resident" --resident-a \
            > "$run/export.log" 2>&1
    fi
    profiles=(bf16-a resident-a resident-b bf16-b)
    quality_profiles=(bf16 resident)
fi
if [[ ${1:-} == --smoke-mixed || ${1:-} == --compare-mixed ]]; then
    full="$work/results/bf16-xdna.GaFCPU4I/packed"
    shared="$run/shared"
    mkdir "$shared"
    for weight in "$baseline"/layer-*.bfp16; do
        name=${weight##*/}
        cmp "$weight" "$full/$name"
        ln -s "$weight" "$shared/$name"
    done
    for ext in xclbin txn; do
        ln -s "$baseline/mamba-flm-256.$ext" "$shared/"
        ln -s "$full/mamba-flm-512.$ext" "$shared/"
    done
fi
if [[ ${1:-} == --compare-mixed ]]; then
    tokens=768
    context=768
    dispatch_counts='256: 116, 512: 116'
    profiles=(cpu-a bf16-a bf16-b cpu-b)
    quality_profiles=(cpu-a bf16)
    quality_base="$run/cpu-mixed.kld"
fi
microbatch=$((tokens > 512 ? 512 : tokens))
select_profile() {
    unset OLALA_XDNA2_EXPERIMENTAL_MAMBA_BF16_BOUNDARY OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A
    unset OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A_SIMD
    export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16="$baseline"
    export OLALA_XDNA2_NATIVE_LAYERS=36
    unset OLALA_XDNA2_EXPERIMENTAL_FLM_M256 OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256
    dispatch=mamba-flm
    if [[ ${2:-} == --compare-m256 || ${2:-} == --smoke-m256 ]]; then
        export OLALA_XDNA2_EXPERIMENTAL_FLM_M256=1 OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A_SIMD=1
    fi
    if [[ $1 == cpu-* ]]; then
        unset OLALA_XDNA2_NATIVE_LAYERS
        return
    fi
    if [[ ${2:-} == --compare-mixed ]]; then
        export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256="$shared"
        export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16="$shared"
        export OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A_SIMD=1
    fi
    if [[ ${2:-} == --compare-resident-matched ]]; then
        export OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A_SIMD=1
    fi
    if [[ $1 != fp32* ]]; then export OLALA_XDNA2_EXPERIMENTAL_MAMBA_BF16_BOUNDARY=1; fi
    if [[ $1 == resident* ]]; then
        export OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A=1
        export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16="$resident_bundle"
        if [[ ${2:-} == --compare-resident-simd ]]; then
            export OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A_SIMD=1
        fi
        dispatch=mamba-flm-resident-a
    fi
}
if [[ ${1:-} == --smoke-m256 || ${1:-} == --smoke-mixed ]]; then
    select_profile bf16 "$1"
    if [[ $1 == --smoke-mixed ]]; then
        export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256="$shared"
        export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16="$shared"
        export OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A_SIMD=1
    fi
    "${pin[@]}" "$build/bin/llama-bench" "${common[@]}" --repack 0 -b 1024 -ub 512 \
        -p 256,512 -n 0 -r 1 -o json > "$run/mixed.json" 2> "$run/mixed.log"
    if [[ $1 == --smoke-mixed ]]; then
        grep -E 'mamba-flm: 29 resident layers, dispatches.*256: 58, 512: 58' "$run/mixed.log"
    else
        grep -E 'mamba-flm: 29 resident layers, dispatches.*256: 58, 512: 0' "$run/mixed.log"
        grep -E 'mamba-fused: 29 resident layers, dispatches.*256: 0, 512: 58' "$run/mixed.log"
    fi
    exit
fi
for profile in "${profiles[@]}"; do
    select_profile "$profile" "${1:-}"
    python3 -B scripts/bench-soc.py "$run/$profile" "${pin[@]}" "$build/bin/llama-bench" "${common[@]}" \
        --repack 0 -b 1024 -ub "$microbatch" -p 0 -n 0 -pg "$tokens,32" -r 3 -o json
    if [[ $profile != cpu-* ]]; then
        grep -F "$dispatch: 29 resident layers, dispatches {1: 0, 128: 0, $dispatch_counts}" "$run/$profile.log"
    fi
done
for profile in "${quality_profiles[@]}"; do
    select_profile "$profile" "${1:-}"
    kld_args=(--kl-divergence-base "$quality_base")
    if [[ $profile != cpu-* ]]; then kld_args+=(--kl-divergence); fi
    "${pin[@]}" "$build/bin/llama-perplexity" "${common[@]}" \
        -nr -f "$work/corpus/wiki.test.raw" -c "$context" -b "$context" -ub "$microbatch" -np 1 --chunks 4 \
        "${kld_args[@]}" > "$run/quality-$profile.log" 2>&1
    if [[ $profile != cpu-* ]]; then
        grep -E '^Mean +KLD|^Same top p' "$run/quality-$profile.log"
    fi
done
