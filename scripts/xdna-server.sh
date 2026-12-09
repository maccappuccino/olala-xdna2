#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME"
experiment="$work/bf16-xdna"
build="$experiment/build"
if [[ ${1:-} == --build-flm ]]; then
    experiment="$work/bf16-boundary"
    build="$experiment/build"
    test -r "$build/CMakeCache.txt"
    python3 -B scripts/patch-xdna-server.py --flm-chunks
    cp src/projection_ipc.hpp "$experiment/llama.cpp/src/models/projection_ipc.hpp"
    export PATH="$work/tools/usr/bin:$PATH"
    export LD_LIBRARY_PATH="$work/tools/usr/lib/x86_64-linux-gnu"
    cmake --build "$build" -j "${BUILD_JOBS:-8}" --target llama-server > "$experiment/server-build.log" 2>&1
    sdk="$work/fastflow/fastflow-sdk-linux-x86_64"
    g++ -std=c++17 -Wall -Wextra -Werror -O3 -DOLALA_EXPERIMENT_RESIDENT_A_SIMD -fPIC -shared src/native_hrx.cpp \
        -I"$sdk/include" -I"$experiment/llama.cpp/ggml/include" -L"$sdk/lib" -L"$build/bin" \
        -Wl,-rpath,"$sdk/lib:$build/bin" -lhrx -lggml-base -lggml-cpu -o "$experiment/libolala-bf16-hrx-m64.so"
    exit
fi
if [[ ${1:-} == --build-only ]]; then
    test -r "$build/CMakeCache.txt"
    export PATH="$work/tools/usr/bin:$PATH"
    export LD_LIBRARY_PATH="$work/tools/usr/lib/x86_64-linux-gnu"
    python3 -B scripts/patch-xdna-server.py
    cmake --build "$build" -j "${BUILD_JOBS:-8}" --target llama-server > "$experiment/server-build.log" 2>&1
    exit
fi

backend=${1:-npu}
policy=${2:-adaptive}
case "$backend" in cpu|npu|flm) ;; *) printf 'Expected cpu, npu or flm\n' >&2; exit 2 ;; esac
case "$policy" in stock|throughput|latency|adaptive|adaptive256|adaptive128|adaptive128native) ;; *) printf 'Unknown scheduling policy\n' >&2; exit 2 ;; esac
slots=${SERVER_SLOTS:-4}
if ! [[ "$slots" =~ ^[1-9][0-9]?$ ]] || ((slots > 32)); then
    printf 'SERVER_SLOTS must be in 1..32\n' >&2
    exit 2
fi
for variable in "${!OLALA_XDNA2_@}"; do unset "$variable"; done
unset OLALA_PORTABLE OLALA_NO_FUSED_MOE
if [[ "$policy" == adaptive256 ]]; then
    [[ "$backend" == flm ]]
    export OLALA_XDNA2_SERVER_FLM_256=1
    policy=adaptive
fi
if [[ "$policy" == adaptive128 ]]; then
    [[ "$backend" == flm ]]
    export OLALA_XDNA2_EXPERIMENTAL_FLM_PAD128=1
    policy=adaptive
fi
if [[ "$policy" == adaptive128native ]]; then
    [[ "$backend" == flm ]]
    export OLALA_XDNA2_EXPERIMENTAL_FLM_EXACT128=1
    policy=adaptive
fi
export OLALA_XDNA2_SERVER_POLICY="$policy"
if [[ -n ${SERVER_DECODE_THREADS:-} ]]; then
    [[ "$backend" == flm && "$SERVER_DECODE_THREADS" =~ ^[1-9][0-9]?$ ]] || exit 2
    export OLALA_XDNA2_SERVER_DECODE_THREADS="$SERVER_DECODE_THREADS"
fi
if [[ ${SERVER_TRACE:-0} == 1 ]]; then export OLALA_XDNA2_SERVER_TRACE=1; fi
if [[ "$backend" != cpu ]]; then
    python3 -B scripts/check-accelerators.py npu 1>&2
    export OLALA_XDNA2_NATIVE_BF16=1 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1
    export OLALA_XDNA2_NATIVE_ADAPTIVE=1 OLALA_XDNA2_NATIVE_LAYERS=36
    export OLALA_XDNA2_NATIVE_LIBRARY="$experiment/libolala-bf16-hrx.so"
    export OLALA_XDNA2_NATIVE_PROGRAMS="$work/native-programs-v2"
fi
if [[ "$backend" == flm ]]; then
    experiment="$work/bf16-boundary"
    build="$experiment/build"
    bundle=$(realpath -- "${SERVER_FLM_BUNDLE:?set SERVER_FLM_BUNDLE to a verified shared FastFlowLM bundle}")
    [[ $bundle == "$work/results/"* ]]
    test -r "$bundle/mamba-flm-256.xclbin"
    test -r "$bundle/mamba-flm-512.xclbin"
    if [[ -v OLALA_XDNA2_EXPERIMENTAL_FLM_EXACT128 ]]; then
        test -r "$bundle/mamba-flm-128.xclbin"
    fi
    export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16="$bundle"
    export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256="$bundle"
    export OLALA_XDNA2_NATIVE_LIBRARY="$experiment/libolala-bf16-hrx-m256.so"
    export OLALA_XDNA2_EXPERIMENTAL_MAMBA_BF16_BOUNDARY=1 OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A_SIMD=1
    if [[ ${SERVER_FLM_SHORT128:-0} == 1 || ${SERVER_FLM_ROW_MAJOR:-0} == 1 ]]; then
        export OLALA_XDNA2_NATIVE_LIBRARY="$experiment/libolala-bf16-hrx-m64.so"
        test -r "$OLALA_XDNA2_NATIVE_LIBRARY"
    fi
    if [[ ${SERVER_FLM_ROW_MAJOR:-0} == 1 ]]; then
        export OLALA_XDNA2_EXPERIMENTAL_MAMBA_ROW_MAJOR=1
    fi
    if [[ ${SERVER_FLM_SHORT128:-0} == 1 ]]; then
        test -v OLALA_XDNA2_EXPERIMENTAL_FLM_EXACT128
        export OLALA_XDNA2_EXPERIMENTAL_FLM_SHORT128=1
        if [[ ${SERVER_FLM_PREFILL64:-0} == 1 ]]; then export OLALA_XDNA2_SERVER_FLM_64=1; fi
    fi
    if [[ -n ${SERVER_FLM_MIXER_BUNDLE:-} ]]; then
        test -v OLALA_XDNA2_EXPERIMENTAL_FLM_EXACT128
        mixer_bundle=$(realpath -- "$SERVER_FLM_MIXER_BUNDLE")
        [[ $mixer_bundle == "$work/results/"* ]]
        cmp -s "$bundle/mamba-flm-128.xclbin" "$mixer_bundle/mamba-flm-out-128.xclbin"
        test -r "$mixer_bundle/mamba-flm-out-128.txn"
        export OLALA_XDNA2_EXPERIMENTAL_FLM_MAMBA_OUT="$mixer_bundle"
        export OLALA_XDNA2_NATIVE_LIBRARY="$experiment/libolala-bf16-hrx-m64.so"
    fi
    if [[ -n ${SERVER_FLM_SHARED_BUNDLE:-} ]]; then
        test -v OLALA_XDNA2_EXPERIMENTAL_FLM_EXACT128
        [[ -z ${SERVER_FLM_MIXER_BUNDLE:-} && ${SERVER_FLM_CPU_CONTROL:-0} == 0 &&
           ${SERVER_FLM_HIGHEST_CONTROL:-0} == 0 ]]
        shared_bundle=$(realpath -- "$SERVER_FLM_SHARED_BUNDLE")
        [[ $shared_bundle == "$work/results/"* ]]
        cmp -s "$shared_bundle/mamba-flm-128.xclbin" "$shared_bundle/shared-up-128.xclbin"
        cmp -s "$shared_bundle/mamba-flm-128.xclbin" "$shared_bundle/shared-down-128.xclbin"
        export OLALA_XDNA2_EXPERIMENTAL_FLM_SHARED_IMAGE="$shared_bundle"
        if [[ ${SERVER_FLM_SHARED_CONTROL:-0} != 1 ]]; then
            export OLALA_XDNA2_EXPERIMENTAL_FLM_SHARED_EXPERT="$shared_bundle"
        fi
        export OLALA_XDNA2_NATIVE_LIBRARY="$experiment/libolala-bf16-hrx-m64.so"
    fi
fi
model="$work/models/Olala-v1.0-mini-7A1B-bf16.gguf"
if [[ "$backend" == flm && -n ${SERVER_FLM_MODEL:-} ]]; then
    model=$(realpath -- "$SERVER_FLM_MODEL")
    [[ $model == "$work/results/"* ]]
    case "${model##*/}" in
        Olala-v1.0-mini-7A1B-bf16-head-q8.gguf|Olala-v1.0-mini-7A1B-bf16-head-q8-experts-q8-up-q6-down.gguf|Olala-v1.0-mini-7A1B-bf16-head-q8-experts-q8-up.gguf|Olala-v1.0-mini-7A1B-bf16-head-q8-mixer-q6.gguf) ;;
        Olala-v1.0-mini-7A1B-bf16-mamba-static-q8.gguf|Olala-v1.0-mini-7A1B-bf16-head-mamba-static-q8.gguf)
            export OLALA_XDNA2_EXPERIMENTAL_FLM_STATIC_Q8=1 ;;
        *) printf 'Expected a validated Olala mixed model\n' >&2; exit 2 ;;
    esac
    read -r expected recorded < "${model%/*}/mixed.sha256"
    [[ $recorded == "$model" ]]
    printf '%s  %s\n' "$expected" "$model" | sha256sum --status -c -
fi
if [[ -n ${SERVER_FLM_NATIVE_MANIFEST:-} ]]; then
    [[ "$backend" == flm && ${SERVER_FLM_CPU_CONTROL:-0} == 0 && ${SERVER_FLM_HIGHEST_CONTROL:-0} == 0 ]]
    native_shapes=(256 512)
    if [[ -v OLALA_XDNA2_EXPERIMENTAL_FLM_EXACT128 ]]; then native_shapes+=(128); fi
    PYTHONPATH="$work/bf16-boundary/llama.cpp/gguf-py" \
        "$work/iron/bin/python" -B scripts/olala-native-bundle.py verify "$bundle" "$model" \
        --manifest "$SERVER_FLM_NATIVE_MANIFEST" --tokens "${native_shapes[@]}"
fi
if [[ -n ${SERVER_FLM_WEIGHT_ARENA:-} ]]; then
    [[ "$backend" == flm && -n ${SERVER_FLM_NATIVE_MANIFEST:-} && -r ${SERVER_FLM_NATIVE_LIBRARY:-} ]]
    [[ -z ${SERVER_FLM_SHARED_BUNDLE:-} && -z ${SERVER_FLM_MIXER_BUNDLE:-} ]]
    arena=$(realpath -- "$SERVER_FLM_WEIGHT_ARENA")
    [[ "$arena" == "$work/"* ]]
    test -r "$arena/weights.idx"
    python3 -B scripts/olala-weight-arena.py verify "$arena" \
        --reference "$SERVER_FLM_NATIVE_MANIFEST" --index "$arena/weights.idx" >&2
    export OLALA_XDNA2_NATIVE_WEIGHT_ARENA="$arena/weights.bin"
    export OLALA_XDNA2_NATIVE_WEIGHT_INDEX="$arena/weights.idx"
fi
if [[ -n ${SERVER_FLM_NATIVE_LIBRARY:-} ]]; then
    [[ "$backend" == flm ]]
    plugin=$(realpath -- "$SERVER_FLM_NATIVE_LIBRARY")
    [[ "$plugin" == "$work/"* && -r "$plugin" ]]
    export OLALA_XDNA2_NATIVE_LIBRARY="$plugin"
fi
if [[ ${SERVER_FLM_WEIGHT_PROFILE:-0} == 1 ]]; then
    [[ "$backend" == flm ]]
    export OLALA_XDNA2_WEIGHT_PROFILE=1
fi
if [[ -n ${SERVER_FLM_LAYER_LIMIT:-} ]]; then
    [[ "$backend" == flm && ${SERVER_FLM_LAYER_LIMIT} =~ ^(12|24|36)$ ]]
    export OLALA_XDNA2_NATIVE_LAYERS="$SERVER_FLM_LAYER_LIMIT"
fi
unset OLALA_MOE_SPARSE_DIR OLALA_MOE_SPARSE_REPLACE_MODEL
[[ ${SERVER_MOE_SPARSE_REPLACE:-0} != 1 || -n ${SERVER_MOE_SPARSE_DIR:-} ]]
if [[ -n ${SERVER_MOE_SPARSE_DIR:-} ]]; then
    [[ "$backend" == flm && -n ${SERVER_FLM_MODEL:-} ]]
    [[ ${SERVER_FLM_CPU_CONTROL:-0} != 1 && ${SERVER_FLM_HIGHEST_CONTROL:-0} != 1 ]]
    sparse_dir=$(realpath -- "$SERVER_MOE_SPARSE_DIR")
    [[ $(< "$sparse_dir/model.sha256") == "$expected" ]]
    (cd "$sparse_dir" && sha256sum --status -c sidecars.sha256)
    export OLALA_MOE_SPARSE_DIR="$sparse_dir"
    if [[ ${SERVER_MOE_SPARSE_REPLACE:-0} == 1 ]]; then
        export OLALA_MOE_SPARSE_REPLACE_MODEL="$model"
    fi
fi
if [[ ${SERVER_MOE_PAIRED_DOT:-0} == 1 ]]; then
    if [[ "$backend" != flm ]]; then
        printf 'SERVER_MOE_PAIRED_DOT requires the experimental Flm server\n' >&2
        exit 2
    fi
    overlay="$experiment/moe-locality-pair/libggml-cpu.so.0"
    if [[ ! -r "$overlay" ]]; then
        printf 'Build the MoE overlay with python3 -B scripts/build-moe-locality.py --paired-dot\n' >&2
        exit 2
    fi
    export LD_PRELOAD="$overlay${LD_PRELOAD:+:$LD_PRELOAD}"
    export OLALA_MOE_REUSE_ROWS=1
fi
if [[ ${SERVER_FLM_HIGHEST_CONTROL:-0} == 1 ]]; then
    [[ "$backend" == flm && ${SERVER_FLM_CPU_CONTROL:-0} != 1 ]]
    unset OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16 OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256
    unset OLALA_XDNA2_EXPERIMENTAL_MAMBA_BF16_BOUNDARY OLALA_XDNA2_EXPERIMENTAL_FLM_STATIC_Q8
fi
if [[ ${SERVER_FLM_CPU_CONTROL:-0} == 1 ]]; then
    [[ "$backend" == flm ]]
    unset OLALA_XDNA2_NATIVE_BF16 OLALA_XDNA2_NATIVE_MAMBA_FUSED
    unset OLALA_XDNA2_NATIVE_LIBRARY OLALA_XDNA2_NATIVE_PROGRAMS
    unset OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16 OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256
fi
poll_options=()
if [[ -n ${SERVER_POLL:-} ]]; then
    [[ "$SERVER_POLL" =~ ^([0-9]|[1-9][0-9]|100)$ ]] || exit 2
    poll_options=(--poll "$SERVER_POLL" --poll-batch "$SERVER_POLL")
fi
exec "$build/bin/llama-server" --host 127.0.0.1 --port "${SERVER_PORT:-8080}" \
    -m "$model" --device none -ngl 0 -fa on --no-repack \
    -t "${SERVER_THREADS:-6}" -tb "${SERVER_THREADS:-6}" -c "${SERVER_CONTEXT:-4096}" -np "$slots" \
    -b 512 -ub 512 --cont-batching --no-context-shift --cache-ram 0 --ctx-checkpoints 0 --no-warmup "${poll_options[@]}"
