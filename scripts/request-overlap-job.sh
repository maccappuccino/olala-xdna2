#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data" XDG_STATE_HOME="$work/state"
export OPENBLAS_NUM_THREADS=1
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
python3 -B scripts/check-accelerators.py npu
exec 9>"$work/results/decode-state.lock"
flock -w 600 9

run=$(mktemp -d "$work/results/request-overlap.XXXXXXXX")
printf '%s\n' "$run"
experiment="$work/bf16-xdna"
library="$experiment/libolala-bf16-hrx.so"
options=()
if [[ -n ${OVERLAP_FLM_BUNDLE:-} ]]; then
    experiment="$work/bf16-boundary"
    library="$experiment/libolala-bf16-hrx-m256.so"
    options+=(--flm-bundle "$OVERLAP_FLM_BUNDLE")
fi
bin="$experiment/build/bin"
g++ -std=c++20 -Wall -Wextra -Werror -O3 -pthread src/request_overlap_bench.cpp \
    -I"$experiment/llama.cpp/include" -I"$experiment/llama.cpp/ggml/include" \
    -L"$bin" -Wl,-rpath,"$bin" -lllama -o "$run/request-overlap"
lscpu -e=CPU,CORE,MAXMHZ,ONLINE > "$run/topology.log"
if [[ ${OVERLAP_MOE_PAIRED_DOT:-0} == 1 ]]; then
    test -n "${OVERLAP_FLM_BUNDLE:-}"
    overlay="$experiment/moe-locality-pair/libggml-cpu.so.0"
    test -r "$overlay"
    export LD_PRELOAD="$overlay${LD_PRELOAD:+:$LD_PRELOAD}"
    export OLALA_MOE_REUSE_ROWS=1
fi
model="$work/models/Olala-v1.0-mini-7A1B-bf16.gguf"
if [[ -n ${OVERLAP_MODEL:-} ]]; then
    model=$(realpath -- "$OVERLAP_MODEL")
    [[ $model == "$work/results/"*/*.gguf ]]
    read -r expected recorded < "${model%/*}/mixed.sha256"
    [[ $recorded == "$model" ]]
    printf '%s  %s\n' "$expected" "$model" | sha256sum --status -c -
fi
"$work/iron/bin/python" -B scripts/request-overlap.py "$run" "$run/request-overlap" \
    "$model" "$library" \
    "$work/native-programs-v2" "${options[@]}" "$@"
