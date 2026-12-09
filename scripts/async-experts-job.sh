#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state" NPU_CACHE_HOME="$work/cache/npu"
export PYTHONPATH="$work/llama.cpp/gguf-py" OPENBLAS_NUM_THREADS=1
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
python3 -B scripts/check-accelerators.py npu
exec 9>"$work/results/decode-state.lock"
flock -w 600 9

run=$(mktemp -d "$work/results/async-experts.XXXXXXXX")
printf '%s\n' "$run"
lscpu -e=CPU,CORE,MAXMHZ,ONLINE > "$run/topology.log"
python="$work/iron/bin/python"
model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
if [[ ${1:-} == --grouped ]]; then
    test "$#" -eq 2
    timeout 180 taskset -c "${FAST_CPU:-0}" "$python" -B scripts/grouped-moe-bench.py "$model" "$2" \
        > "$run/grouped.jsonl" 2> "$run/grouped.log"
    cat "$run/grouped.jsonl"
    exit
fi
fast_cpu=${FAST_CPU:-0}
compact_cpu=${COMPACT_CPU:-1}
cpu=()
if [[ ${GGML_CPU:-0} == 1 ]]; then
    bin="$work/build-hybrid/bin"
    g++ -std=c++17 -Wall -Wextra -Werror -O3 -fPIC -shared src/cpu_expert_reference.cpp \
        -I"$work/llama.cpp/ggml/include" -L"$bin" -Wl,-rpath,"$bin" \
        -lggml-base -lggml-cpu -o "$run/cpu-expert.so"
    cpu=(--cpu-library "$run/cpu-expert.so")
fi
if [[ -n ${MEMORY_MIB:-} ]]; then
    timeout 180 "$python" -B scripts/async-experts-bench.py "$model" --pilot-cpu "$compact_cpu" \
        --worker-cpu "$fast_cpu" --memory-mib "$MEMORY_MIB" "$@" \
        > "$run/memory.json" 2> "$run/memory.log"
    exit
fi
timeout 180 "$python" -B scripts/async-experts-bench.py "$model" --pilot-cpu "$fast_cpu" "${cpu[@]}" "$@" \
    > "$run/inline-zen5.json" 2> "$run/inline-zen5.log"
timeout 180 "$python" -B scripts/async-experts-bench.py "$model" --pilot-cpu "$compact_cpu" --worker-cpu "$fast_cpu" "${cpu[@]}" "$@" \
    > "$run/split-pilot.json" 2> "$run/split-pilot.log"
