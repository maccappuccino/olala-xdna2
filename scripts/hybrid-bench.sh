#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work="$root/.work"
run="$work/results/hybrid"
model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
bin="$work/build-hybrid/bin"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state" NPU_CACHE_HOME="$work/cache/npu"
export PYTHONPATH="$work/llama.cpp/gguf-py" OPENBLAS_NUM_THREADS=1
unset OLALA_XDNA2_PROJECTION_V2_FD
mkdir -p "$run" "$HOME" "$TMPDIR" "$NPU_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME"

python="$work/iron/bin/python"
if [[ "${1:-}" == prefill ]]; then
    run="$work/results/hybrid-prefill"
    mkdir -p "$run"
    bench=(-t 6 -fa on --repack 0 -b 512 -ub 512 -p 128,512 -n 0 -r 5 -o json)
    OLALA_NO_FUSED_MOE=1 "$bin/llama-bench" -m "$model" -ngl 0 "${bench[@]}" \
        > "$run/cpu.json" 2> "$run/cpu.log"
    "$python" -B "$root/scripts/hybrid.py" --prefill-only "$bin/llama-bench" "$model" "${bench[@]}" \
        > "$run/npu.json" 2> "$run/npu.log"
    exit
fi
projection_options=()
if [[ -n "${NPU_COLUMNS:-}" ]]; then
    projection_options=(--columns "$NPU_COLUMNS")
fi
if [[ "${NPU_PERSISTENT_HRX:-0}" == 1 ]]; then
    projection_options+=(--persistent-hrx)
    run="$work/results/hybrid-persistent"
    mkdir -p "$run"
fi
bench=(-t 6 -fa on --repack 0 -p 128 -n 64 -r 3 -o json)
OLALA_NO_FUSED_MOE=1 "$bin/llama-bench" -m "$model" -ngl 0 "${bench[@]}" \
    > "$run/cpu.json" 2> "$run/cpu.log"
"$python" -B "$root/scripts/hybrid.py" "${projection_options[@]}" "$bin/llama-bench" "$model" "${bench[@]}" \
    > "$run/npu.json" 2> "$run/npu.log"

chat=(-t 6 -fa on -nr -c 4096 --reasoning-effort disabled --temp 0 --seed 42 -n 64 -st)
for lang in fr en; do
    case "$lang" in
        fr) prompt='Quelle est la capitale de la France ? Réponds uniquement par le nom de la ville.' ;;
        en) prompt='Sort the following numbers in ascending order: 12, 3, 7. Respond only with the three numbers separated by commas.' ;;
    esac
    OLALA_NO_FUSED_MOE=1 "$bin/llama-cli" -m "$model" -ngl 0 "${chat[@]}" -p "$prompt" \
        > "$run/cpu-quality-$lang.log" 2>&1
    "$python" -B "$root/scripts/hybrid.py" "${projection_options[@]}" "$bin/llama-cli" "$model" "${chat[@]}" -p "$prompt" \
        > "$run/npu-quality-$lang.log" 2>&1
done
