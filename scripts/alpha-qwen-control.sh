#!/usr/bin/env bash
# CPU comparison on the same backend, without modifying either model or Linux.
set -euo pipefail
ulimit -c 0
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" XDG_CONFIG_HOME="$work/config"
export XDG_DATA_HOME="$work/data" XDG_STATE_HOME="$work/state" NPU_CACHE_HOME="$work/cache/npu"
export OPENBLAS_NUM_THREADS=1
benchmark=${1:-"$work/build-cpu/bin/llama-bench"}
qwen=${2:-"$work/release-alpha-qwen/Qwen3-1.7B-Q8_0.gguf"}
olala=${3:-"$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"}
mkdir -p "$TMPDIR" "$work/results" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME"
printf '%s  %s\n' 0bb4560fa6800b41d16a15507ad1843ca17c0849ce0cc989bca337dcf55136d7 "$olala" \
                   061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a "$qwen" | sha256sum --strict -c -
out=$(mktemp -d "$work/results/alpha-qwen.XXXXXXXX")
printf '%s\n' "$out"
sha256sum "$benchmark" > "$out/benchmark.sha256"
exec 9>"$work/results/decode-state.lock"
flock -w 120 9
for label in olala-a qwen-b qwen-c olala-d; do
    model=$olala
    if [[ $label == qwen-* ]]; then model=$qwen; fi
    timeout -k 5 120 taskset -c 0-5 "$benchmark" -m "$model" -dev none -ngl 0 -t 6 \
        --repack 0 -b 512 -ub 512 -p 512 -n 0 -pg 512,32 -r 3 -o json \
        > "$out/$label.json" 2> "$out/$label.log"
done
