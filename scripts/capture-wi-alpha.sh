#!/usr/bin/env bash
# Recreate the local historical Wi A/B inputs from their provided upstream assets.
set -euo pipefail
ulimit -c 0
if [[ $# != 5 ]]; then
    printf '%s\n' "Usage: $0 SDK_PYTHON LLAMA_PERPLEXITY GGUF WIKITEXT_RAW GGUF_PY_DIR" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
sdk=$(realpath -s -- "$1")
perplexity=$(realpath -- "$2")
model=$(realpath -- "$3")
corpus=$(realpath -- "$4")
gguf_py=$(realpath -- "$5")
cd "$root"
work="$root/.work"
export TMPDIR="$work/tmp" NPU_CACHE_HOME="$work/npu-cache"
export XDG_CACHE_HOME="$work/cache" XDG_CONFIG_HOME="$work/config"
export XDG_DATA_HOME="$work/data" XDG_STATE_HOME="$work/state"
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$gguf_py${PYTHONPATH:+:$PYTHONPATH}"
export OLALA_DUMP_DIR="$work/results/flm-shared-expert/routes-m512"
mkdir -p "$TMPDIR" "$NPU_CACHE_HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$OLALA_DUMP_DIR"
printf '%s  %s\n' b266da8e292fb502b161ef0af413242f40c3d5736ebbcb5153fbf9c16bef5747 "$model" \
                   173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08 "$corpus" | sha256sum --strict -c -
if [[ -e "$OLALA_DUMP_DIR/m_00_00_in.bin" || -e "$work/native-int8-layer0" ]]; then
    printf '%s\n' 'Reuse the verified A/B inputs, or run this command in a fresh checkout.' >&2
    exit 1
fi
exec 9>"${OLALA_BENCH_LOCK:-$work/results/decode-state.lock}"
flock -w 120 9
timeout -k 5 90 taskset -c 0-5 "$perplexity" -m "$model" -dev none -ngl 0 -f "$corpus" \
    -c 512 -b 512 -ub 512 -np 1 --chunks 1 -t 6 > "$work/results/alpha-fixtures.log" 2>&1
flock -u 9
unset OLALA_DUMP_DIR
"$sdk" -B scripts/export-native-mamba-int8.py "$model" "$work/native-int8-layer0"
printf '%s  %s\n' b234b2353d084f03b2adb672150f589b685be282ae6b058038833e9d868fb55a \
    "$work/results/flm-shared-expert/routes-m512/m_00_00_in.bin" \
    ae075bf55b4c3f96c652e38eb6d396e418817b424c597c508098b6a83084e265 "$work/native-int8-layer0/weights.bin" \
    | sha256sum --strict -c -
