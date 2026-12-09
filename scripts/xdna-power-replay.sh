#!/usr/bin/env bash
# Replay the existing Krackan workloads under the operator-selected power modes.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state" NPU_CACHE_HOME="$work/cache/npu"
export PYTHONPATH="$work/llama.cpp/gguf-py" OPENBLAS_NUM_THREADS=1
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
exec 9>"$work/results/decode-state.lock"
flock -w 600 9

flm=${FLM_REFERENCE:?Set FLM_REFERENCE to the original experiment directory}
moe=${MOE_REFERENCE:?Set MOE_REFERENCE to the original experiment directory}
[[ "$flm" == "$work/results/"* && "$moe" == "$work/results/"* ]]
run=$(mktemp -d "$work/results/xdna-replay.XXXXXXXX")
printf '%s\n' "$run"
device=/dev/accel/accel0
cc -std=c17 -O2 -Wall -Wextra -Werror -I/usr/include/drm src/xdna_read_info.c -o "$run/xdna-read-info"

check_modes() {
    local ubuntu
    ubuntu=$(powerprofilesctl get)
    printf '%s\n' "$ubuntu" > "$run/$1.ubuntu"
    "$run/xdna-read-info" "$device" > "$run/$1.xdna"
    [[ "$ubuntu" == "${EXPECT_UBUNTU:-performance}" ]]
    python3 -B - "$run/$1.xdna" "${EXPECT_NPU_MODE:-3}" <<'PY'
import json
import sys
with open(sys.argv[1]) as log:
    sample = json.loads(list(log)[-1])
if sample["mode_errno"] or sample["mode"] != int(sys.argv[2]):
    raise SystemExit(f"unexpected NPU state: {sample}")
PY
}

for var in "${!OLALA_XDNA2_@}"; do unset "$var"; done
unset OLALA_PORTABLE OLALA_NO_FUSED_MOE OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY
export BENCH_CPU_CLOCKS=0,1,2,3,4,5
hybrid="$work/build-hybrid/bin/llama-bench"
bf16="$work/bf16-xdna/build/bin/llama-bench"
bf16_lib="$work/bf16-xdna/libolala-bf16-hrx.so"
safe_lib="$work/libolala-native-mamba.so"
decode_lib="$work/libolala-decode-host-gates-32.so"
safe_model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
bf16_model="$work/models/Olala-v1.0-mini-7A1B-bf16.gguf"
highest="$work/native-programs-v2"
medium="$work/native-programs-medium"
decode_program="$work/decode-state-host-gates-32"

check_modes before
sha256sum "$hybrid" "$bf16" "$bf16_lib" "$safe_lib" "$decode_lib" "$moe/cpu-expert.so" \
    "$flm/libolala-flm.so" "$flm"/packed/* "$highest"/mamba-fused-512.* \
    "$medium"/mamba-fused-512.* "$decode_program"/*.{txn,xclbin} \
    "$safe_model" "$bf16_model" > "$run/inputs.sha256"
"$run/xdna-read-info" "$device" 10000 > "$run/telemetry.xdna" &
sampler=$!
micro_sampler=
stop_samplers() {
    kill "$sampler" ${micro_sampler:+"$micro_sampler"} 2>/dev/null || true
    wait "$sampler" ${micro_sampler:+"$micro_sampler"} 2>/dev/null || true
}
trap stop_samplers EXIT

safe_flags=(-m "$safe_model" -t 6 -fa on --repack 0 -b 1024 -ub 512 -ngl 0 -r 3 -o json)
for profile in safe2-cpu safe2-npu; do
    unset OLALA_XDNA2_NATIVE_LAYERS OLALA_XDNA2_NATIVE_MAMBA_FUSED
    export OLALA_XDNA2_NATIVE_LIBRARY="$safe_lib" OLALA_XDNA2_NATIVE_PROGRAMS="$highest"
    if [[ "$profile" == safe2-npu ]]; then
        export OLALA_XDNA2_NATIVE_LAYERS=36 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1
    fi
    "$hybrid" "${safe_flags[@]}" -p 512 -n 32 -pg 512,32 > "$run/$profile.json" 2> "$run/$profile.log"
    python3 -B scripts/bench-soc.py "$run/energy-$profile" "$hybrid" "${safe_flags[@]}" -p 0 -n 0 -pg 512,32
    if [[ "$profile" == safe2-npu ]]; then
        grep -q '29 resident layers, dispatches.*512: 232' "$run/$profile.log"
    fi
    check_modes "$profile"
    printf '%s complete\n' "$profile"
done

bf16_flags=(-m "$bf16_model" --device none -ngl 0 -t 6 -fa on --repack 0 -b 1024 -ub 512 -r 3 -o json)
for profile in bf16-cpu highest-a medium-a flm-a flm-b medium-b highest-b; do
    unset OLALA_XDNA2_NATIVE_LAYERS OLALA_XDNA2_NATIVE_MAMBA_FUSED OLALA_XDNA2_NATIVE_BF16 OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16
    export OLALA_XDNA2_NATIVE_LIBRARY="$bf16_lib" OLALA_XDNA2_NATIVE_PROGRAMS="$highest"
    name=mamba-fused
    case "$profile" in
        medium-*) export OLALA_XDNA2_NATIVE_PROGRAMS="$medium" ;;
        flm-*) export OLALA_XDNA2_NATIVE_LIBRARY="$flm/libolala-flm.so"
               export OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16="$flm/packed"
               name=mamba-flm ;;
    esac
    if [[ "$profile" != bf16-cpu ]]; then
        export OLALA_XDNA2_NATIVE_LAYERS=36 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_XDNA2_NATIVE_BF16=1
    fi
    taskset -c 0-5 "$bf16" "${bf16_flags[@]}" -p 512 -n 0 > "$run/$profile.json" 2> "$run/$profile.log"
    python3 -B scripts/bench-soc.py "$run/energy-$profile" taskset -c 0-5 "$bf16" "${bf16_flags[@]}" -p 0 -n 0 -pg 512,32
    if [[ "$profile" != bf16-cpu ]]; then
        grep -q "$name: 29 resident layers, dispatches.*512: 116" "$run/$profile.log"
        grep -q "$name: 29 resident layers, dispatches.*512: 116" "$run/energy-$profile.log"
    fi
    check_modes "$profile"
    printf '%s complete\n' "$profile"
done

unset OLALA_XDNA2_NATIVE_LAYERS OLALA_XDNA2_NATIVE_MAMBA_FUSED OLALA_XDNA2_NATIVE_BF16
export OLALA_XDNA2_NATIVE_LIBRARY="$decode_lib" OLALA_XDNA2_DECODE_PROGRAMS="$decode_program"
decode_flags=(-m "$safe_model" -ngl 0 -t 6 -fa on --repack 0 -p 0 -n 12 -r 3 -o json)
for profile in decode-cpu decode-mirrored decode-persistent; do
    unset OLALA_XDNA2_DECODE_LAYERS OLALA_XDNA2_KEEP_DECODE_STATE
    export OLALA_XDNA2_DECODE_PROFILE=1
    if [[ "$profile" != decode-cpu ]]; then export OLALA_XDNA2_DECODE_LAYERS=36; fi
    if [[ "$profile" == decode-persistent ]]; then export OLALA_XDNA2_KEEP_DECODE_STATE=1; fi
    python3 -B scripts/bench-soc.py "$run/$profile" "$hybrid" "${decode_flags[@]}"
    if [[ "$profile" != decode-cpu ]]; then grep -q '29 resident layers\|whole-layer steps' "$run/$profile.log"; fi
    check_modes "$profile"
    printf '%s complete\n' "$profile"
done

python="$work/iron/bin/python"
python3 -B scripts/bench-soc.py --sample-seconds 720 "$run/micro-soc" &
micro_sampler=$!
timeout 180 "$python" -B scripts/xdna-hardware-bench.py > "$run/kernels.jsonl" 2> "$run/kernels.log"
check_modes kernels
printf 'kernels complete\n'
timeout 150 "$python" -B scripts/projection.py "$safe_model" --columns 8 --persistent-hrx \
    > "$run/gemv.json" 2> "$run/gemv.log"
check_modes gemv
printf 'gemv complete\n'
timeout 180 "$python" -B scripts/async-experts-bench.py "$safe_model" --pilot-cpu 0 \
    --cpu-library "$moe/cpu-expert.so" --fused-ffn > "$run/moe-inline.json" 2> "$run/moe-inline.log"
timeout 180 "$python" -B scripts/async-experts-bench.py "$safe_model" --pilot-cpu 1 --worker-cpu 0 \
    --cpu-library "$moe/cpu-expert.so" --fused-ffn > "$run/moe-split.json" 2> "$run/moe-split.log"
check_modes after
stop_samplers
trap - EXIT
sha256sum -c "$run/inputs.sha256" > "$run/inputs.check"
printf 'moe complete\n'
