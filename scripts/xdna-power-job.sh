#!/usr/bin/env bash
set -euo pipefail

if [[ ( ${1:-} != --apply-temporary-profiles && ${1:-} != --measure-current ) || $# -gt 2 ||
    ( -n ${2:-} && ( $1 == --measure-current || ( $2 != --npu-only && $2 != --ubuntu-only ) ) ) ]]; then
    printf 'Usage: %s --measure-current | --apply-temporary-profiles [--ubuntu-only|--npu-only]\n' "$0" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
export XDG_STATE_HOME="$work/state"
export BENCH_CPU_CLOCKS=0,1,2,3,4,5
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
exec 9>"$work/results/decode-state.lock"
flock -w 600 9

run=$(mktemp -d "$work/results/xdna-power.XXXXXXXX")
printf '%s\n' "$run"
device=/dev/accel/accel0
shopt -s nullglob
devices=(/dev/accel/accel[0-9]*)
if ((${#devices[@]} != 1)) || [[ "${devices[0]}" != "$device" ]]; then
    printf 'Expected the single configured accelerator %s.\n' "$device" >&2
    exit 1
fi
ff="$work/fastflow/fastflow-sdk-linux-x86_64/bin/fastflow"
cc -std=c17 -O2 -Wall -Wextra -Werror -I/usr/include/drm src/xdna_read_info.c -o "$run/xdna-read-info"

mode_number() {
    "$run/xdna-read-info" "$device" | python3 -B -c '
import json, sys
data = [json.loads(line) for line in sys.stdin][-1]
if data["mode_errno"]:
    raise SystemExit(f"NPU mode query failed: errno {data['\''mode_errno'\'']}")
print(data["mode"])
'
}

original_cpu=$(powerprofilesctl get)
original_npu_number=$(mode_number)
npu_modes=(default powersaver balanced performance turbo)
original_npu=${npu_modes[original_npu_number]:?Unknown initial NPU mode}
printf 'Ubuntu=%s\nNPU=%s\n' "$original_cpu" "$original_npu" | tee "$run/original.log"
uname -sr > "$run/kernel.log"
powerprofilesctl version > "$run/powerprofiles-version.log"
"$ff" version --json > "$run/fastflow-version.json"
cpu_touched=0
npu_touched=0
sampler=
incomplete=0

stop_sampler() {
    if [[ -n "$sampler" ]]; then
        kill "$sampler" 2>/dev/null || true
        wait "$sampler" 2>/dev/null || true
        sampler=
    fi
}

restore() {
    local status=$?
    trap - EXIT INT TERM
    set +e
    stop_sampler
    local cpu_status=0 npu_status=0
    if ((npu_touched)) && [[ "$(mode_number)" != "$original_npu_number" ]]; then
        "$ff" powermode "$original_npu" >> "$run/restore.log" 2>&1
        npu_status=$?
    fi
    if ((cpu_touched)) && [[ "$(powerprofilesctl get)" != "$original_cpu" ]]; then
        powerprofilesctl set "$original_cpu" >> "$run/restore.log" 2>&1
        cpu_status=$?
    fi
    local final_cpu final_npu
    final_cpu=$(powerprofilesctl get)
    final_npu=$(mode_number)
    printf 'Restored Ubuntu=%s NPU=%s (%s)\n' "$final_cpu" \
        "${npu_modes[final_npu]:-unknown}" "$final_npu" | tee -a "$run/restore.log"
    if ((cpu_status || npu_status)) || [[ "$final_cpu" != "$original_cpu" || "$final_npu" != "$original_npu_number" ]]; then
        printf 'Automatic restoration was not verified. See %s/restore.log\n' "$run" >&2
        exit 1
    fi
    exit "$status"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for variable in "${!OLALA_XDNA2_@}"; do unset "$variable"; done
unset OLALA_PORTABLE OLALA_NO_FUSED_MOE OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY
experiment="$work/bf16-xdna"
bench="$experiment/build/bin/llama-bench"
library="$experiment/libolala-bf16-hrx.so"
model="$work/models/Olala-v1.0-mini-7A1B-bf16.gguf"
programs="$work/native-programs-v2"
repeats=${REPEATS:-3}
sha256sum "$bench" "$library" "$programs/mamba-fused-512."{txn,xclbin} > "$run/frozen-binaries.sha256"
stat --printf='%s %n\n' "$model" > "$run/model.log"
flags=(-m "$model" --device none -ngl 0 -t 6 -fa on --repack 0 -b 1024 -ub 512
       -p 0 -n 0 -pg 512,32 -r "$repeats" -o json)

measure() {
    local name=$1 backend=$2 current_cpu current_npu
    current_cpu=$(powerprofilesctl get)
    current_npu=$(mode_number)
    printf 'Ubuntu=%s\nNPU=%s\n' "$current_cpu" "${npu_modes[current_npu]}" > "$run/$name.mode"
    for property in /sys/devices/system/cpu/cpufreq/policy*/energy_performance_preference; do
        printf '%s %s\n' "$property" "$(cat "$property")"
    done >> "$run/$name.mode"
    unset OLALA_XDNA2_NATIVE_LAYERS OLALA_XDNA2_NATIVE_MAMBA_FUSED OLALA_XDNA2_NATIVE_BF16
    if [[ "$backend" == npu ]]; then
        export OLALA_XDNA2_NATIVE_LIBRARY="$library" OLALA_XDNA2_NATIVE_PROGRAMS="$programs"
        export OLALA_XDNA2_NATIVE_BF16=1 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_XDNA2_NATIVE_LAYERS=36
        "$run/xdna-read-info" "$device" 1000 > "$run/$name.npu.jsonl" &
        sampler=$!
    fi
    python3 -B scripts/bench-soc.py "$run/$name" taskset -c "$BENCH_CPU_CLOCKS" "$bench" "${flags[@]}"
    stop_sampler
    if [[ "$backend" == npu ]]; then
        grep -F "29 resident layers, dispatches {1: 0, 128: 0, 256: 0, 512: $((29 * (repeats + 1)))}" \
            "$run/$name.log" > /dev/null
    fi
    if [[ "$(powerprofilesctl get)" != "$current_cpu" || "$(mode_number)" != "$current_npu" ]]; then
        printf 'Energy profile changed during %s\n' "$name" >&2
        exit 1
    fi
    printf '%s complete\n' "$name"
}

if [[ $1 == --measure-current ]]; then
    measure current-cpu cpu
    measure current-npu npu
    sha256sum -c "$run/frozen-binaries.sha256" > "$run/frozen-binaries.check.log"
    exit
fi

for label in balanced-a power-saver performance balanced-b; do
    if [[ ${2:-} == --npu-only ]]; then break; fi
    profile=$label
    if [[ "$label" == balanced-* ]]; then profile=balanced; fi
    if [[ "$(powerprofilesctl get)" != "$profile" ]]; then
        cpu_touched=1
        if ! powerprofilesctl set "$profile" > "$run/ubuntu-$label.set.log" 2>&1; then
            printf 'Ubuntu profile %s unavailable. See %s/ubuntu-%s.set.log\n' "$profile" "$run" "$label" >&2
            incomplete=1
            continue
        fi
        sleep 2
    fi
    [[ "$(powerprofilesctl get)" == "$profile" && "$(mode_number)" == "$original_npu_number" ]]
    measure "ubuntu-$label-cpu" cpu
    measure "ubuntu-$label-npu" npu
done

if [[ ${2:-} == --ubuntu-only ]]; then
    sha256sum -c "$run/frozen-binaries.sha256" > "$run/frozen-binaries.check.log"
    exit "$incomplete"
fi
if [[ "$(powerprofilesctl get)" != balanced ]]; then
    printf 'Ubuntu must be Balanced for the NPU comparison.\n' >&2
    exit 1
fi
measure npu-baseline-before npu
for target in 1 2 3 4; do
    mode=${npu_modes[target]}
    npu_touched=1
    if ! "$ff" powermode "$mode" > "$run/npu-$mode.set.log" 2>&1; then
        printf 'NPU mode %s unavailable. See %s/npu-%s.set.log\n' "$mode" "$run" "$mode" >&2
        incomplete=1
        continue
    fi
    sleep 2
    [[ "$(mode_number)" == "$target" && "$(powerprofilesctl get)" == balanced ]]
    measure "npu-$mode" npu
done
if [[ "$(mode_number)" != "$original_npu_number" ]]; then
    "$ff" powermode "$original_npu" > "$run/npu-baseline-after.set.log" 2>&1
    [[ "$(mode_number)" == "$original_npu_number" ]]
    measure npu-baseline-after npu
fi
sha256sum -c "$run/frozen-binaries.sha256" > "$run/frozen-binaries.check.log"
exit "$incomplete"
