#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data" XDG_STATE_HOME="$work/state"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
exec 9>"$work/results/decode-state.lock"
flock -w 600 9

run=$(mktemp -d "$work/results/cpu-runtime.XXXXXXXX")
printf '%s\n' "$run"
for variable in "${!OLALA_XDNA2_@}"; do unset "$variable"; done
unset OLALA_PORTABLE OLALA_NO_FUSED_MOE OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY
bin="$work/build-hybrid/bin"
model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
c++ -O2 -Wall -Wextra -Werror -fPIC -shared -I"$work/llama.cpp/ggml/include" \
    src/cpu_dot_trace.cpp -ldl -o "$run/trace.so"
cc -O3 -march=znver5 -ffast-math -fopenmp -Wall -Wextra -Werror src/cpu_memory_read.c -o "$run/read"
for dot in q8_0_q8_0 q6_K_q8_K bf16 f32; do
    objdump -d -Mintel --disassemble="ggml_vec_dot_$dot" "$bin/libggml-cpu.so" > "$run/$dot.asm"
done
taskset -c 0-5 env LD_PRELOAD="$run/trace.so" "$bin/llama-bench" -m "$model" --device none \
    -ngl 0 -t 6 -fa on --repack 0 -p 0 -n 8 -r 1 -o json > "$run/trace.json" 2> "$run/trace.log"
grep -E '^olala-cpu-(dot|op):' "$run/trace.log"
lscpu -e=CPU,CORE,MAXMHZ,ONLINE > "$run/topology.log"
for placement in zen5:0,2,4:3 zen5c:1,3,5:3 physical:0-5:6 all-smt:0-11:12; do
    IFS=: read -r label cpus threads <<< "$placement"
    taskset -c "$cpus" env OMP_NUM_THREADS="$threads" OMP_PROC_BIND=true OMP_PLACES=threads \
        "$run/read" > "$run/$label.gbps"
done
python3 -B - "$run" <<'PY'
from pathlib import Path
from statistics import median
import sys

for report in sorted(Path(sys.argv[1]).glob("*.gbps")):
    print(f"{report.stem}: {median(map(float, report.read_text().split())):.2f} GB/s")
PY
