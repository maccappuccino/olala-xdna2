#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data" XDG_STATE_HOME="$work/state"
export PATH="$work/tools/usr/bin:$PATH"
export LD_LIBRARY_PATH="$work/tools/usr/lib/x86_64-linux-gnu"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
exec 9>"$work/results/decode-state.lock"
flock -w 600 9

run=$(mktemp -d "$work/results/cpu-isa.XXXXXXXX")
printf '%s\n' "$run"
bench="$work/build-hybrid/bin/llama-bench"
model="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
common=(-m "$model" --device none -ngl 0 -fa on --repack 0 -b 1024 -ub 512 -r "${REPEATS:-3}" -o json)
for variable in "${!OLALA_XDNA2_@}"; do unset "$variable"; done
unset OLALA_PORTABLE OLALA_NO_FUSED_MOE OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY

cpu_set=${CPU_PHYSICAL_SET:-0-5}
for variant in avx2 avx512-no-vnni znver5; do
    isa="-march=znver5"
    case "$variant" in
        avx2) isa+=" -mno-avx512f -mno-avxvnni" ;;
        avx512-no-vnni) isa+=" -mno-avx512vnni -mno-avxvnni" ;;
    esac
    build="$work/cpu-isa/$variant"
    cmake -S "$work/llama.cpp" -B "$build" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS="$isa" -DCMAKE_CXX_FLAGS="$isa" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF -DGGML_OPENMP=ON -DGGML_LLAMAFILE=ON \
        -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF > "$run/$variant-build.log" 2>&1
    cmake --build "$build" -j "${BUILD_JOBS:-8}" --target ggml-cpu >> "$run/$variant-build.log" 2>&1
done

for variant in native-before avx2 avx512-no-vnni znver5 native-after; do
    library="$work/cpu-isa/$variant/bin/libggml-cpu.so.0"
    if [[ "$variant" == native-* ]]; then library="$work/build-hybrid/bin/libggml-cpu.so.0"; fi
    test -r "$library"
    LD_PRELOAD="$library" LD_TRACE_LOADED_OBJECTS=1 "$bench" > "$run/$variant-libs.log"
    grep -F "$library" "$run/$variant-libs.log" > /dev/null
    taskset -c "$cpu_set" env LD_PRELOAD="$library" "$bench" "${common[@]}" -t 6 -p 512 -n 64 \
        > "$run/$variant.json" 2> "$run/$variant.log"
done

# These are the physical, non-SMT siblings and Linux CPU numbers of the reference host.
for placement in zen5:0,2,4:3 zen5c:1,3,5:3 mixed4:0,1,2,4:4 mixed5:0-4:5 zen5-smt:0,2,4,6,8,10:6 all-smt:0-11:12; do
    IFS=: read -r label cpus threads <<< "$placement"
    taskset -c "$cpus" "$bench" "${common[@]}" -t "$threads" -p 0 -n 64 \
        > "$run/$label.json" 2> "$run/$label.log"
done
