#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
release=$1
build=$2
export TMPDIR="$build/tmp"
bin="$build/build/bin"
fork="$build/fork"
cpu=(-march=znver5 -mno-prefetchi -mshstk -fcf-protection=full "-ffile-prefix-map=$root=olala-xdna2")
common=(-O3 -fPIC -shared "${cpu[@]}" "-I$fork/ggml/include" "-L$bin" '-Wl,-rpath,$ORIGIN' -Wl,-z,defs)

c++ -std=c++20 "${common[@]}" "$root/src/mamba_live_state.cc" -o "$release/lib/libmamba-live-state.so"
c++ -std=c++20 "${common[@]}" -fopenmp -ffp-contract=off -DOLALA_PRIVATE_AVX512 \
    "$root/src/mamba_private_host.cc" -lmvec -o "$release/lib/libmamba-private.so"
c++ -std=c++17 "${common[@]}" -fvisibility=hidden "$root/src/mamba_layer_native.cc" \
    -lggml-cpu -lggml-base -o "$release/lib/libmamba-layer-native.so"
c++ -std=c++17 "${common[@]}" -fvisibility=hidden "$root/src/mamba_phase_selective.cc" \
    -lggml-cpu -lggml-base -o "$release/lib/libmamba-phase-selective.so"
python3 -B "$root/scripts/stage-portable-resident.py" "$release" "$fork"
install -m 644 "$root/docs/portable-resident-notices.txt" "$release/share/olala/licenses/resident-NOTICES.txt"
