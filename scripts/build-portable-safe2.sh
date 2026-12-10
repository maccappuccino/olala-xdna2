#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work="$root/.work"
job=$(realpath -m -- "${1:?supply a build directory under .work}")
[[ $job == "$work/"* ]] || { printf 'Build directory must be under .work\n' >&2; exit 2; }
mode=${2:-all}
[[ $mode == all || $mode == stage ]] || exit 2
fork=7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a
project=fe7647125773509eaac76941f2f9c5bb85c49624
sdk="$work/fastflow/fastflow-sdk-linux-x86_64"
cmake="$work/tools/usr/bin/cmake"
cmake_runtime="$work/tools/usr/lib/x86_64-linux-gnu"
compiler_notices="$work/iron/lib/python3.14/site-packages/fastflow_sdk_compiler_core-0.1.0.dist-info/licenses"
cpu=(-march=znver5 -mno-prefetchi -mshstk -fcf-protection=full)
exports=("-ffile-prefix-map=$job/fork=llama.cpp" "-ffile-prefix-map=$job/build=build" "-ffile-prefix-map=$root=olala-xdna2")

project_source() {
    local file=$1
    if [[ -f $root/engine-source/$project/$file ]]; then
        cat "$root/engine-source/$project/$file"
    else
        git -C "$root" show "$project:src/$file"
    fi
}

if [[ $mode == all ]]; then mkdir "$job"; fi
export TMPDIR="$job/tmp" XDG_CACHE_HOME="$job/cache" XDG_CONFIG_HOME="$job/config"
export XDG_DATA_HOME="$job/data" XDG_STATE_HOME="$job/state" NPU_CACHE_HOME="$job/cache/npu"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME"
if [[ $mode == all ]]; then
    mkdir "$job/fork"
    git -C "$work/llama.cpp" archive "$fork" | tar -xf - -C "$job/fork"
    GIT_CEILING_DIRECTORIES="$job" git -C "$job/fork" apply "$root/scripts/portable-safe2-olala.patch"
    for header in projection_ipc.hpp decode_state_abi.hpp; do
        project_source "$header" > "$job/fork/src/models/$header"
    done
    (cd "$job/fork/src/models" && printf '%s  %s\n' \
        'ff9489ef73ede7d39f02444337f29251ab8291b0a1854084b54c4821a7f8b9e6' projection_ipc.hpp |
        sha256sum --strict -c -)
    GIT_CEILING_DIRECTORIES="$job" git -C "$job/fork" apply "$root/scripts/portable-bf16-highest.patch"
    GIT_CEILING_DIRECTORIES="$job" git -C "$job/fork" apply "$root/scripts/portable-attention-graph.patch"
    GIT_CEILING_DIRECTORIES="$job" git -C "$job/fork" apply "$root/scripts/portable-medium-graph.patch"
    install -m 644 "$root/src/mamba_live_hook.hpp" "$job/fork/src/models/"
    GIT_CEILING_DIRECTORIES="$job" git -C "$job/fork" apply "$root/scripts/portable-resident-graph.patch"
    LD_LIBRARY_PATH="$cmake_runtime" "$cmake" -S "$job/fork" -B "$job/build" \
        -DCMAKE_BUILD_TYPE=Release "-DCMAKE_C_FLAGS=${cpu[*]} ${exports[*]}" \
        "-DCMAKE_CXX_FLAGS=${cpu[*]} ${exports[*]}" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DGGML_NATIVE=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=ON -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF \
        -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DBUILD_SHARED_LIBS=ON \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN;$ORIGIN/../lib' \
        > "$job/configure.log" 2>&1
    LD_LIBRARY_PATH="$cmake_runtime" "$cmake" --build "$job/build" -j "${BUILD_JOBS:-6}" \
        --target llama-cli llama-server llama-perplexity > "$job/build.log" 2>&1
fi

(
    cd "$job/fork/src/models"
    sha256sum --strict -c - <<'EOF'
73fc55933b878a6da4d53a938ba87ad2a0a091ee84fb4de7bc649f28062a1a8b  olala.cpp
b2aa40e35f31651177d2af37979bf1c1fbc0093d624221355b2b571b41b468bc  projection_ipc.hpp
51727742c4e376c8539d6abc377d8655a902a3743d6439d204d4d4cd46c00236  decode_state_abi.hpp
4cf08ddf8a62342d1f86c757fc1f0d431125f4bcf1f42358da22f5d9e7c17a23  ../llama-graph.cpp
EOF
)
bin="$job/build/bin"
stage=$(mktemp -d "$job/stage.XXXXXXXX")
target="$job/olala-xdna2-0.1.2-alpha-linux-x86_64-krackan"
[[ ! -e $target ]]
share="$stage/share/olala"
mkdir -p "$stage/bin" "$stage/lib" "$share/programs/safe2" "$share/licenses"
install -m 755 "$root/scripts/portable-safe2-launch.sh" "$stage/bin/olala"
cp "$bin/llama-cli" "$bin/llama-server" "$stage/bin/"
for library in libggml libggml-base libggml-cpu libllama libllama-common libmtmd; do
    cp -a "$bin/$library.so."* "$stage/lib/"
done
cp "$bin/libllama-cli-impl.so" "$bin/libllama-server-impl.so" "$stage/lib/"
cp "$sdk/lib/libhrx.so.0" "$stage/lib/"
project_source native_hrx.cpp > "$job/native_hrx.cpp"
GIT_CEILING_DIRECTORIES="$job" git -C "$job" apply "$root/scripts/portable-attention-hrx.patch"
GIT_CEILING_DIRECTORIES="$job" git -C "$job" apply "$root/scripts/portable-medium-hrx.patch"
(cd "$job" && printf '%s  %s\n' \
    'd52e4010c289e2fc56da0713db9c37585fcc5b75f88ef481f4e3b98bad90f7d6' native_hrx.cpp |
    sha256sum --strict -c -)
c++ -std=c++17 -Wall -Wextra -Werror -O3 -fPIC -shared "${cpu[@]}" "${exports[@]}" \
    "$job/native_hrx.cpp" -I"$root/src" -I"$job/fork/src/models" -I"$job/fork/ggml/include" -I"$sdk/include" \
    -L"$bin" -L"$sdk/lib" -Wl,-z,defs '-Wl,-rpath,$ORIGIN' -lhrx -lggml-base -lggml-cpu \
    -o "$stage/lib/libolala-native-mamba.so"
cp "$work/native-programs-v2/"mamba-fused-{128,256,512}.{txn,xclbin} "$share/programs/safe2/"
mkdir "$share/programs/attention"
cp "$work/qwen-hybrid/programs/"qwen-{q,o}-512.{txn,xclbin} "$share/programs/attention/"
cp "$work/falcon-ministral-hybrid/programs/"ministral-{q,o}-512.{txn,xclbin} "$share/programs/attention/"
mkdir "$share/programs/medium"
cp "$work/results/bf16-xdna.GaFCPU4I/packed/"mamba-flm-512.{txn,xclbin} "$share/programs/medium/"
cp "$root/LICENSE" "$share/licenses/olala-xdna2-LICENSE"
cp "$job/fork/LICENSE" "$share/licenses/llama-cpp-LICENSE"
cp "$job/fork/licenses/LICENSE-jsonhpp" "$share/licenses/"
cp "$sdk/licenses/hrx-LICENSE" "$share/licenses/"
cp "$compiler_notices/"{llvm-LICENSE.txt,aie-api-LICENSE,aie-runtime-LICENSE.txt,iron-tools-LICENSE,bootgen-LICENSE,hrx-xclbinutil-LICENSE} "$share/licenses/"
cp "$work/iron/lib/python3.14/site-packages/fastflow_sdk_ops-0.1.0.dist-info/licenses/IRON-LICENSE" "$share/licenses/"
install -m 644 "$root/docs/portable-safe2-readme.txt" "$stage/README.txt"
install -m 644 "$root/docs/portable-safe2-aie-provenance.json" "$share/aie-provenance.json"
install -m 644 "$root/docs/portable-attention-aie-provenance.json" "$share/attention-aie-provenance.json"
install -m 644 "$root/docs/portable-medium-aie-provenance.json" "$share/medium-aie-provenance.json"
install -m 644 "$root/docs/portable-medium-notices.txt" "$share/licenses/medium-NOTICES.txt"
(
    cd "$stage"
    sha256sum --strict -c - <<'EOF'
748a8d1554b5e7059d0639a4a5b5263efc4f9a8fe30d393575c51d04c13c7c11  lib/libhrx.so.0
522a092fe2120f371af4370f3b90af1cbed163d70886a5cb1ca0241995868f55  share/olala/programs/safe2/mamba-fused-128.txn
ab12d42c3d6833b881d7c01afbcd04432a32cdf81d4970a5cf739b2a571ad99e  share/olala/programs/safe2/mamba-fused-128.xclbin
d55c69b3fa7a4194240f8c9de0bc629fac8c4358c2a20e87bc3a0a1aaa5b7538  share/olala/programs/safe2/mamba-fused-256.txn
a613d40e44ae4605aa221f13da98d7393a905a420bb524ba070df1d07dd0a112  share/olala/programs/safe2/mamba-fused-256.xclbin
93c1792e494957aece1c6a6f97640f7be24e244a6fc95f1b1add9c8490024cf6  share/olala/programs/safe2/mamba-fused-512.txn
7f74c318c2d5ff369ae72c533bce133dfbeeeb9ffe1b4d5906e139b5f983fd77  share/olala/programs/safe2/mamba-fused-512.xclbin
c6403f1968774e5ba10ac0e2a8df7549a610e1c2fa2968c23d8828fedd840378  share/olala/programs/attention/qwen-q-512.txn
72763d16f97d976b193ff6afb656184e0b41dde5e72eed709796c0d624b323c3  share/olala/programs/attention/qwen-q-512.xclbin
c6403f1968774e5ba10ac0e2a8df7549a610e1c2fa2968c23d8828fedd840378  share/olala/programs/attention/qwen-o-512.txn
72763d16f97d976b193ff6afb656184e0b41dde5e72eed709796c0d624b323c3  share/olala/programs/attention/qwen-o-512.xclbin
5ed5ee50ed95003a73d349bfce609894189213063d73a15cdd8fd88e176a1513  share/olala/programs/attention/ministral-q-512.txn
34fc928b3a74b1715e76f7fb0bf4985703834a4ed7adcba0596e25b63fce29ef  share/olala/programs/attention/ministral-q-512.xclbin
5ed5ee50ed95003a73d349bfce609894189213063d73a15cdd8fd88e176a1513  share/olala/programs/attention/ministral-o-512.txn
34fc928b3a74b1715e76f7fb0bf4985703834a4ed7adcba0596e25b63fce29ef  share/olala/programs/attention/ministral-o-512.xclbin
92e757bd1a845bcfa8c22c0e8e2b8992f8a6387431fbe0e4133fd0804dea8cb9  share/olala/programs/medium/mamba-flm-512.txn
e52678b29c33bc136ef9aba815bc114a4c51bdf9264eed04d73a0dbf9be26274  share/olala/programs/medium/mamba-flm-512.xclbin
EOF
    find bin lib share README.txt -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)
mv -T "$stage" "$target"
printf '%s\n' "$target"
