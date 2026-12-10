#!/usr/bin/env bash
# Build inside an isolated Noble userland prepared below .work.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
job=$(realpath -- "${1:?supply the build directory under .work}")
[[ $job == "$root/.work/"* ]] || exit 2
mode=${2:-all}
[[ $mode == all || $mode == build ]] || exit 2
mkdir -p "$job"/{build,tmp,logs,home,cache}
mkdir -p "$job/root"/{source,build,user,cache,logs}
export TMPDIR="$job/tmp"
if [[ $mode == all ]]; then
    mkdir "$job/source"
    git -C "$root/.work/llama.cpp" archive 7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a |
        tar -xf - -C "$job/source"
    GIT_CEILING_DIRECTORIES="$job" git -C "$job/source" apply "$root/scripts/portable-generic-backends.patch"
fi
bwrap --die-with-parent --unshare-user --unshare-net --unshare-ipc --unshare-pid --cap-drop ALL \
    --ro-bind "$job/root" / --proc /proc --dev /dev \
    --ro-bind "$job/source" /source --bind "$job/build" /build --bind "$job/tmp" /tmp \
    --bind "$job/home" /user --bind "$job/cache" /cache \
    --bind "$job/logs" /logs --clearenv --setenv PATH /usr/bin:/bin --setenv HOME /user \
    --setenv TMPDIR /tmp --setenv XDG_CACHE_HOME /cache --setenv LC_ALL C \
    --chdir /build /bin/bash -euc '
        flags="-march=x86-64 -mtune=generic -ffile-prefix-map=/source=llama.cpp -ffile-prefix-map=/build=build"
        cmake -G Ninja -S /source -B /build -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
            "-DCMAKE_C_FLAGS=$flags" "-DCMAKE_CXX_FLAGS=$flags" \
            -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_OPENMP=ON \
            -DGGML_BLAS=OFF -DGGML_RPC=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF \
            -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF \
            -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DBUILD_SHARED_LIBS=ON \
            -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON "-DCMAKE_INSTALL_RPATH=\$ORIGIN;\$ORIGIN/../lib" \
            > /logs/configure.log 2>&1
        cmake --build /build -j "$1" --target llama-cli llama-server > /logs/build.log 2>&1
    ' -- "${BUILD_JOBS:-8}"
