#!/usr/bin/env bash
set -euo pipefail

prefix=$(cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/.." && pwd)
usage() {
    printf 'Usage: olala chat|serve --model FILE [--backend cpu|npu] [-- engine options]\n'
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
case ${1:-} in
    chat) command=llama-cli; frontend=(--no-repack --no-warmup) ;;
    serve) command=llama-server; frontend=(--host 127.0.0.1 --no-repack --no-warmup) ;;
    *) usage >&2; exit 2 ;;
esac
shift
model=
backend=cpu
while (($#)); do
    case $1 in
        --model) model=${2:?missing model path}; shift 2 ;;
        --backend) backend=${2:?missing backend}; shift 2 ;;
        --) shift; break ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ ! -f $model || ! -r $model ]]; then
    printf 'Supply a readable Safe2 GGUF with --model.\n' >&2
    exit 2
fi
for variable in "${!OLALA_@}"; do unset "$variable"; done
unset LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT
case $backend in
    cpu) ;;
    npu)
        export OLALA_XDNA2_NATIVE_LIBRARY="$prefix/lib/libolala-native-mamba.so"
        export OLALA_XDNA2_NATIVE_PROGRAMS="$prefix/share/olala/programs/safe2"
        export OLALA_XDNA2_NATIVE_LAYERS=36 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_XDNA2_NATIVE_ADAPTIVE=1
        ;;
    *) usage >&2; exit 2 ;;
esac
exec "$prefix/bin/$command" "${frontend[@]}" --device none -ngl 0 -t 6 -fa on -b 512 -ub 512 -m "$model" "$@"
