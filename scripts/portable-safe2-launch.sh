#!/usr/bin/env bash
set -euo pipefail

prefix=$(cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/.." && pwd)
usage() {
    printf 'Usage: olala chat|serve --model FILE [--backend cpu|npu] [--npu-profile safe2|bf16-highest|bf16-medium|bf16-resident|qwen3-qo|ministral8b-qo] [-- engine options]\n'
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
profile=
while (($#)); do
    case $1 in
        --model) model=${2:?missing model path}; shift 2 ;;
        --backend) backend=${2:?missing backend}; shift 2 ;;
        --npu-profile) profile=${2:?missing NPU profile}; shift 2 ;;
        --) shift; break ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ ! -f $model || ! -r $model ]]; then
    printf 'Supply a readable GGUF with --model.\n' >&2
    exit 2
fi
for variable in "${!OLALA_@}"; do unset "$variable"; done
unset LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT
case $backend in
    cpu) [[ -z $profile ]] || { usage >&2; exit 2; } ;;
    npu)
        case ${profile:-safe2} in
            safe2|bf16-highest)
                if [[ $profile == bf16-highest ]]; then export OLALA_XDNA2_NATIVE_BF16=1; fi
                export OLALA_XDNA2_NATIVE_PROGRAMS="$prefix/share/olala/programs/safe2"
                export OLALA_XDNA2_NATIVE_LAYERS=36 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1 OLALA_XDNA2_NATIVE_ADAPTIVE=1
                ;;
            bf16-medium)
                # The stock checkpoint scheduler can split a 512-token prompt into 508+4.
                frontend+=(--ctx-checkpoints 0)
                export OLALA_XDNA2_NATIVE_FLM_MEDIUM=1 OLALA_XDNA2_NATIVE_BF16=1
                export OLALA_XDNA2_NATIVE_LAYERS=36 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1
                export OLALA_XDNA2_NATIVE_PROGRAMS="$prefix/share/olala/programs/medium"
                ;;
            bf16-resident)
                python=${LLAMA_XDNA2_RESIDENT_PYTHON:-/usr/bin/python3}
                if [[ $python != /* || ! -x $python ]]; then
                    printf 'bf16-resident requires an absolute Python executable path. Set LLAMA_XDNA2_RESIDENT_PYTHON.\n' >&2
                    exit 2
                fi
                exec "$python" -IB "$prefix/share/olala/resident/portable_resident_supervisor.py" \
                    "$prefix" "$model" "$prefix/bin/$command" "${frontend[@]}" --ctx-checkpoints 0 \
                    --device none -ngl 0 -t 6 -fa on -b 512 -ub 512 -m "$model" "$@"
                ;;
            qwen3-qo|ministral8b-qo)
                if [[ $profile == qwen3-qo ]]; then
                    export OLALA_XDNA2_ATTN_PREFILL=qwen3
                else
                    export OLALA_XDNA2_ATTN_PREFILL=ministral
                fi
                export OLALA_XDNA2_NATIVE_PROGRAMS="$prefix/share/olala/programs/attention"
                ;;
            *) usage >&2; exit 2 ;;
        esac
        export OLALA_XDNA2_NATIVE_LIBRARY="$prefix/lib/libolala-native-mamba.so"
        ;;
    *) usage >&2; exit 2 ;;
esac
exec "$prefix/bin/$command" "${frontend[@]}" --device none -ngl 0 -t 6 -fa on -b 512 -ub 512 -m "$model" "$@"
