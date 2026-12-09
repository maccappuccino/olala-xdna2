#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work="$root/.work"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data" XDG_STATE_HOME="$work/state"
export PYTHONPATH="$work/llama.cpp/gguf-py"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/results"
exec 9>"$work/results/decode-state.lock"
flock -w 600 9

run=$(mktemp -d "$work/results/bf16-mixed.XXXXXXXX")
printf '%s\n' "$run"
for variable in "${!OLALA_XDNA2_@}"; do unset "$variable"; done
unset OLALA_PORTABLE OLALA_NO_FUSED_MOE

mode=experts
case ${1:-} in
    --head-only) mode=head; shift ;;
    --mamba-static) mode=mamba; shift ;;
    --head-and-mamba-static) mode=combined; shift ;;
    --head-and-experts) mode=head_experts; shift ;;
    --head-and-expert-up) mode=head_expert_up; shift ;;
    --head-and-mixer-q6) mode=head_mixer; shift ;;
esac
export_only=0
if [[ ${1:-} == --export-only ]]; then export_only=1; shift; fi
bf16="$work/models/Olala-v1.0-mini-7A1B-bf16.gguf"
safe="$work/models/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf"
mixed="$run/Olala-v1.0-mini-7A1B-bf16-experts-q8-up-q6-down.gguf"
if [[ $mode == combined ]]; then mixed="$run/Olala-v1.0-mini-7A1B-bf16-head-mamba-static-q8.gguf"; fi
if [[ $mode == mamba ]]; then mixed="$run/Olala-v1.0-mini-7A1B-bf16-mamba-static-q8.gguf"; fi
if [[ $mode == head ]]; then mixed="$run/Olala-v1.0-mini-7A1B-bf16-head-q8.gguf"; fi
if [[ $mode == head_experts ]]; then mixed="$run/Olala-v1.0-mini-7A1B-bf16-head-q8-experts-q8-up-q6-down.gguf"; fi
if [[ $mode == head_expert_up ]]; then mixed="$run/Olala-v1.0-mini-7A1B-bf16-head-q8-experts-q8-up.gguf"; fi
if [[ $mode == head_mixer ]]; then mixed="$run/Olala-v1.0-mini-7A1B-bf16-head-q8-mixer-q6.gguf"; fi
bin="$work/build-hybrid/bin"
quantize="$work/cpu-isa/znver5/bin/llama-quantize"
test -r "$work/corpus/wiki.test.raw"
printf '%s  %s\n' b266da8e292fb502b161ef0af413242f40c3d5736ebbcb5153fbf9c16bef5747 "$bf16" \
    0bb4560fa6800b41d16a15507ad1843ca17c0849ce0cc989bca337dcf55136d7 "$safe" |
    sha256sum -c -

# Retain the source dtype outside experts. Protect the activation scale in the descending projection.
"$work/iron/bin/python" -B - "$bf16" "$mode" > "$run/preserve.txt" <<'PY'
import re
import sys
from gguf import GGUFReader

mode = sys.argv[2]
for tensor in GGUFReader(sys.argv[1]).tensors:
    name = tensor.name
    kind = tensor.tensor_type.name.lower()
    if mode in ("head", "combined", "head_experts", "head_expert_up", "head_mixer") and name == "output.weight":
        kind = "q8_0"
    elif mode == "head_mixer" and re.fullmatch(r"blk[.]\d+[.](ssm_out|attn_output)[.]weight", name):
        kind = "q6_k"
    elif mode in ("mamba", "combined") and re.fullmatch(r"blk[.]\d+[.]ssm_in[.]weight", name):
        kind = "q8_0"
    elif mode in ("experts", "head_experts") and re.fullmatch(r"blk[.]\d+[.]ffn_(up|down)_exps[.]weight", name):
        kind = "q6_k" if ".ffn_down_exps." in name else "q8_0"
    elif mode == "head_expert_up" and re.fullmatch(r"blk[.]\d+[.]ffn_up_exps[.]weight", name):
        kind = "q8_0"
    print(f"^{re.escape(name)}$={kind}")

PY
"$quantize" --pure --tensor-type-file "$run/preserve.txt" "$bf16" "$mixed" Q8_0 6 \
    > "$run/quantize.log" 2>&1

"$work/iron/bin/python" -B - "$bf16" "$mixed" "$mode" <<'PY'
import re
import sys
from gguf import GGMLQuantizationType as Type, GGUFReader
import numpy as np

original = {t.name: t for t in GGUFReader(sys.argv[1]).tensors}
converted = {t.name: t for t in GGUFReader(sys.argv[2]).tensors}
assert original.keys() == converted.keys()
count = 0
mode = sys.argv[3]
for name, tensor in original.items():
    actual = converted[name]
    assert np.array_equal(tensor.shape, actual.shape), name
    changed = (
        (mode in ("head", "combined", "head_experts", "head_expert_up", "head_mixer") and name == "output.weight") or
        (mode == "head_mixer" and re.fullmatch(r"blk[.]\d+[.](ssm_out|attn_output)[.]weight", name)) or
        (mode in ("mamba", "combined") and re.fullmatch(r"blk[.]\d+[.]ssm_in[.]weight", name)) or
        (mode in ("experts", "head_experts") and re.fullmatch(r"blk[.]\d+[.]ffn_(up|down)_exps[.]weight", name)) or
        (mode == "head_expert_up" and re.fullmatch(r"blk[.]\d+[.]ffn_up_exps[.]weight", name))
    )
    if changed:
        dtype = Type.Q6_K if ".ffn_down_exps." in name or (mode == "head_mixer" and name != "output.weight") else Type.Q8_0
        assert tensor.tensor_type == Type.BF16 and actual.tensor_type == dtype, name
        count += 1
    else:
        assert tensor.tensor_type == actual.tensor_type, name
        assert np.array_equal(tensor.data.view(np.uint8), actual.data.view(np.uint8)), name
assert count == {"head": 1, "mamba": 29, "combined": 30, "experts": 72, "head_experts": 73,
                 "head_expert_up": 37, "head_mixer": 37}[mode], count
print(f"{count} tensors converted directly from BF16")

PY
sha256sum "$mixed" > "$run/mixed.sha256"
if ((export_only)); then exit; fi

quality=(-f "$work/corpus/wiki.test.raw" -c 512 -b 512 -ub 512 -np 1 --chunks "${QUALITY_CHUNKS:-4}" -nr)
common=(--device none -ngl 0 -t "${CPU_THREADS:-6}" -fa on)
pin=(taskset -c "${CPU_SET:-0-5}")
kld="$run/bf16.kld"
quality_profiles=(mixed safe2)
performance_profiles=(safe2-a bf16 mixed safe2-b)
if [[ $mode != experts ]]; then
    :
elif [[ $# -eq 1 ]]; then
    reference=$(realpath "$1")
    if [[ "$reference" != "$work/results/bf16-mixed."* ]]; then
        printf 'The reference must be a bf16-mixed result directory.\n' >&2
        exit 2
    fi
    kld="$reference/bf16.kld"
    test -r "$kld"
    printf '%s\n' "$reference" > "$run/reference.txt"
    quality_profiles=(mixed)
    performance_profiles=(mixed)
else
    "${pin[@]}" "$bin/llama-perplexity" -m "$bf16" "${common[@]}" "${quality[@]}" \
        --kl-divergence-base "$kld" > "$run/quality-bf16.log" 2>&1
fi

if [[ $mode != experts ]]; then
    bin="$work/bf16-boundary/build/bin"
    kld="$work/results/bf16-xdna.aOj3dwe7/bf16.kld"
    quality_profiles=(mixed)
    performance_profiles=(bf16-a mixed-a mixed-b bf16-b)
fi

for profile in "${quality_profiles[@]}"; do
    model="$mixed"
    if [[ "$profile" == safe2 ]]; then model="$safe"; fi
    "${pin[@]}" "$bin/llama-perplexity" -m "$model" "${common[@]}" "${quality[@]}" \
        --kl-divergence --kl-divergence-base "$kld" > "$run/quality-$profile.log" 2>&1
    grep -E '^Mean +KLD: +[0-9]' "$run/quality-$profile.log"
done

if [[ $mode == combined ]]; then exit; fi

for profile in "${performance_profiles[@]}"; do
    case "$profile" in
        bf16*) model="$bf16" ;;
        mixed*) model="$mixed" ;;
        *) model="$safe" ;;
    esac
    if [[ $mode != experts ]]; then
        "${pin[@]}" "$bin/llama-bench" -m "$model" "${common[@]}" --repack 0 -b 1024 -ub 512 \
            -p 128 -n 64 -r 3 -o json > "$run/$profile.json" 2> "$run/$profile.log"
    else
        "${pin[@]}" "$bin/llama-bench" -m "$model" "${common[@]}" --repack 0 -b 1024 -ub 512 \
        -p 512 -n 64 -r 3 -o json > "$run/$profile.json" 2> "$run/$profile.log"
    fi
    python3 -B scripts/bench-soc.py "$run/energy-$profile" "${pin[@]}" "$bin/llama-bench" \
        -m "$model" "${common[@]}" --repack 0 -b 1024 -ub 512 \
        -p 0 -n 0 -pg 512,32 -r 4 -o json
done
