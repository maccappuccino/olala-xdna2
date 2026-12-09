#!/usr/bin/env bash
# Full-Olala comparison on Krackan. All hardware work shares the project lock.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
work="$PWD/.work"
live="$work/mamba-live"
stable="$work/bf16-boundary/build/bin"
model="$work/models/Olala-v1.0-mini-7A1B-bf16.gguf"
corpus="$work/corpus/wiki.test.raw"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" XDG_CONFIG_HOME="$work/config"
export XDG_DATA_HOME="$work/data" XDG_STATE_HOME="$work/state" BENCH_CPU_CLOCKS=0-5
export NPU_CACHE_HOME="$work/mamba-wave-pipeline/cache"
export PYTHONPATH="$work/bf16-boundary/llama.cpp/gguf-py" OPENBLAS_NUM_THREADS=1
mkdir -p "$live/runs" "$TMPDIR"
exec 9>"$work/results/decode-state.lock"
flock -w 600 9
run=$(mktemp -d "$live/runs/XXXXXXXX")
printf '%s\n' "$run"
socket="$run/w.sock"
worker=
stop_worker() {
    if [[ -n $worker ]]; then
        kill -TERM "$worker" 2>/dev/null || true
        wait "$worker" 2>/dev/null || true
        worker=
    fi
}
trap stop_worker EXIT
set_profile() {
    stop_worker
    for variable in "${!OLALA_XDNA2_@}"; do unset "$variable"; done
    unset OLALA_PORTABLE OLALA_NO_FUSED_MOE OLALA_M_PRIM OLALA_M_CHUNK_SIZE OLALA_GGML_OP OLALA_DUMP_DIR
    export LD_LIBRARY_PATH="$live/bin:$stable"
    case "$1" in
        cpu) ;;
        iron)
            export OLALA_XDNA2_NATIVE_BF16=1 OLALA_XDNA2_NATIVE_MAMBA_FUSED=1
            export OLALA_XDNA2_NATIVE_LAYERS=36 OLALA_XDNA2_NATIVE_PROFILE=1
            export OLALA_XDNA2_NATIVE_LIBRARY="$work/bf16-xdna/libolala-bf16-hrx.so"
            export OLALA_XDNA2_NATIVE_PROGRAMS="$work/native-programs-v2"
            ;;
        live)
            worker_options=()
            worker_policy=()
            case "${3:-}" in
                trace) worker_options+=(--trace-boundary --no-wo-prime) ;;
                trace-prime) worker_options+=(--trace-boundary) ;;
                budget) worker_options+=(--budget) ;;
                wo-context) worker_options+=(--wo-context) ;;
                worker-passive) worker_policy=(env OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0) ;;
                pdi-context) worker_options+=(--wo-mode pdi --wo-artifacts "$live/wo-pdis" --wo-context --budget) ;;
                pdi-proof|pdi-proof-explicit)
                    worker_options+=(--wo-mode pdi --wo-artifacts "$live/wo-pdis" --wo-context --wo-load-proof)
                    if [[ $3 == pdi-proof-explicit ]]; then worker_options+=(--wo-load-proof-explicit); fi
                    ;;
                pdi) worker_options+=(--wo-mode pdi --wo-artifacts "$live/wo-pdis") ;;
                pdi-worker-passive)
                    worker_options+=(--wo-mode pdi --wo-artifacts "$live/wo-pdis")
                    worker_policy=(env OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0)
                    ;;
                resident|resident-trace|resident-budget)
                    worker_options+=(--wo-mode resident --wo-artifacts "${OLALA_RESIDENT_IMAGE_DIR:-$live/resident-4x4}")
                    worker_policy=(env OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0)
                    if [[ $3 == resident-trace ]]; then worker_options+=(--wo-context --budget); fi
                    if [[ $3 == resident-budget ]]; then worker_options+=(--budget); fi
                    if [[ -n ${4:-} ]]; then worker_options+=(--projection-batch "$4"); fi
                    if [[ -n ${5:-} ]]; then worker_options+=(--m512-transfer "$5"); fi
                    ;;
            esac
            OMP_PROC_BIND=close OMP_PLACES='{0},{2},{4},{1}' \
                "${worker_policy[@]}" taskset -c 0,1,2,4 "$work/iron/bin/python" -B scripts/mamba-live-worker.py \
                --socket "$socket" --model "$model" \
                --projection-bundle "$work/results/bf16-boundary.k9sofr3A/shared" \
                --output-bundle "$work/results/flm-mixer-output/bundle" \
                --private-library "$live/libmamba-private.so" \
                --ggml-library "$work/mamba-layer-native/libmamba-layer-native.so" \
                --state-library "$live/libmamba-live-state.so" \
                --selective-library "$work/mamba-phase-selective/libmamba-phase-selective.so" \
                --artifacts "$work/mamba-wave-pipeline/images" --cpus 0 2 4 1 "${worker_options[@]}" \
                > "$run/$2.worker.log" 2>&1 &
            worker=$!
            for i in {1..200}; do
                [[ ! -S "$socket" ]] || break
                kill -0 "$worker"
                sleep .05
            done
            [[ -S "$socket" ]]
            export OLALA_XDNA2_EXPERIMENTAL_MAMBA_MIXER="$socket"
            ;;
        *) return 2 ;;
    esac
}
pin=(taskset -c 0-5)
common=(-m "$model" --device none -ngl 0 -t 6 -fa on)
run_correction_workload() {
    local label="$1" ubatch="$2"
    python3 -B scripts/bench-soc.py "$run/$label" "${pin[@]}" \
        "$stable/llama-bench" "${common[@]}" --repack 0 -b 512 -ub "$ubatch" \
        -pg 512,32 -p 0 -n 0 -r 1 -o json
}
# The CPU and IRON reference use their established full prompt microbatch.
# A fourth CPU arm isolates the shape effect when compared with the live arm.
case "${1:-}" in
    --resident-native-projections|--resident-native-graph|--resident-native-transfer|--resident-native-transfer-combined|--resident-local-12)
        ulimit -c 0
        unset GGML_OP_PROFILE GGML_OP_PROFILE_TOP GGML_OP_PROFILE_SKIP OMP_WAIT_POLICY GOMP_SPINCOUNT
        export OLALA_RESIDENT_IMAGE_DIR="$live/resident-large"
        configure_native() {
            set_profile live "$1" "$2" "${3:-${1%%-*}}" "${4:-}"
            export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1
            export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LARGE_BATCH=512
            export OLALA_XDNA2_EXPERIMENTAL_MAMBA_NATIVE_PROJECTIONS=1
        }
        if [[ $1 == --resident-local-12 ]]; then
            reference=${2:?use --resident-local-12 PRIOR_NATIVE_RUN [CANDIDATE_DIR]}
            candidate=${3:-$live/resident-local-12}
            test -r "$reference/both-check.logits.f32"
            export OLALA_RESIDENT_IMAGE_DIR="$candidate"
            configure_native candidate-check resident 512 both
            timeout -k 5 45 "${pin[@]}" "$live/bin/mamba-live-quality" --model "$model" --corpus "$corpus" \
                --output-prefix "$run/candidate-check" --tokens 1025 --context 1280 --threads 6 \
                --window 512 --ubatch 512 > "$run/candidate-check.log" 2>&1
            cmp "$reference/both-check.logits.f32" "$run/candidate-check.logits.f32"
            for state in "$reference"/both-check.state.*; do
                name=${state##*/}
                cmp "$state" "$run/${name/both-check/candidate-check}"
            done
            for label in reference-a candidate-a candidate-b reference-b; do
                export OLALA_RESIDENT_IMAGE_DIR="$live/resident-large"
                if [[ $label == candidate-* ]]; then OLALA_RESIDENT_IMAGE_DIR="$candidate"; fi
                configure_native "$label" resident-budget 512 both
                run_correction_workload "$label" 512
            done
            exit 0
        fi
        if [[ $1 == --resident-native-transfer || $1 == --resident-native-transfer-combined ]]; then
            reference=${2:?use --resident-native-transfer PRIOR_NATIVE_RUN}
            test -r "$reference/512-check.logits.f32"
            valid=()
            check_transfer() {
                local mode="$1"
                timeout -k 5 40 "${pin[@]}" "$live/bin/mamba-live-quality" --model "$model" --corpus "$corpus" \
                    --output-prefix "$run/$mode-check" --tokens 1025 --context 1280 --threads 6 \
                    --window 512 --ubatch 512 > "$run/$mode-check.log" 2>&1 || return 1
                cmp "$reference/512-check.logits.f32" "$run/$mode-check.logits.f32" || return 1
                for state in "$reference"/512-check.state.*; do
                    name=${state##*/}
                    cmp "$state" "$run/${name/512-check/$mode-check}" || return 1
                done
            }
            modes=(direct publish)
            if [[ $1 == --resident-native-transfer-combined ]]; then modes=(both); fi
            for mode in "${modes[@]}"; do
                configure_native "$mode-check" resident 512 "$mode"
                if check_transfer "$mode"; then
                    valid+=("$mode")
                else
                    printf '%s failed the numerical control\n' "$mode" | tee -a "$run/failed-checks"
                fi
            done
            if (( ${#valid[@]} == 0 )); then exit 1; fi
            labels=(copy-a)
            for mode in "${valid[@]}"; do labels+=("$mode-a"); done
            for (( index=${#valid[@]}-1; index>=0; index-- )); do labels+=("${valid[index]}-b"); done
            labels+=(copy-b)
            for label in "${labels[@]}"; do
                configure_native "$label" resident-budget 512 "${label%%-*}"
                run_correction_workload "$label" 512
            done
            exit 0
        fi
        if [[ $1 == --resident-native-graph ]]; then
            reference=${2:?use --resident-native-graph PRIOR_NATIVE_RUN}
            test -r "$reference/256-check.logits.f32"
            configure_native 256-graph-check resident 256
            "${pin[@]}" "$live/bin/mamba-live-quality" --model "$model" --corpus "$corpus" \
                --output-prefix "$run/256-graph-check" --tokens 1025 --context 1280 --threads 6 \
                --window 512 --ubatch 256 > "$run/256-graph-check.log" 2>&1
            cmp "$reference/256-check.logits.f32" "$run/256-graph-check.logits.f32"
            for state in "$reference"/256-check.state.*; do
                name=${state##*/}
                cmp "$state" "$run/${name/256-check/256-graph-check}"
            done
            for label in 512-a 256-a 256-b 512-b; do
                configure_native "$label" resident-budget 256
                run_correction_workload "$label" "${label%%-*}"
            done
            exit 0
        fi
        for label in 128-check 256-check 512-check; do
            configure_native "$label" resident
            "${pin[@]}" "$live/bin/mamba-live-quality" --model "$model" --corpus "$corpus" \
                --output-prefix "$run/$label" --tokens 1025 --context 1280 --threads 6 \
                --window 512 --ubatch 512 > "$run/$label.log" 2>&1
        done
        for label in 256-check 512-check; do
            cmp "$run/128-check.logits.f32" "$run/$label.logits.f32"
            for state in "$run"/128-check.state.*; do
                cmp "$state" "${state/128-check.state/$label.state}"
            done
        done
        for label in 128-a 256-a 512-a 512-b 256-b 128-b; do
            configure_native "$label" resident-budget
            run_correction_workload "$label" 512
        done
        ;;
    --resident-shape|--resident-shape-combined|--resident-shape-profile)
        ulimit -c 0
        unset GGML_OP_PROFILE GGML_OP_PROFILE_TOP GGML_OP_PROFILE_SKIP OMP_WAIT_POLICY GOMP_SPINCOUNT
        export OLALA_RESIDENT_IMAGE_DIR="$live/resident-4x4"
        labels=(128-a 256-a 512-a 512-b 256-b 128-b)
        if [[ $1 != --resident-shape ]]; then
            export OLALA_RESIDENT_IMAGE_DIR="$live/resident-2x6"
            labels=(128-a 512-a 512-b 128-b)
        fi
        if [[ $1 == --resident-shape-combined ]]; then
            for label in 128-check 512-check; do
                ubatch=${label%-*}
                set_profile live "$label" resident
                export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1
                export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LARGE_BATCH=512
                "${pin[@]}" "$live/bin/mamba-live-quality" --model "$model" --corpus "$corpus" \
                    --output-prefix "$run/$label" --tokens 513 --context 768 --threads 6 \
                    --window 512 --ubatch "$ubatch" > "$run/$label.log" 2>&1
            done
        fi
        for label in "${labels[@]}"; do
            ubatch=${label%-*}
            set_profile live "$label" resident-budget
            export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1
            export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LARGE_BATCH=512
            if [[ $1 == --resident-shape-profile ]]; then
                export GGML_OP_PROFILE=1 GGML_OP_PROFILE_TOP=512 GGML_OP_PROFILE_SKIP=$((512 / ubatch))
                export OLALA_XDNA2_EXPERIMENTAL_MAMBA_BUDGET=1
                "${pin[@]}" "$stable/llama-bench" "${common[@]}" --repack 0 \
                    -b 512 -ub "$ubatch" -p 512 -n 0 -r 1 -o json \
                    > "$run/$label.json" 2> "$run/$label.log"
            else
                run_correction_workload "$label" "$ubatch"
            fi
        done
        ;;
    --resident-partition)
        candidate=${2:?use --resident-partition RESIDENT_IMAGE_DIR}
        ulimit -c 0
        unset GGML_OP_PROFILE GGML_OP_PROFILE_TOP GGML_OP_PROFILE_SKIP OMP_WAIT_POLICY GOMP_SPINCOUNT
        for label in reference-check candidate-check; do
            export OLALA_RESIDENT_IMAGE_DIR="$live/resident-4x4"
            if [[ $label == candidate-* ]]; then OLALA_RESIDENT_IMAGE_DIR="$candidate"; fi
            set_profile live "$label" resident
            export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1
            "${pin[@]}" "$live/bin/mamba-live-quality" --model "$model" --corpus "$corpus" \
                --output-prefix "$run/$label" --tokens 257 --context 512 --threads 6 > "$run/$label.log" 2>&1
        done
        cmp "$run/reference-check.logits.f32" "$run/candidate-check.logits.f32"
        for state in "$run"/reference-check.state.*; do
            cmp "$state" "${state/reference-check.state/candidate-check.state}"
        done
        for label in reference-a candidate-a candidate-b reference-b; do
            export OLALA_RESIDENT_IMAGE_DIR="$live/resident-4x4"
            if [[ $label == candidate-* ]]; then OLALA_RESIDENT_IMAGE_DIR="$candidate"; fi
            set_profile live "$label" resident-budget
            export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1
            run_correction_workload "$label" 128
        done
        ;;
    --resident-dma)
        ulimit -c 0
        for label in separate resident; do
            mode=worker-passive
            if [[ $label == resident ]]; then mode=resident; fi
            set_profile live "$label" "$mode"
            export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1
            "${pin[@]}" "$live/bin/mamba-live-quality" --model "$model" --corpus "$corpus" \
                --output-prefix "$run/$label" --tokens 1025 --context 1280 --threads 6 > "$run/$label.log" 2>&1
        done
        ;;
    --resident-budget)
        unset OMP_WAIT_POLICY GOMP_SPINCOUNT
        export GGML_OP_PROFILE=1 GGML_OP_PROFILE_TOP=512
        for label in iron-a resident-a resident-b iron-b; do
            if [[ $label == iron-* ]]; then
                set_profile iron "$label"
                ubatch=512
            else
                set_profile live "$label" resident-budget
                export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1
                ubatch=128
            fi
            export OLALA_XDNA2_EXPERIMENTAL_MAMBA_BUDGET=1 GGML_OP_PROFILE_SKIP=$((512 / ubatch))
            "${pin[@]}" "$stable/llama-bench" "${common[@]}" --repack 0 \
                -b 512 -ub "$ubatch" -p 512 -n 0 -r 1 -o json --progress \
                > "$run/$label.json" 2> "$run/$label.log"
        done
        ;;
    --resident-quality)
        ulimit -c 0
        case "${2:-257}" in
            257) tokens=257; capacity=512 ;;
            516) tokens=516; capacity=768 ;;
            *) printf 'resident quality length must be 257 or 516\n' >&2; exit 2 ;;
        esac
        set_profile live resident resident-trace
        export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1
        "${pin[@]}" "$live/bin/mamba-live-quality" --model "$model" --corpus "$corpus" \
            --output-prefix "$run/resident" --tokens "$tokens" --context "$capacity" --threads 6 > "$run/resident.log" 2>&1
        ;;
    --resident-abba|--resident-iron)
        ulimit -c 0
        unset GGML_OP_PROFILE GGML_OP_PROFILE_TOP GGML_OP_PROFILE_SKIP
        unset OMP_WAIT_POLICY GOMP_SPINCOUNT
        if [[ $1 == --resident-abba ]]; then
            labels=(live-a resident-a resident-b live-b)
        else
            labels=(iron-a resident-a resident-b iron-b)
        fi
        for label in "${labels[@]}"; do
            case "$label" in
                iron-*)
                    set_profile iron "$label"
                    run_correction_workload "$label" 512
                    ;;
                *)
                    worker_mode=worker-passive
                    if [[ $label == resident-* ]]; then worker_mode=resident; fi
                    set_profile live "$label" "$worker_mode"
                    export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1
                    run_correction_workload "$label" 128
                    ;;
            esac
        done
        ;;
    --local-wait)
        unset GGML_OP_PROFILE GGML_OP_PROFILE_TOP GGML_OP_PROFILE_SKIP
        unset OMP_WAIT_POLICY GOMP_SPINCOUNT
        for label in live-a local-a local-b live-b; do
            set_profile live "$label"
            if [[ $label == local-* ]]; then export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1; fi
            run_correction_workload "$label" 128
        done
        ;;
    --local-wait-quality)
        worker_mode=
        if [[ ${2:-} == passive ]]; then worker_mode=worker-passive; fi
        set_profile live local "$worker_mode"
        export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1
        "${pin[@]}" "$live/bin/mamba-live-quality" --model "$model" --corpus "$corpus" \
            --output-prefix "$run/local" --tokens 257 --context 512 --threads 6 > "$run/local.log" 2>&1
        ;;
    --local-wait-budget)
        export GGML_OP_PROFILE=1 GGML_OP_PROFILE_TOP=512 GGML_OP_PROFILE_SKIP=4
        unset OMP_WAIT_POLICY GOMP_SPINCOUNT
        for label in live local; do
            set_profile live "$label" budget
            export OLALA_XDNA2_EXPERIMENTAL_MAMBA_BUDGET=1
            if [[ $label == local ]]; then export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1; fi
            "${pin[@]}" "$stable/llama-bench" "${common[@]}" --repack 0 \
                -b 512 -ub 128 -p 512 -n 0 -r 1 -o json --progress \
                > "$run/$label.json" 2> "$run/$label.log"
        done
        ;;
    --local-wait-worker)
        unset GGML_OP_PROFILE GGML_OP_PROFILE_TOP GGML_OP_PROFILE_SKIP
        unset OMP_WAIT_POLICY GOMP_SPINCOUNT
        for label in live-a local-worker-a local-worker-b live-b; do
            worker_mode=
            if [[ $label == local-worker-* ]]; then worker_mode=worker-passive; fi
            set_profile live "$label" "$worker_mode"
            if [[ $label == local-worker-* ]]; then export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1; fi
            run_correction_workload "$label" 128
        done
        ;;
    --local-wait-iron)
        unset GGML_OP_PROFILE GGML_OP_PROFILE_TOP GGML_OP_PROFILE_SKIP
        unset OMP_WAIT_POLICY GOMP_SPINCOUNT
        for label in iron-a local-worker-a local-worker-b iron-b; do
            if [[ $label == iron-* ]]; then
                set_profile iron "$label"
                run_correction_workload "$label" 512
            else
                set_profile live "$label" worker-passive
                export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1
                run_correction_workload "$label" 128
            fi
        done
        ;;
    --wo-context)
        set_profile live wo-context wo-context
        "${pin[@]}" "$stable/llama-bench" "${common[@]}" --repack 0 \
            -b 512 -ub 128 -p 512 -n 0 -r 1 -o json --progress \
            > "$run/wo-context.json" 2> "$run/wo-context.log"
        ;;
    --wo-pdi-quality)
        ulimit -c 0
        if [[ ${2:-} == combined ]]; then
            set_profile live pdi pdi-worker-passive
            export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1
        elif [[ ${2:-} == load-proof ]]; then
            set_profile live pdi pdi-proof
        elif [[ ${2:-} == load-proof-explicit ]]; then
            set_profile live pdi pdi-proof-explicit
        else
            set_profile live pdi pdi-context
            if [[ ${2:-} == first ]]; then export OLALA_XDNA2_EXPERIMENTAL_MAMBA_MIXER_LAYER_LIMIT=1; fi
        fi
        "${pin[@]}" "$live/bin/mamba-live-quality" --model "$model" --corpus "$corpus" \
            --output-prefix "$run/pdi" --tokens 257 --context 512 --threads 6 > "$run/pdi.log" 2>&1
        ;;
    --wo-pdi)
        unset GGML_OP_PROFILE GGML_OP_PROFILE_TOP GGML_OP_PROFILE_SKIP
        unset OMP_WAIT_POLICY GOMP_SPINCOUNT
        for label in live-a pdi-a pdi-b live-b; do
            worker_mode=
            if [[ $label == pdi-* ]]; then worker_mode=pdi; fi
            set_profile live "$label" "$worker_mode"
            run_correction_workload "$label" 128
        done
        ;;
    --corrections-iron)
        unset GGML_OP_PROFILE GGML_OP_PROFILE_TOP GGML_OP_PROFILE_SKIP
        unset OMP_WAIT_POLICY GOMP_SPINCOUNT
        for label in iron-a combined-a combined-b iron-b; do
            if [[ $label == iron-* ]]; then
                set_profile iron "$label"
                run_correction_workload "$label" 512
            else
                set_profile live "$label" pdi-worker-passive
                export OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1
                run_correction_workload "$label" 128
            fi
        done
        ;;
    --budget)
        export GGML_OP_PROFILE=1 GGML_OP_PROFILE_TOP=512
        for label in iron512 cpu512 cpu128 iron128 live passive live-control; do
            ubatch=128
            profile="${label%???}"
            if [[ $label == live || $label == passive || $label == live-control ]]; then profile=live; fi
            if [[ $label == *512 ]]; then ubatch=512; fi
            set_profile "$profile" "$label" budget
            export OLALA_XDNA2_EXPERIMENTAL_MAMBA_BUDGET=1 GGML_OP_PROFILE_SKIP=$((512 / ubatch))
            policy=()
            if [[ $label == passive ]]; then policy=(env OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0); fi
            "${policy[@]}" "${pin[@]}" "$stable/llama-bench" "${common[@]}" --repack 0 \
                -b 512 -ub "$ubatch" -p 512 -n 0 -r 1 -o json --progress \
                > "$run/$label.json" 2> "$run/$label.log"
        done
        ;;
    --wait-policy)
        unset GGML_OP_PROFILE GGML_OP_PROFILE_TOP GGML_OP_PROFILE_SKIP
        unset OMP_WAIT_POLICY GOMP_SPINCOUNT
        for label in live-a passive-a passive-b live-b; do
            set_profile live "$label"
            policy=()
            if [[ $label == passive-* ]]; then policy=(env OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0); fi
            python3 -B scripts/bench-soc.py "$run/$label" "${policy[@]}" "${pin[@]}" \
                "$stable/llama-bench" "${common[@]}" --repack 0 -b 512 -ub 128 \
                -pg 512,32 -p 0 -n 0 -r 1 -o json
        done
        ;;
    --budget-resume)
        set_profile live resume budget
        export OLALA_XDNA2_EXPERIMENTAL_MAMBA_BUDGET=1
        "${pin[@]}" "$live/bin/mamba-live-quality" --model "$model" --corpus "$corpus" \
            --output-prefix "$run/resume" --tokens 516 --threads 6 --timing-only --warmup 1 \
            > "$run/resume.log" 2>&1
        ;;
    --bench)
        for profile in cpu iron live cpu128 cpu128 live iron cpu; do
            arm="$profile"
            [[ ! -f "$run/$arm-128.log" ]] || arm="$profile-b"
            set_profile "${profile%128}" "$arm"
            for context in 128 512; do
                ubatch="$context"
                if [[ $profile == live || $profile == cpu128 ]]; then ubatch=128; fi
                python3 -B scripts/bench-soc.py "$run/$arm-$context" "${pin[@]}" \
                    "$stable/llama-bench" "${common[@]}" --repack 0 -b "$context" -ub "$ubatch" \
                    -pg "$context,32" -p 0 -n 0 -r 1 -o json
            done
        done
        ;;
    --ppl)
        for context in 256 512; do
            quality=("${common[@]}" -nr -f "$corpus" -c "$context" -b "$context" -np 1 --chunks 2)
            set_profile cpu "cpu-$context"
            "${pin[@]}" "$stable/llama-perplexity" "${quality[@]}" -ub 128 \
                --kl-divergence-base "$run/cpu-$context.kld" > "$run/cpu-$context.log" 2>&1
            for profile in live iron; do
                set_profile "$profile" "$profile-$context"
                ubatch="$context"
                if [[ $profile == live || $context == 256 ]]; then ubatch=128; fi
                "${pin[@]}" "$stable/llama-perplexity" "${quality[@]}" -ub "$ubatch" \
                    --kl-divergence --kl-divergence-base "$run/cpu-$context.kld" \
                    > "$run/$profile-$context.log" 2>&1
            done
        done
        ;;
    --state)
        for context in 384 516; do
            for profile in cpu live iron; do
                label="$profile-$context"
                set_profile "$profile" "$label"
                "${pin[@]}" "$live/bin/mamba-live-quality" --model "$model" --corpus "$corpus" \
                    --output-prefix "$run/$label" --tokens "$context" --threads 6 \
                    > "$run/$label.log" 2>&1
            done
        done
        ;;
    --trace-boundary|--trace-prime)
        diagnostic=trace
        if [[ $1 == --trace-prime ]]; then diagnostic=trace-prime; fi
        for label in 512-a 768-a 512-b; do
            set_profile live "$label" "$diagnostic"
            "${pin[@]}" "$live/bin/mamba-live-quality" --model "$model" --corpus "$corpus" \
                --output-prefix "$run/$label" --tokens 257 --context "${label%-*}" --threads 6 \
                > "$run/$label.log" 2>&1
        done
        ;;
    --candidate)
        reference=$(realpath -- "${2:?provide the previous --ppl results directory}")
        [[ $reference == "$live/runs/"* ]]
        for label in live live-b; do
            set_profile live "$label"
            for context in 128 512; do
                python3 -B scripts/bench-soc.py "$run/$label-$context" "${pin[@]}" \
                    "$stable/llama-bench" "${common[@]}" --repack 0 -b "$context" -ub 128 \
                    -pg "$context,32" -p 0 -n 0 -r 1 -o json
            done
        done
        for context in 256 512; do
            label="ppl-live-$context"
            set_profile live "$label"
            "${pin[@]}" "$stable/llama-perplexity" "${common[@]}" -nr -f "$corpus" \
                -c "$context" -b "$context" -np 1 --chunks 2 -ub 128 \
                --kl-divergence --kl-divergence-base "$reference/cpu-$context.kld" \
                > "$run/$label.log" 2>&1
        done
        for context in 384 516; do
            label="live-$context"
            set_profile live "$label"
            "${pin[@]}" "$live/bin/mamba-live-quality" --model "$model" --corpus "$corpus" \
                --output-prefix "$run/$label" --tokens "$context" --threads 6 > "$run/$label.log" 2>&1
        done
        ;;
    *) printf 'usage: %s --bench | --ppl | --state | --trace-boundary | --trace-prime | --candidate PPL_DIR | --budget | --wait-policy | --budget-resume | --local-wait | --local-wait-quality [passive] | --local-wait-budget | --local-wait-worker | --local-wait-iron | --wo-context | --wo-pdi-quality [combined|load-proof|load-proof-explicit] | --wo-pdi | --corrections-iron | --resident-quality [257|516] | --resident-abba | --resident-iron | --resident-budget | --resident-dma | --resident-partition IMAGE_DIR | --resident-shape | --resident-shape-combined | --resident-shape-profile | --resident-native-projections | --resident-native-graph PRIOR_NATIVE_RUN | --resident-native-transfer PRIOR_NATIVE_RUN | --resident-native-transfer-combined PRIOR_NATIVE_RUN | --resident-local-12 PRIOR_NATIVE_RUN [CANDIDATE_DIR]\n' "$0" >&2; exit 2 ;;
esac
