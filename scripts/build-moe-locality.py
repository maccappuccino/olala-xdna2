"""Build an opt-in MoE routing trace and BF16 row-reuse variant for the Flm server."""

import argparse
from pathlib import Path
import shlex
import subprocess

root = Path(__file__).resolve().parents[1]
work = root / ".work"
experiment = work / "bf16-boundary"
source = experiment / "llama.cpp/ggml/src/ggml-cpu"
build = experiment / "build/ggml/src"
objects = build / "CMakeFiles/ggml-cpu.dir"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--paired-dot", action="store_true", help="include the AVX512 BF16 paired-dot experiment")
parser.add_argument("--q8-paired-dot", action="store_true", help="include the AVX2 Q8_0 paired-dot experiment")
parser.add_argument("--mamba-nvb4", action="store_true", help="use one 64-value sweep for rank-four prefill")
parser.add_argument("--expert-queue", action="store_true", help="include the expert-level scheduling experiment")
parser.add_argument("--fused-expert-pairs", action="store_true", help="include the fused decode expert-pair experiment")
parser.add_argument("--mamba-paired-tokens", action="store_true", help="include the Mamba paired-state-sweep experiment")
parser.add_argument("--sparse-down", action="store_true", help="use prepared BF16 expert descent sidecars")
parser.add_argument("--sparse-wide", action="store_true", help="schedule sparse descents with 64 outputs per tile")
parser.add_argument("--sparse-queue", action="store_true", help="schedule whole sparse route pairs across experts")
args = parser.parse_args()
if args.sparse_wide and not args.sparse_down:
    parser.error("--sparse-wide requires --sparse-down")
if args.sparse_queue and not args.sparse_wide:
    parser.error("--sparse-queue requires --sparse-wide")
if args.sparse_queue and args.expert_queue:
    parser.error("--sparse-queue and --expert-queue each replace the expert scheduling loop")
if args.sparse_down and not (args.paired_dot and args.q8_paired_dot):
    parser.error("--sparse-down requires the paired BF16 and Q8_0 control")
paired_dot = args.paired_dot
variant = "moe-locality-pair" if paired_dot else "moe-locality"
if args.q8_paired_dot:
    variant += "-q8"
if args.expert_queue:
    variant += "-expert-queue"
if args.fused_expert_pairs:
    variant += "-fused-expert-pairs"
if args.mamba_paired_tokens:
    variant += "-mamba-paired-tokens"
if args.sparse_down:
    variant += "-sparse-down"
if args.sparse_wide:
    variant += "-wide"
if args.sparse_queue:
    variant += "-queue"
output = experiment / (variant + ("-nvb4" if args.mamba_nvb4 else ""))
output.mkdir(exist_ok=True)


def insert(text, anchor, code, scope):
    start = text.index(scope)
    offset = text.index(anchor, start)
    return text[:offset] + code + text[offset:]


flags = dict(line.split(" = ", 1) for line in (objects / "flags.make").read_text().splitlines() if " = " in line)
replacements = {}

sources = [("ggml-cpu.c", "C", "cc"), ("ops.cpp", "CXX", "c++")]
if args.q8_paired_dot:
    sources.append(("arch/x86/quants.c", "C", "cc"))

for filename, language, compiler in sources:
    text = (source / filename).read_text()
    if filename == "ggml-cpu.c":
        text = insert(text, "    // reset current_chunk", r'''
    if (ith == 0) {
        const char * trace = getenv("OLALA_MOE_ROUTE_TRACE");
        if (trace) {
            int unique = 0;
            int64_t max_routes = 0;
            for (int e = 0; e < n_as; ++e) {
                unique += matrix_row_counts[e] != 0;
                max_routes = MAX(max_routes, matrix_row_counts[e]);
            }
            fprintf(stderr, "OLALA_MOE graph weight=%s tokens=%lld routes=%lld unique=%d max=%lld slab=%zu\n",
                    src0->name, (long long) ids->ne[1], (long long) (ids->ne[1]*n_ids),
                    unique, (long long) max_routes, (size_t) ne01*nb01);
        }
    }

''', "static void ggml_compute_forward_mul_mat_id(")
        if args.expert_queue:
            text = insert(text, "    for (int cur_a = 0; cur_a < n_as; ++cur_a) {", r'''
    // Give each worker a whole expert to keep its rows and activations local.
    // The first counter starts at nth, following the jobs initially assigned by thread index.
    if (ids->ne[1] >= 128 && (type == GGML_TYPE_BF16 || type == GGML_TYPE_Q8_0) &&
            getenv("OLALA_MOE_EXPERT_QUEUE")) {
        atomic_int * next_expert = (atomic_int *) atomic_current_chunk;
        const void * wdata = src1->type == vec_dot_type ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);
        for (int expert = ith; expert < n_as;
                expert = atomic_fetch_add_explicit(next_expert, 1, memory_order_relaxed)) {
            const int64_t routes = matrix_row_counts[expert];
            if (routes == 0) {
                continue;
            }
            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0, src1, ids, expert, 0, ne01, 0, routes,
                (const char *) src0->data + expert * nb02, matrix_rows, row_size, src1_cont, wdata);
        }
        return;
    }

''', "    // reset current_chunk")
        text = insert(text, "    float tmp[16];", r'''
    // Reuse each BF16 weight row across this chunk's routed activations.
    if (type == GGML_TYPE_BF16 && ir1_end - ir1_start > 1 && getenv("OLALA_MOE_REUSE_ROWS")) {
        for (int64_t start = ir1_start; start < ir1_end; start += blck_1) {
            const int64_t count = MIN(blck_1, ir1_end - start);
            const char * inputs[16];
            float * outputs[16];
            for (int64_t i = 0; i < count; ++i) {
                const struct mmid_row_mapping row = MMID_MATRIX_ROW(cur_a, start + i);
                const int64_t slot = row.i1 % ne11;
                const int64_t token = row.i2;
                inputs[i] = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                     ? (slot + token*ne11)*row_size : slot*nb11 + token*nb12);
                outputs[i] = (float *) ((char *) dst->data + row.i1*nb1 + token*nb2);
            }
            for (int64_t r = ir0_start; r < ir0_end; ++r) {
                const char * weight = src0_cur + r*nb01;
                for (int64_t i = 0; i < count; ++i) {
                    vec_dot(ne00, outputs[i] + r, 0, weight, 0, inputs[i], 0, 1);
                }
            }
        }
        return;
    }

''', "static void ggml_compute_forward_mul_mat_id_one_chunk(")
        if paired_dot:
            text = insert(text, "static void ggml_compute_forward_mul_mat_id_one_chunk(", r'''
#if defined(__AVX512BF16__)
// Keep the same two accumulators and reduction order as ggml_vec_dot_bf16.
static void olala_moe_bf16_dot_pair(int64_t n, const ggml_bf16_t * weight,
                                   const ggml_bf16_t * first, const ggml_bf16_t * second,
                                   float * out_first, float * out_second) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
    for (int64_t k = 0; k < n; k += 64) {
        const __m512bh w0 = (__m512bh) _mm512_loadu_si512(weight + k);
        const __m512bh w1 = (__m512bh) _mm512_loadu_si512(weight + k + 32);
        a0 = _mm512_dpbf16_ps(a0, w0, (__m512bh) _mm512_loadu_si512(first + k));
        a1 = _mm512_dpbf16_ps(a1, w1, (__m512bh) _mm512_loadu_si512(first + k + 32));
        b0 = _mm512_dpbf16_ps(b0, w0, (__m512bh) _mm512_loadu_si512(second + k));
        b1 = _mm512_dpbf16_ps(b1, w1, (__m512bh) _mm512_loadu_si512(second + k + 32));
    }
    *out_first = (float) ((ggml_float) _mm512_reduce_add_ps(a0) + (ggml_float) _mm512_reduce_add_ps(a1));
    *out_second = (float) ((ggml_float) _mm512_reduce_add_ps(b0) + (ggml_float) _mm512_reduce_add_ps(b1));
}
#endif

''', "static void ggml_compute_forward_mul_mat_id_one_chunk(")
            text = text.replace("                for (int64_t i = 0; i < count; ++i) {\n                    vec_dot",
                                r'''                int64_t i = 0;
#if defined(__AVX512BF16__)
                if (ne00 % 64 == 0) {
                    for (; i + 1 < count; i += 2) {
                        olala_moe_bf16_dot_pair(ne00, (const ggml_bf16_t *) weight,
                                               (const ggml_bf16_t *) inputs[i],
                                               (const ggml_bf16_t *) inputs[i + 1],
                                               outputs[i] + r, outputs[i + 1] + r);
                    }
                }
#endif
                for (; i < count; ++i) {
                    vec_dot''', 1)
        if args.q8_paired_dot:
            scope = "static void ggml_compute_forward_mul_mat_id_one_chunk("
            text = insert(text, scope, r'''
#if defined(__AVX2__)
void olala_moe_q8_dot_pair(int n, const void * weight, const void * first, const void * second,
                         float * out_first, float * out_second);
#endif

''', "\nstruct mmid_row_mapping")
            text = insert(text, "    // Reuse each BF16", r'''
    const bool reuse_bf16 = type == GGML_TYPE_BF16 && getenv("OLALA_MOE_REUSE_ROWS");
#if defined(__AVX2__)
    const bool reuse_q8 = type == GGML_TYPE_Q8_0 && vec_dot_type == GGML_TYPE_Q8_0 &&
        ne12 >= 32 && getenv("OLALA_MOE_REUSE_Q8");
#else
    const bool reuse_q8 = false;
#endif
''', scope)
            text = text.replace(
                "if (type == GGML_TYPE_BF16 && ir1_end - ir1_start > 1 && getenv(\"OLALA_MOE_REUSE_ROWS\"))",
                "if ((reuse_bf16 || reuse_q8) && ir1_end - ir1_start > 1)", 1)
            if not paired_dot:
                text = text.replace("                for (int64_t i = 0; i < count; ++i) {\n                    vec_dot",
                                    "                int64_t i = 0;\n                for (; i < count; ++i) {\n                    vec_dot", 1)
            else:
                text = text.replace("if (ne00 % 64 == 0)", "if (reuse_bf16 && ne00 % 64 == 0)", 1)
            text = insert(text, "                for (; i < count; ++i) {", r'''
#if defined(__AVX2__)
                if (reuse_q8) {
                    for (; i + 1 < count; i += 2) {
                        olala_moe_q8_dot_pair(ne00, weight, inputs[i], inputs[i + 1],
                                              outputs[i] + r, outputs[i + 1] + r);
                    }
                }
#endif
''', scope)
        if args.sparse_down:
            scope = "static void ggml_compute_forward_mul_mat_id_one_chunk("
            text = insert(text, scope, r'''
const uint16_t * olala_moe_sparse_weights(const char * name, int expert);
void olala_moe_sparse_release_original(const char * name, const void * original);
void olala_moe_sparse_rows(const uint16_t * weights, const uint16_t * first,
                           const uint16_t * second, float * out_first, float * out_second,
                           int begin, int end);

''', "\nstruct mmid_row_mapping")
            text = insert(text, "    if ((reuse_bf16 || reuse_q8)", r'''
    const uint16_t * sparse_weights = NULL;
    const bool sparse_replace = getenv("OLALA_MOE_SPARSE_REPLACE_MODEL") != NULL;
    if (reuse_bf16 && vec_dot_type == GGML_TYPE_BF16 && ne00 == 768 && ne01 == 384 &&
            src0->ne[2] == 256 && (sparse_replace ||
            (ids->ne[1] >= 96 && ir0_start % 16 == 0 && ir0_end % 16 == 0))) {
        sparse_weights = olala_moe_sparse_weights(src0->name, cur_a);
        if (sparse_replace && sparse_weights) {
            olala_moe_sparse_release_original(src0->name, src0->data);
        }
    }

''', scope)
            text = text.replace("if ((reuse_bf16 || reuse_q8) && ir1_end - ir1_start > 1)",
                                "if (sparse_weights || ((reuse_bf16 || reuse_q8) && ir1_end - ir1_start > 1))", 1)
            text = insert(text, "            for (int64_t r = ir0_start;", r'''
            if (sparse_weights) {
                for (int64_t i = 0; i < count; i += 2) {
                    const bool pair = i + 1 < count;
                    olala_moe_sparse_rows(sparse_weights, (const uint16_t *) inputs[i],
                        pair ? (const uint16_t *) inputs[i + 1] : NULL, outputs[i],
                        pair ? outputs[i + 1] : NULL, ir0_start, ir0_end);
                }
                continue;
            }

''', scope)
            if args.sparse_wide:
                marker = "        int chunk_size = 16;"
                offset = text.index(marker, text.index("static void ggml_compute_forward_mul_mat_id("))
                text = text[:offset] + r'''
        const bool sparse_wide = type == GGML_TYPE_BF16 && ne00 == 768 && ne01 == 384 &&
            src0->ne[2] == 256 && (ids->ne[1] >= 96 || getenv("OLALA_MOE_SPARSE_REPLACE_MODEL")) &&
            getenv("OLALA_MOE_REUSE_ROWS") &&
            olala_moe_sparse_weights(src0->name, cur_a);
''' + text[offset:].replace(marker, "        int chunk_size = sparse_wide ? 64 : 16;", 1)
            if args.sparse_queue:
                scope = "    ggml_barrier(params->threadpool);\n\n    for (int cur_a = 0; cur_a < n_as; ++cur_a) {"
                if text.count(scope) != 1:
                    raise RuntimeError("Unexpected expert work queue")
                text = text.replace(scope, r'''
    ggml_barrier(params->threadpool);

    if (type == GGML_TYPE_BF16 && ne00 == 768 && ne01 == 384 && n_as == 256 &&
            ids->ne[1] >= 96 && getenv("OLALA_MOE_REUSE_ROWS") &&
            getenv("OLALA_MOE_SPARSE_PAIR_QUEUE") && olala_moe_sparse_weights(src0->name, 0)) {
        static atomic_bool traced = false;
        if (!atomic_load_explicit(&traced, memory_order_relaxed) &&
                !atomic_exchange_explicit(&traced, true, memory_order_relaxed)) {
            fprintf(stderr, "OLALA_MOE_SPARSE paired queue active\n");
        }
        int boundaries[257] = {0};
        for (int expert = 0; expert < n_as; ++expert) {
            boundaries[expert + 1] = boundaries[expert] + (matrix_row_counts[expert] + 1) / 2;
        }
        atomic_int * next_pair = (atomic_int *) atomic_current_chunk;
        const void * wdata = src1->type == vec_dot_type ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);
        for (int job = ith; job < boundaries[n_as];
                job = atomic_fetch_add_explicit(next_pair, 1, memory_order_relaxed)) {
            int low = 0, high = n_as;
            while (low + 1 < high) {
                const int mid = (low + high) / 2;
                if (boundaries[mid] <= job) {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            const int expert = low;
            const int first = 2 * (job - boundaries[expert]);
            const int last = MIN(first + 2, matrix_row_counts[expert]);
            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0, src1, ids, expert, 0, ne01, first, last,
                (const char *) src0->data + expert * nb02, matrix_rows, row_size, src1_cont, wdata);
        }
        return;
    }

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {''', 1)
    elif filename == "arch/x86/quants.c":
        text += r'''
#if defined(__AVX2__)
void olala_moe_q8_dot_pair(int n, const void * weight, const void * first, const void * second,
                         float * out_first, float * out_second);

void olala_moe_q8_dot_pair(int n, const void * weight, const void * first, const void * second,
                         float * out_first, float * out_second) {
    const block_q8_0 * x = weight;
    const block_q8_0 * a = first;
    const block_q8_0 * b = second;
    __m256 sum_a = _mm256_setzero_ps(), sum_b = _mm256_setzero_ps();
    for (int i = 0; i < n / QK8_0; ++i) {
        const __m256i qx = _mm256_loadu_si256((const __m256i *) x[i].qs);
        const __m256i qa = _mm256_loadu_si256((const __m256i *) a[i].qs);
        const __m256i qb = _mm256_loadu_si256((const __m256i *) b[i].qs);
        const float scale = GGML_CPU_FP16_TO_FP32(x[i].d);
        const __m256 da = _mm256_set1_ps(scale * GGML_CPU_FP16_TO_FP32(a[i].d));
        const __m256 db = _mm256_set1_ps(scale * GGML_CPU_FP16_TO_FP32(b[i].d));
        sum_a = _mm256_fmadd_ps(da, mul_sum_i8_pairs_float(qx, qa), sum_a);
        sum_b = _mm256_fmadd_ps(db, mul_sum_i8_pairs_float(qx, qb), sum_b);
    }
    *out_first = hsum_float_8(sum_a);
    *out_second = hsum_float_8(sum_b);
}
#endif
'''
    else:
        if args.sparse_down:
            scope = "static void ggml_compute_forward_olala_moe_f32("
            text = insert(text, scope, r'''
extern "C" const uint16_t * olala_moe_sparse_weights(const char * name, int expert);
extern "C" void olala_moe_sparse_release_original(const char * name, const void * original);
extern "C" void olala_moe_sparse_note_decode(const char * name);
extern "C" void olala_moe_sparse_rows(const uint16_t * weights, const uint16_t * first,
                                      const uint16_t * second, float * out_first, float * out_second,
                                      int begin, int end);

''', "static void ggml_compute_forward_olala_moe_f32(")
            text = insert(text, "            for (int64_t r = r0; r < r1; ++r) {\n                vec_dot((int) d.n_ff,", r'''
            if (cache_mib < 0 && W_down->type == GGML_TYPE_BF16 &&
                    d.n_ff == 768 && d.n_lat == 384 && d.n_expert == 256 &&
                    std::getenv("OLALA_MOE_SPARSE_REPLACE_MODEL")) {
                if (const auto * sparse = olala_moe_sparse_weights(W_down->name, e)) {
                    olala_moe_sparse_release_original(W_down->name, W_down->data);
                    olala_moe_sparse_note_decode(W_down->name);
                    olala_moe_sparse_rows(sparse, reinterpret_cast<const uint16_t *>(xq),
                                          nullptr, out, nullptr, r0, r1);
                    for (int64_t r = r0; r < r1; ++r) {
                        out[r] *= mul_dn;
                    }
                    i += r1 - r0;
                    continue;
                }
            }
''', "// ---- stage C: expert down rows")
        text = insert(text, "        for (int64_t p = 0; p < T*k; ++p) {\n            order", r'''
        if (ith == 0 && std::getenv("OLALA_MOE_ROUTE_TRACE")) {
            int64_t unique = 0;
            int32_t max_routes = 0;
            for (int64_t e = 0; e < d.n_expert; ++e) {
                const int32_t routes = cnt[e + 1] - cnt[e];
                unique += routes != 0;
                max_routes = std::max(max_routes, routes);
            }
            fprintf(stderr, "OLALA_MOE fused weight=%s tokens=%lld routes=%lld unique=%lld max=%d slab=%zu\n",
                    W_up->name, (long long) T, (long long) (T*k), (long long) unique,
                    max_routes, d.n_ff*W_up->nb[1] + d.n_lat*W_down->nb[1]);
        }
''', "static void ggml_compute_forward_olala_moe_f32(")
        if args.fused_expert_pairs:
            scope = "static void ggml_compute_forward_olala_moe_f32("
            text = insert(text, "    // the experts are read", r'''
    const bool fuse_pairs = cache_mib < 0 && T <= 8 && T*k >= nth &&
        std::getenv("OLALA_MOE_FUSE_EXPERT_PAIRS");
''', scope)
            text = insert(text, "        // expert up rows", r'''
        if (fuse_pairs) {
            // Own each route through up, ReLU² and down, with no intermediate barrier.
            olala_moe_split(T*k, ith, nth, &a, &b);
            for (int64_t i = a; i < b; ++i) {
                const int64_t pair = order[i];
                const int32_t expert = sel[pair];
                const char * up_weights = (const char *) W_up->data + expert*W_up->nb[2];
                const char * down_weights = (const char *) W_down->data + expert*W_down->nb[2];
                const char * up_input = latq + (pair/k)*qs_up;
                float * up_output = up + pair*d.n_ff;
                olala_moe_gemv(W_up, up_weights, d.n_lat, 0, d.n_ff, up_input, qs_up, 1, up_output, d.n_ff);
                olala_moe_relu2(tmp, up_output, d.n_ff);
                const float multiplier = olala_moe_row_mul(W_down->type, tmp, d.n_ff);
                olala_moe_scale(tmp, d.n_ff, multiplier);
                olala_moe_quantize(W_down->type, tmp, upq, d.n_ff);
                float * down_output = down + pair*d.n_lat;
                olala_moe_gemv(W_down, down_weights, d.n_ff, 0, d.n_lat, upq, qs_dn, 1, down_output, d.n_lat);
                for (int64_t row = 0; row < d.n_lat; ++row) {
                    down_output[row] *= multiplier;
                }
            }
        }

''', scope)
            text = text.replace("        // expert up rows, flattened over (pair in expert order, row)\n        {",
                                "        // expert up rows, flattened over (pair in expert order, row)\n        if (!fuse_pairs) {", 1)
            text = text.replace("    ggml_barrier(params->threadpool);\n\n    // ---- stage C: expert down rows, flattened over (pair in expert order, row)\n    {",
                                "    // ---- stage C: expert down rows, flattened over (pair in expert order, row)\n"
                                "    if (!fuse_pairs) {\n        ggml_barrier(params->threadpool);", 1)
        if args.mamba_paired_tokens:
            text = insert(text, "static void m3_prefill_token_dispatch(", r'''
#if defined(M3_SIMD) && GGML_F32_EPR == 16
// Olala rank four. Preserve each token's FMA order while keeping the
// intermediate state for both tokens in registers.
static void olala_m3_prefill_pair(float * state, const float * k0, const float * q0, const float * v0,
                                float * o0, float alpha0, float coeff0,
                                const float * k1, const float * q1, const float * v1,
                                float * o1, float alpha1, float coeff1) {
    constexpr int width = 128, values = 64, rank = 4;
    const auto a0 = GGML_F32_VEC_SET1(alpha0), c0 = GGML_F32_VEC_SET1(coeff0);
    const auto a1 = GGML_F32_VEC_SET1(alpha1), c1 = GGML_F32_VEC_SET1(coeff1);
    for (int p = 0; p < values; p += GGML_F32_EPR) {
        GGML_F32_VEC vb0[rank], vb1[rank], out0[rank], out1[rank];
        for (int r = 0; r < rank; ++r) {
            vb0[r] = GGML_F32_VEC_LOAD(v0 + r*values + p);
            vb1[r] = GGML_F32_VEC_LOAD(v1 + r*values + p);
            out0[r] = out1[r] = GGML_F32_VEC_ZERO;
        }
        for (int d = 0; d < width; ++d) {
            auto * row = state + d*values + p;
            auto kv0 = GGML_F32_VEC_MUL(GGML_F32_VEC_SET1(k0[d]), vb0[0]);
            auto kv1 = GGML_F32_VEC_MUL(GGML_F32_VEC_SET1(k1[d]), vb1[0]);
            for (int r = 1; r < rank; ++r) {
                kv0 = GGML_F32_VEC_FMA(kv0, GGML_F32_VEC_SET1(k0[r*width + d]), vb0[r]);
                kv1 = GGML_F32_VEC_FMA(kv1, GGML_F32_VEC_SET1(k1[r*width + d]), vb1[r]);
            }
            const auto u0 = GGML_F32_VEC_FMA(GGML_F32_VEC_MUL(a0, GGML_F32_VEC_LOAD(row)), c0, kv0);
            const auto u1 = GGML_F32_VEC_FMA(GGML_F32_VEC_MUL(a1, u0), c1, kv1);
            GGML_F32_VEC_STORE(row, u1);
            for (int r = 0; r < rank; ++r) {
                out0[r] = GGML_F32_VEC_FMA(out0[r], GGML_F32_VEC_SET1(q0[r*width + d]), u0);
                out1[r] = GGML_F32_VEC_FMA(out1[r], GGML_F32_VEC_SET1(q1[r*width + d]), u1);
            }
        }
        for (int r = 0; r < rank; ++r) {
            GGML_F32_VEC_STORE(o0 + r*values + p, out0[r]);
            GGML_F32_VEC_STORE(o1 + r*values + p, out1[r]);
        }
    }
}
#endif

''', "#define M3_PREFILL_T")
            scope = "const int64_t tok0 = seq*T, tok1 = (seq + 1)*T;"
            text = insert(text, "                // U_0", r'''
#if defined(M3_SIMD) && GGML_F32_EPR == 16
                const bool pair_tokens = R == 4 && D_qk == 128 && D_v == 64 &&
                    std::getenv("OLALA_MAMBA_PAIR_TOKENS");
#endif

''', scope)
            text = insert(text, "                    m3_prefill_token_dispatch(", r'''
#if defined(M3_SIMD) && GGML_F32_EPR == 16
                    if (pair_tokens && tok + 1 < tok1) {
                        alignas(64) float k1[4*128], q1[4*128], v1[4*64], w1[4*64], o1[4*64];
                        const float dt1 = dt_n, alpha1 = alpha_n, gamma1 = trap_n*dt_n;
                        float delta1 = 0.0f;
                        if (tok + 2 < tok1) {
                            tok_scalars(tok + 2, h, dt_n, alpha_n, trap_n);
                            delta1 = (1.0f - trap_n)*dt_n;
                        }
                        const float * bc1 = shared + (tok + 1)*prep_stride;
                        build_kqvw(tok + 1, h, bc1, bc1 + 2*R*D_qk, dt1, ang, k1, q1, v1, w1);
                        olala_m3_prefill_pair(Ubuf, k, q, v, obuf, alpha, gamma + delta,
                                            k1, q1, v1, o1, alpha1, gamma1 + delta1);
                        m3_prefill_epilogue(y_d + (tok*H + h)*D_v, obuf, k, q, v, w, Gbuf, D_h, delta, R, D_qk, D_v);
                        m3_prefill_epilogue(y_d + ((tok + 1)*H + h)*D_v, o1, k1, q1, v1, w1, Gbuf, D_h, delta1, R, D_qk, D_v);
                        if (++tok + 1 == tok1) {
                            memcpy(k, k1, sizeof(k1));
                            memcpy(v, v1, sizeof(v1));
                        }
                        continue;
                    }
#endif

''', scope)
        if args.mamba_nvb4:
            text = insert(text, "    switch (R) {", r'''
#if defined(M3_SIMD) && GGML_F32_EPR == 16
    // Keep all 64 value lanes in one sweep so each K/Q broadcast feeds
    // every value block. The per-lane accumulation order is unchanged.
    if (R == 4 && D_qk == 128 && D_v == 64 && std::getenv("OLALA_MAMBA_NVB4")) {
        m3_prefill_token<4, 4>(U, k, q, v, o, alpha, c, D_qk, D_v);
        return;
    }
#endif
''', "static void m3_prefill_token_dispatch(")
    patched = output / filename
    patched.parent.mkdir(parents=True, exist_ok=True)
    patched.write_text(text)
    compile_flags = [arg for suffix in ("DEFINES", "INCLUDES", "FLAGS")
                     for arg in shlex.split(flags[f"{language}_{suffix}"])]
    compile_flags.extend(["-iquote", str((source / filename).parent)])
    obj = patched.with_suffix(patched.suffix + ".o")
    subprocess.run([compiler, *compile_flags, "-c", patched, "-o", obj], check=True)
    replacements["CMakeFiles/ggml-cpu.dir/ggml-cpu/" + filename + ".o"] = str(obj)

command = shlex.split((objects / "link.txt").read_text())
command = [arg for arg in command if not arg.startswith("-Wl,--dependency-file=")]
command[command.index("-o") + 1] = str(output / "libggml-cpu.so.0")
if args.sparse_down:
    runtime = output / "cpu_moe_sparse_runtime.o"
    subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-mavx512bf16", "-c",
                    root / "src/cpu_moe_sparse_runtime.cpp", "-o", runtime], check=True)
    command.append(str(runtime))
subprocess.run([replacements.get(arg, arg) for arg in command], cwd=build, check=True)
print(output)
