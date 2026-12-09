// Diagnostic kernels for the Olala expert descent, with K=768 and N=384.
#include <immintrin.h>
#include <cstddef>
#include <cstdint>

extern "C" void ggml_vec_dot_bf16(int n, float *s, std::size_t bs, const uint16_t *x,
                                 std::size_t bx, const uint16_t *y, std::size_t by, int nrc);

extern "C" void dense_down(const uint16_t *weights, const uint16_t *activation,
                           const int *experts, float *out, int routes, int input, int output) {
    for (int r = 0; r < routes; ++r) {
        const auto *expert = weights + std::size_t(experts[r]) * output * input;
        for (int n = 0; n < output; ++n) {
            ggml_vec_dot_bf16(input, out + r * output + n, 0, expert + n * input, 0,
                              activation + r * input, 0, 1);
        }
    }
}

template<bool skip_zero>
static void tiled_down(const uint16_t *weights, const uint16_t *activation,
                            const int *experts, float *out, int routes, int input, int output) {
    constexpr int outputs_per_tile = 64;
    const int pairs = input / 2;
    for (int r = 0; r < routes; ++r) {
        const auto *expert = weights + std::size_t(experts[r]) * output * input;
        const auto *values = activation + r * input;
        int active_pairs[384];
        int active_count = 0;
        for (int k = 0; k < pairs; ++k) {
            if (!skip_zero || ((values[2 * k] | values[2 * k + 1]) & 0x7fff)) {
                active_pairs[active_count++] = k;
            }
        }
        for (int n = 0; n < output; n += outputs_per_tile) {
            const auto *tile = expert + n * input;
            __m512 sum[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(),
                             _mm512_setzero_ps(), _mm512_setzero_ps()};
            for (int i = 0; i < active_count; ++i) {
                const int k = active_pairs[i];
                const uint32_t pair = values[2 * k] | (uint32_t(values[2 * k + 1]) << 16);
                const auto input_pair = (__m512bh) _mm512_set1_epi32(static_cast<int>(pair));
                const auto *panel = tile + k * outputs_per_tile * 2;
                for (int group = 0; group < 4; ++group) {
                    const auto w = (__m512bh) _mm512_loadu_si512(panel + group * 32);
                    sum[group] = _mm512_dpbf16_ps(sum[group], w, input_pair);
                }
            }
            for (int group = 0; group < 4; ++group) {
                _mm512_storeu_ps(out + r * output + n + group * 16, sum[group]);
            }
        }
    }
}

extern "C" void dense_tiled_down(const uint16_t *weights, const uint16_t *activation,
                       const int *experts, float *out, int routes, int input, int output) {
    tiled_down<false>(weights, activation, experts, out, routes, input, output);
}

extern "C" void sparse_down(const uint16_t *weights, const uint16_t *activation,
                       const int *experts, float *out, int routes, int input, int output) {
    tiled_down<true>(weights, activation, experts, out, routes, input, output);
}

extern "C" void paired_down(const uint16_t *weights, const uint16_t *activation,
                            const int *experts, float *out, int routes, int input, int output) {
    for (int r = 0; r < routes;) {
        const auto *expert = weights + std::size_t(experts[r]) * output * input;
        if (r + 1 == routes || experts[r] != experts[r + 1]) {
            dense_down(weights, activation + r * input, experts + r, out + r * output, 1, input, output);
            ++r;
            continue;
        }
        const auto *first = activation + r * input;
        const auto *second = first + input;
        for (int n = 0; n < output; ++n) {
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
            const auto *w = expert + n * input;
            for (int k = 0; k < input; k += 64) {
                const auto w0 = (__m512bh) _mm512_loadu_si512(w + k);
                const auto w1 = (__m512bh) _mm512_loadu_si512(w + k + 32);
                a0 = _mm512_dpbf16_ps(a0, w0, (__m512bh) _mm512_loadu_si512(first + k));
                a1 = _mm512_dpbf16_ps(a1, w1, (__m512bh) _mm512_loadu_si512(first + k + 32));
                b0 = _mm512_dpbf16_ps(b0, w0, (__m512bh) _mm512_loadu_si512(second + k));
                b1 = _mm512_dpbf16_ps(b1, w1, (__m512bh) _mm512_loadu_si512(second + k + 32));
            }
            out[r * output + n] = static_cast<float>(double(_mm512_reduce_add_ps(a0)) + _mm512_reduce_add_ps(a1));
            out[(r + 1) * output + n] = static_cast<float>(double(_mm512_reduce_add_ps(b0)) + _mm512_reduce_add_ps(b1));
        }
        r += 2;
    }
}

extern "C" void sparse_pair_down(const uint16_t *weights, const uint16_t *activation,
                                 const int *experts, float *out, int routes, int input, int output) {
    constexpr int outputs_per_tile = 64;
    for (int r = 0; r < routes;) {
        if (r + 1 == routes || experts[r] != experts[r + 1]) {
            sparse_down(weights, activation + r * input, experts + r, out + r * output, 1, input, output);
            ++r;
            continue;
        }
        const auto *expert = weights + std::size_t(experts[r]) * output * input;
        const auto *first = activation + r * input;
        const auto *second = first + input;
        int active_pairs[384];
        int active_count = 0;
        for (int k = 0; k < input / 2; ++k) {
            if ((first[2 * k] | first[2 * k + 1] | second[2 * k] | second[2 * k + 1]) & 0x7fff) {
                active_pairs[active_count++] = k;
            }
        }
        for (int n = 0; n < output; n += outputs_per_tile) {
            const auto *tile = expert + n * input;
            __m512 sum_first[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(),
                                   _mm512_setzero_ps(), _mm512_setzero_ps()};
            __m512 sum_second[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(),
                                    _mm512_setzero_ps(), _mm512_setzero_ps()};
            for (int i = 0; i < active_count; ++i) {
                const int k = active_pairs[i];
                const uint32_t first_pair = first[2 * k] | (uint32_t(first[2 * k + 1]) << 16);
                const uint32_t second_pair = second[2 * k] | (uint32_t(second[2 * k + 1]) << 16);
                const auto a = (__m512bh) _mm512_set1_epi32(static_cast<int>(first_pair));
                const auto b = (__m512bh) _mm512_set1_epi32(static_cast<int>(second_pair));
                const auto *panel = tile + k * outputs_per_tile * 2;
                for (int group = 0; group < 4; ++group) {
                    const auto w = (__m512bh) _mm512_loadu_si512(panel + group * 32);
                    sum_first[group] = _mm512_dpbf16_ps(sum_first[group], w, a);
                    sum_second[group] = _mm512_dpbf16_ps(sum_second[group], w, b);
                }
            }
            for (int group = 0; group < 4; ++group) {
                _mm512_storeu_ps(out + r * output + n + group * 16, sum_first[group]);
                _mm512_storeu_ps(out + (r + 1) * output + n + group * 16, sum_second[group]);
            }
        }
        r += 2;
    }
}
