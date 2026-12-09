// Experimental Wi output consumer for the fixed, blocked Olala M512 projection.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

extern "C" __m512 _ZGVeN16v_expf(__m512);

namespace {
constexpr int tokens = 512, heads = 48, rank = 4, width = 64;
constexpr int channels = 7680, tile = 64, head_stride = 131, block = 8;
constexpr int groups_n = 15, columns = 8, row_tiles = 8;
constexpr int ranks_bc = 8, width_bc = 128, bc_start = heads * head_stride;

inline __m512 bf16_widen(__m256i words) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(words), 16));
}

inline __m256i bf16_narrow(__m512 values) {
    const auto bits = _mm512_castps_si512(values);
    const auto ties = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    return _mm512_cvtepi32_epi16(
        _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(bits, ties), _mm512_set1_epi32(0x7fff)), 16));
}

inline float bf16_widen(uint16_t word) {
    return std::bit_cast<float>(uint32_t(word) << 16);
}

inline uint16_t bf16_narrow(float value) {
    const auto bits = std::bit_cast<uint32_t>(value);
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

struct Source {
    const uint16_t *data;
    const float *scale_b;
    const float *scale_a;
    int joins;
    int token;

    const uint16_t *blocked_row(int channel) const {
        const int col = channel / tile % columns;
        const int n_group = channel / tile / columns;
        const int row_tile = token / tile;
        const int rows_per_join = 4 / joins;
        const int join = row_tile % 4 / rows_per_join;
        const int local_row = ((row_tile / 4) * rows_per_join + row_tile % rows_per_join);
        const int physical_tile = ((col * joins + join) * groups_n + n_group) * (row_tiles / joins) + local_row;
        const int offset = ((token % tile / block) * (tile / block) + channel % tile / block) * block * block;
        return data + physical_tile * tile * tile + offset + token % block * block;
    }

    int row_in_scratch;

    inline __m512 convert(__m256i code, int channel) const {
        const auto scaled = _mm512_mul_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(code)), _mm512_loadu_ps(scale_b + channel)),
            _mm512_set1_ps(scale_a[token]));
        return bf16_widen(bf16_narrow(scaled));
    }

    template<int mode>
    __m512 read(int channel) const {
        if constexpr (mode == 0) {
            return bf16_widen(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(
                data + token * channels + channel)));
        } else if constexpr (mode == 2) {
            return convert(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(
                data + row_in_scratch * channels + channel)), channel);
        } else {
            // The N64 producer keeps eight consecutive channels in one row of
            // each block. Olala's 131-channel head stride can cross blocks.
            alignas(16) int16_t lanes[24];
            const int aligned = channel & ~(block - 1);
            const int shift = channel - aligned;
            for (int i = 0; i < (shift ? 3 : 2); ++i) {
                _mm_store_si128(reinterpret_cast<__m128i *>(lanes + i * block),
                                _mm_loadu_si128(reinterpret_cast<const __m128i *>(blocked_row(aligned + i * block))));
            }
            return convert(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(lanes + shift)), channel);
        }
    }

    template<int mode>
    float scalar(int channel) const {
        if constexpr (mode == 0) {
            return bf16_widen(data[token * channels + channel]);
        } else {
            const auto bits = mode == 2 ? data[row_in_scratch * channels + channel]
                                        : blocked_row(channel)[channel % block];
            const auto code = std::bit_cast<int16_t>(bits);
            return bf16_widen(bf16_narrow((float(code) * scale_b[channel]) * scale_a[token]));
        }
    }

};

inline __m512 sigmoid(__m512 z) {
    const auto one = _mm512_set1_ps(1.0f);
    const auto minus_abs = _mm512_castsi512_ps(
        _mm512_or_si512(_mm512_castps_si512(z), _mm512_set1_epi32(int32_t(0x80000000u))));
    const auto e = _ZGVeN16v_expf(minus_abs);
    const auto positive = _mm512_cmp_ps_mask(z, _mm512_setzero_ps(), _CMP_GE_OQ);
    return _mm512_div_ps(_mm512_mask_mov_ps(e, positive, one), _mm512_add_ps(one, e));
}

float softplus(float x) {
    return std::fmax(x, 0.0f) + std::log1p(std::exp(-std::abs(x)));
}

template<int mode>
void consume_token(Source source, const float *mx, const float *mz, const float *mo,
                   const float *norm, float epsilon, const float *dt_bias,
                   const float *corrected, uint16_t *values, uint16_t *gates,
                   float *bc, float *phase) {
    const int token = source.token;
    const auto *selected = corrected + token * 80;
    auto *phase_row = phase + token * (32 + 4 * heads);
    for (int i = 0; i < 32; ++i) {
        phase_row[i] = std::tanh(selected[i]) * 3.14159265358979323846f;
    }
    for (int head = 0; head < heads; ++head) {
        const int first = head * head_stride;
        const auto dt = softplus(selected[32 + head] + dt_bias[head]);
        const auto alpha = std::exp(std::fmin(-softplus(source.scalar<mode>(first + 129)), -1e-4f) * dt);
        const auto trap = std::exp(-softplus(-source.scalar<mode>(first + 130)));
        auto *coeff = phase_row + 32 + 4 * head;
        coeff[0] = dt;
        coeff[1] = alpha;
        coeff[2] = (1 - trap) * dt * alpha;
        coeff[3] = trap * dt;
        for (int dim = 0; dim < width; dim += 16) {
            const auto x = source.read<mode>(first + width + dim);
            const auto z = source.read<mode>(first + dim);
            for (int r = 0; r < rank; ++r) {
                const int weight = (head * rank + r) * width + dim;
                const int position = token * heads * rank * width + weight;
                const auto value = _mm512_mul_ps(x, _mm512_loadu_ps(mx + weight));
                const auto zw = _mm512_mul_ps(z, _mm512_loadu_ps(mz + weight));
                const auto gate = _mm512_mul_ps(
                    _mm512_mul_ps(zw, sigmoid(zw)), _mm512_loadu_ps(mo + weight));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(values + position), bf16_narrow(value));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(gates + position), bf16_narrow(gate));
            }
        }
    }
    for (int r = 0; r < ranks_bc; ++r) {
        __m512 panels[width_bc / 16];
        auto squares = _mm512_setzero_ps();
        for (int i = 0; i < width_bc / 16; ++i) {
            panels[i] = source.read<mode>(bc_start + r * width_bc + i * 16);
            squares = _mm512_add_ps(squares, _mm512_mul_ps(panels[i], panels[i]));
        }
        const auto rms = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(squares) / width_bc + epsilon));
        for (int i = 0; i < width_bc / 16; ++i) {
            const auto gains = _mm512_loadu_ps(norm + (r / rank) * width_bc + i * 16);
            _mm512_storeu_ps(bc + (token * ranks_bc + r) * width_bc + i * 16,
                             _mm512_mul_ps(_mm512_mul_ps(panels[i], rms), gains));
        }
    }
}

void reblock(const Source &source, uint16_t *scratch) {
    for (int col = 0; col < columns; ++col) {
        for (int group = 0; group < groups_n; ++group) {
            const int first = (group * columns + col) * tile;
            const auto *fragment = source.blocked_row(first);
            for (int n_block = 0; n_block < tile / block; ++n_block) {
                for (int row = 0; row < block; ++row) {
                    const auto *packed = fragment + (n_block * block + row) * block;
                    auto *target = scratch + row * channels + first + n_block * block;
                    _mm_store_si128(reinterpret_cast<__m128i *>(target),
                                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(packed)));
                }
            }
        }
    }
}

template<int mode>
void consume(const uint16_t *input, const float *sa, const float *sb_shifted,
             const float *mx, const float *mz, const float *mo,
             const float *norm, float epsilon, const float *dt_bias,
             const float *corrected, uint16_t *values, uint16_t *gates,
             float *bc, float *phase, int joins, int threads) {
    if constexpr (mode == 2) {
        #pragma omp parallel num_threads(threads)
        {
            // One M8 INT16 slab per thread, recycled after all its Wi
            // consumers complete. The scratch never holds any BF16 tensor.
            alignas(64) uint16_t scratch[block * channels];
            #pragma omp for schedule(static)
            for (int first = 0; first < tokens; first += block) {
                reblock(Source{input, sb_shifted, sa, joins, first, 0}, scratch);
                for (int row = 0; row < block; ++row) {
                    const Source source{scratch, sb_shifted, sa, joins, first + row, row};
                    consume_token<mode>(source, mx, mz, mo, norm, epsilon, dt_bias,
                                        corrected, values, gates, bc, phase);
                }
            }
        }
    } else {
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (int token = 0; token < tokens; ++token) {
            const Source source{input, sb_shifted, sa, joins, token, 0};
            consume_token<mode>(source, mx, mz, mo, norm, epsilon, dt_bias,
                                corrected, values, gates, bc, phase);
        }
    }
}

}

extern "C" int olala_int16_consume_wi(const uint16_t *input, const float *sa, const float *sb_shifted,
                                      const float *mx, const float *mz, const float *mo,
                                      const float *norm, float epsilon, const float *dt_bias,
                                      const float *corrected, uint16_t *values, uint16_t *gates,
                                      float *bc, float *phase, int joins, int threads, int mode) {
    if (!input || !mx || !mz || !mo || !norm || !dt_bias || !corrected || !values || !gates || !bc || !phase ||
        (joins != 1 && joins != 2) || threads < 1 || epsilon <= 0 ||
        (mode != 0 && (!sa || !sb_shifted)) || mode < 0 || mode > 2) {
        return 1;
    }
    const auto run = mode == 2 ? consume<2> : mode == 1 ? consume<1> : consume<0>;
    run(input, sa, sb_shifted, mx, mz, mo, norm, epsilon, dt_bias,
        corrected, values, gates, bc, phase, joins, threads);
    return 0;
}
