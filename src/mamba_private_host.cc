// Build the private packets used by the M128, eight-token routed recurrence.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>

#ifdef OLALA_PRIVATE_AVX512
#include <immintrin.h>
extern "C" __m512 _ZGVeN16v_expf(__m512);
#endif

namespace {
constexpr int tokens = 128, steps = 8, blocks = tokens / steps;
constexpr int width = 64, fragment = width / 2, rank = 4;
constexpr int heads = 48, projection_stride = 7680, head_stride = 2 * width + 3;
constexpr int key_rows = (steps + 2) * rank, query_rows = steps * rank;
constexpr int coefficients = steps * key_rows + query_rows * 8 + 16;
constexpr int sidecar = 2 * coefficients + (key_rows + query_rows) * fragment;
constexpr int resident_static = 1280, phase_packet = 640, phase_width = 32;
constexpr float pi = 3.14159265358979323846f;

float widen(uint16_t word) {
    return std::bit_cast<float>(uint32_t(word) << 16);
}

uint16_t narrow(float value) {
    const auto bits = std::bit_cast<uint32_t>(value);
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

uint16_t scalar_gate(uint16_t input, float mz, float mo) {
    const float z = widen(input) * mz;
    const float e = std::exp(-std::abs(z));
    const float sigmoid = (z >= 0 ? 1.0f : e) / (1.0f + e);
    return narrow((z * sigmoid) * mo);
}

float softplus(float x) {
    return std::fmax(x, 0.0f) + std::log1p(std::exp(-std::abs(x)));
}

int tile_index(int row, int column, int columns) {
    return (row / 8 * (columns / 8) + column / 8) * 64 + row % 8 * 8 + column % 8;
}

void pack_gate_scalar(const uint16_t *input, const float *mz, const float *mo, uint16_t *output, int row) {
    for (int dim = 0; dim < fragment; ++dim) {
        output[tile_index(row, dim, fragment)] = scalar_gate(input[dim], mz[dim], mo[dim]);
    }
}

void pack_values_scalar(const uint16_t *input, const float *mx, uint16_t *tail, uint16_t *output) {
    for (int r = 0; r < rank; ++r) {
        for (int dim = 0; dim < fragment; ++dim) {
            output[tile_index(dim, r, key_rows)] = tail[r * width + dim];
        }
    }
    for (int t = 0; t < steps; ++t) {
        const auto *xz = input + t * projection_stride;
        for (int r = 0; r < rank; ++r) {
            const int key = (t + 1) * rank + r;
            for (int dim = 0; dim < fragment; ++dim) {
                const int c = r * width + dim;
                const uint16_t value = narrow(widen(xz[dim]) * mx[c]);
                output[tile_index(dim, key, key_rows)] = value;
                if (t == steps - 1) {
                    tail[c] = value;
                }
            }
        }
    }
}

#ifdef OLALA_PRIVATE_AVX512
// Round FP32 to BF16 using the same bit operation as narrow().
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline __m256i narrow_vector(__m512i bits) {
    const auto hi = _mm512_maskz_srli_epi32(0xffff, bits, 16);
    const auto bias = _mm512_add_epi32(_mm512_set1_epi32(0x7fff),
                                      _mm512_and_si512(hi, _mm512_set1_epi32(1)));
    const auto rounded = _mm512_maskz_srli_epi32(0xffff, _mm512_add_epi32(bits, bias), 16);
    return _mm512_maskz_cvtepi32_epi16(0xffff, rounded);
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline __m512 widen_vector(const uint16_t *input) {
    const auto bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(input));
    const auto wide = _mm512_maskz_cvtepu16_epi32(0xffff, bf16);
    return _mm512_castsi512_ps(_mm512_maskz_slli_epi32(0xffff, wide, 16));
}

// The vector expf can differ from scalar libm in the last bits. Re-evaluate the
// lanes near a BF16 rounding midpoint, where that difference can change a word.
__attribute__((target("avx512f,avx512bw,avx512vl")))
void pack_gate_avx512(const uint16_t *input, const float *mz, const float *mo, uint16_t *output, int row) {
    const auto one = _mm512_set1_ps(1.0f);
    const auto sign = _mm512_set1_epi32(int32_t(0x80000000u));
    for (int dim = 0; dim < fragment; dim += 16) {
        const auto x = widen_vector(input + dim);
        const auto z = _mm512_mul_ps(x, _mm512_loadu_ps(mz + dim));
        const auto minus_abs = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(z), sign));
        const auto e = _ZGVeN16v_expf(minus_abs);
        const auto positive = _mm512_cmp_ps_mask(z, _mm512_setzero_ps(), _CMP_GE_OQ);
        const auto numerator = _mm512_mask_mov_ps(e, positive, one);
        const auto sigmoid = _mm512_div_ps(numerator, _mm512_add_ps(one, e));
        const auto value = _mm512_mul_ps(_mm512_mul_ps(z, sigmoid), _mm512_loadu_ps(mo + dim));
        const auto bits = _mm512_castps_si512(value);
        const auto fraction = _mm512_and_si512(bits, _mm512_set1_epi32(0xffff));
        auto fix = _mm512_cmpge_epu32_mask(fraction, _mm512_set1_epi32(0x7ff0)) &
                   _mm512_cmple_epu32_mask(fraction, _mm512_set1_epi32(0x8010));
        const auto magnitude = _mm512_andnot_si512(sign, bits);
        fix |= _mm512_cmpge_epu32_mask(magnitude, _mm512_set1_epi32(0x7f800000));
        const auto packed = narrow_vector(bits);
        auto *tile = output + tile_index(row, dim, fragment);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(tile), _mm256_castsi256_si128(packed));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(tile + 64), _mm256_extracti128_si256(packed, 1));
        while (fix) {
            const int lane = std::countr_zero(unsigned(fix));
            const int index = dim + lane;
            output[tile_index(row, index, fragment)] = scalar_gate(input[index], mz[index], mo[index]);
            fix &= fix - 1;
        }
    }
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline void value_rows(const uint16_t *input, const __m512 *weights, __m256i *rows) {
    const auto x = widen_vector(input);
    for (int r = 0; r < rank; ++r) {
        rows[r] = narrow_vector(_mm512_castps_si512(_mm512_mul_ps(x, weights[r])));
    }
}

// Each 128-bit lane contains an independent 8x8 transpose. The two lanes
// are written straight to the corresponding adjacent channel tiles in V.
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline void transpose_value_tiles(const __m256i *rows, uint16_t *output) {
    __m256i pairs[8], quads[8], columns[8];
    for (int i = 0; i < 8; i += 2) {
        pairs[i] = _mm256_unpacklo_epi16(rows[i], rows[i + 1]);
        pairs[i + 1] = _mm256_unpackhi_epi16(rows[i], rows[i + 1]);
    }
    for (int i = 0; i < 8; i += 4) {
        quads[i] = _mm256_unpacklo_epi32(pairs[i], pairs[i + 2]);
        quads[i + 1] = _mm256_unpackhi_epi32(pairs[i], pairs[i + 2]);
        quads[i + 2] = _mm256_unpacklo_epi32(pairs[i + 1], pairs[i + 3]);
        quads[i + 3] = _mm256_unpackhi_epi32(pairs[i + 1], pairs[i + 3]);
    }
    for (int i = 0; i < 4; ++i) {
        columns[2 * i] = _mm256_unpacklo_epi64(quads[i], quads[i + 4]);
        columns[2 * i + 1] = _mm256_unpackhi_epi64(quads[i], quads[i + 4]);
    }
    for (int i = 0; i < 8; ++i) {
        auto *low = output + 8 * i;
        auto *high = low + 8 * key_rows;
        _mm_storeu_si128(reinterpret_cast<__m128i *>(low), _mm256_castsi256_si128(columns[i]));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(high), _mm256_extracti128_si256(columns[i], 1));
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
void pack_values_avx512(const uint16_t *input, const float *mx, uint16_t *tail, uint16_t *output) {
    for (int dim = 0; dim < fragment; dim += 16) {
        __m512 weights[rank];
        __m256i rows[8];
        for (int r = 0; r < rank; ++r) {
            weights[r] = _mm512_loadu_ps(mx + r * width + dim);
            rows[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(tail + r * width + dim));
        }
        auto *tile = output + dim * key_rows;
        value_rows(input + dim, weights, rows + rank);
        transpose_value_tiles(rows, tile);
        for (int t = 1; t < steps - 1; t += 2) {
            value_rows(input + t * projection_stride + dim, weights, rows);
            value_rows(input + (t + 1) * projection_stride + dim, weights, rows + rank);
            transpose_value_tiles(rows, tile + (t + 1) / 2 * 64);
        }
        value_rows(input + (steps - 1) * projection_stride + dim, weights, rows);
        for (int r = 0; r < rank; ++r) {
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(tail + r * width + dim), rows[r]);
            rows[rank + r] = _mm256_setzero_si256();
        }
        transpose_value_tiles(rows, tile + steps / 2 * 64);
    }
}
#endif

void store_float(uint16_t *packet, int offset, float value) {
    const auto bits = std::bit_cast<uint32_t>(value);
    packet[2 * offset] = uint16_t(bits);
    packet[2 * offset + 1] = uint16_t(bits >> 16);
}
}

extern "C" void mamba_private_m128(const uint16_t *projection, const float *mx,
                                  const float *mz, const float *mo, const float *dt_bias,
                                  const float *skip, float epsilon, int count, int lanes,
                                  int threads, uint16_t *packets, float *resident) {
    float angles[tokens][phase_width];
    for (int token = 0; token < tokens; ++token) {
        const auto *row = projection + token * projection_stride;
        for (int dim = 0; dim < phase_width; ++dim) {
            angles[token][dim] = std::tanh(widen(row[heads * head_stride + 8 * 128 + dim])) * pi;
        }
    }

    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int head = 0; head < count; ++head) {
        const int wave = head / lanes, lane = head % lanes;
        for (int block = 0; block < blocks; ++block) {
            float alpha[steps], beta[steps], gamma[steps];
            auto *phase = resident + head * (resident_static + blocks * phase_packet)
                          + resident_static + block * phase_packet;
            auto *left = packets + ((wave * blocks + block) * lanes + lane) * 2 * sidecar;
            auto *right = left + sidecar;
            for (int t = 0; t < steps; ++t) {
                const int token = block * steps + t;
                const auto *xz = projection + token * projection_stride + head * head_stride;
                const float dt = softplus(widen(xz[2 * width]) + dt_bias[head]);
                alpha[t] = std::exp(std::fmin(-softplus(widen(xz[2 * width + 1])), -1e-4f) * dt);
                const float trap = std::exp(-softplus(-widen(xz[2 * width + 2])));
                beta[t] = (1 - trap) * dt * alpha[t];
                gamma[t] = trap * dt;
                for (int dim = 0; dim < phase_width; ++dim) {
                    const float increment = dt * angles[token][dim];
                    phase[2 * t * phase_width + dim] = std::cos(increment);
                    phase[(2 * t + 1) * phase_width + dim] = std::sin(increment);
                }
            }
            phase[2 * steps * phase_width] = epsilon;
            phase[2 * steps * phase_width + 1] = float(block);

            float prefix = 1.0f;
            for (int t = 0; t < steps; ++t) {
                prefix *= alpha[t];
                float weights[steps + 1]{};
                float decay = 1.0f;
                for (int p = t; p >= 0; --p) {
                    weights[p + 1] += gamma[p] * decay;
                    weights[p] += beta[p] * decay;
                    decay *= alpha[p];
                }
                for (int k = 0; k < key_rows; ++k) {
                    const float weight = k / rank <= steps ? weights[k / rank] : 0;
                    store_float(left, t * key_rows + k, weight);
                    store_float(right, t * key_rows + k, weight);
                }
                for (int q = 0; q < rank * 8; ++q) {
                    const int offset = steps * key_rows + t * rank * 8 + q;
                    store_float(left, offset, prefix);
                    store_float(right, offset, prefix);
                }
            }
            store_float(left, coefficients - 16, float(block));
            store_float(right, coefficients - 16, float(block));
            store_float(left, coefficients - 15, skip[head]);
            store_float(right, coefficients - 15, skip[head]);

            for (int side = 0; side < 2; ++side) {
                auto *v = (side == 0 ? left : right) + 2 * coefficients;
                auto *g = v + key_rows * fragment;
                for (int t = 0; t <= steps; ++t) {
                    const int token = block * steps + t - 1;
                    const auto *xz = projection + (token < 0 ? 0 : token) * projection_stride
                                     + head * head_stride + side * fragment;
                    for (int r = 0; r < rank; ++r) {
                        const int c = (head * rank + r) * width + side * fragment;
                        for (int dim = 0; dim < fragment; ++dim) {
                            const int key = t * rank + r;
                            const float value = token < 0 ? 0 : widen(xz[width + dim]) * mx[c + dim];
                            v[tile_index(dim, key, key_rows)] = narrow(value);
                            if (t >= steps) {
                                continue;
                            }
                            // The gate belongs to the current token rather than the carried V.
                            const auto *current = projection + (block * steps + t) * projection_stride
                                                  + head * head_stride + side * fragment;
                            g[tile_index(t * rank + r, dim, fragment)] = scalar_gate(current[dim], mz[c + dim], mo[c + dim]);
                        }
                    }
                }
                for (int dim = 0; dim < fragment; ++dim) {
                    for (int r = 0; r < rank; ++r) {
                        v[tile_index(dim, (steps + 1) * rank + r, key_rows)] = 0;
                    }
                }
            }
        }
    }
}

namespace {
uint64_t time_ns(bool enabled) {
    if (!enabled) {
        return 0;
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

void save_duration(uint64_t &start, uint64_t &total, bool enabled) {
    const uint64_t now = time_ns(enabled);
    total += now - start;
    start = now;
}

void pack_group_coefficients(const float *alpha, const float *beta, const float *gamma,
                             uint16_t *left, uint16_t *right) {
    float prefix = 1.0f;
    for (int t = 0; t < steps; ++t) {
        prefix *= alpha[t];
        float weights[steps + 1]{};
        float decay = 1.0f;
        for (int p = t; p >= 0; --p) {
            weights[p + 1] += gamma[p] * decay;
            weights[p] += beta[p] * decay;
            decay *= alpha[p];
        }
        for (int k = 0; k < (steps + 1) * rank; ++k) {
            const float weight = weights[k / rank];
            store_float(left, t * key_rows + k, weight);
            store_float(right, t * key_rows + k, weight);
        }
        for (int q = 0; q < rank * 8; ++q) {
            const int offset = steps * key_rows + t * rank * 8 + q;
            store_float(left, offset, prefix);
            store_float(right, offset, prefix);
        }
    }
}
}

extern "C" void mamba_private_shared_angles(const uint16_t *projection, float *angles) {
    for (int token = 0; token < tokens; ++token) {
        const auto *row = projection + token * projection_stride;
        for (int dim = 0; dim < phase_width; ++dim) {
            angles[token * phase_width + dim] =
                std::tanh(widen(row[heads * head_stride + 8 * 128 + dim])) * pi;
        }
    }
}

extern "C" void mamba_private_shared_angles_f32(const float *projection, int stride, float *angles) {
    for (int token = 0; token < tokens; ++token) {
        for (int dim = 0; dim < phase_width; ++dim) {
            angles[token * phase_width + dim] = std::tanh(projection[token * stride + dim]) * pi;
        }
    }
}

// Each call owns its output buffers. Distinct groups can be published while
// the producer processes heads from a later group. The bind step supplies
// static metadata and zero padding, including the last four keys in each V tile.
template <auto pack_gate, auto pack_values = pack_values_scalar, bool selective_dt = false>
static void private_group(const uint16_t *projection, const uint16_t *previous, const float *angles,
                          const float *mx, const float *mz, const float *mo, const float *dt_bias,
                          int first, int count, int lanes, int threads, uint16_t *packets, float *resident,
                          uint64_t *profile, const float *selective = nullptr, int selective_stride = 0,
                          const uint16_t *previous_values = nullptr) {
    const bool profiling = profile != nullptr;
    uint64_t durations[5]{};
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:durations[:5])
    for (int local_head = 0; local_head < count; ++local_head) {
        const int head = first + local_head;
        const int wave = local_head / lanes, lane = local_head % lanes;
        const int head_offset = head * head_stride;
        // The carried token in a new eight-token block is already rounded in
        // the preceding block. Keep those BF16 words without widening again.
        uint16_t tail[rank * width]{};
        if (previous_values != nullptr) {
            std::copy_n(previous_values + head * rank * width, rank * width, tail);
        } else if (previous != nullptr) {
            for (int r = 0; r < rank; ++r) {
                for (int dim = 0; dim < width; ++dim) {
                    const int c = (head * rank + r) * width + dim;
                    tail[r * width + dim] = narrow(widen(previous[head_offset + width + dim]) * mx[c]);
                }
            }
        }
        for (int block = 0; block < blocks; ++block) {
            const int first_token = block * steps;
            float dt[steps], alpha[steps], beta[steps], gamma[steps];
            auto *phase = resident + local_head * (resident_static + blocks * phase_packet)
                          + resident_static + block * phase_packet;
            auto *left = packets + ((wave * blocks + block) * lanes + lane) * 2 * sidecar;
            auto *right = left + sidecar;
            uint64_t start = time_ns(profiling);
            for (int t = 0; t < steps; ++t) {
                const auto *xz = projection + (first_token + t) * projection_stride + head_offset;
                float raw_dt = widen(xz[2 * width]);
                if constexpr (selective_dt) {
                    if (selective_stride > phase_width) {
                        const int first_dt = selective_stride - heads;
                        raw_dt = selective[(first_token + t) * selective_stride + first_dt + head];
                    }
                }
                dt[t] = softplus(raw_dt + dt_bias[head]);
                alpha[t] = std::exp(std::fmin(-softplus(widen(xz[2 * width + 1])), -1e-4f) * dt[t]);
                const float trap = std::exp(-softplus(-widen(xz[2 * width + 2])));
                beta[t] = (1 - trap) * dt[t] * alpha[t];
                gamma[t] = trap * dt[t];
            }
            save_duration(start, durations[0], profiling);
            for (int t = 0; t < steps; ++t) {
                for (int dim = 0; dim < phase_width; ++dim) {
                    const float increment = dt[t] * angles[(first_token + t) * phase_width + dim];
                    phase[2 * t * phase_width + dim] = std::cos(increment);
                    phase[(2 * t + 1) * phase_width + dim] = std::sin(increment);
                }
            }
            save_duration(start, durations[1], profiling);
            pack_group_coefficients(alpha, beta, gamma, left, right);
            save_duration(start, durations[2], profiling);
            for (int side = 0; side < 2; ++side) {
                auto *v = (side == 0 ? left : right) + 2 * coefficients;
                const int offset = side * fragment;
                const auto *value = projection + first_token * projection_stride + head_offset + width + offset;
                pack_values(value, mx + head * rank * width + offset, tail + offset, v);
            }
            save_duration(start, durations[3], profiling);
            for (int side = 0; side < 2; ++side) {
                auto *g = (side == 0 ? left : right) + 2 * coefficients + key_rows * fragment;
                for (int t = 0; t < steps; ++t) {
                    const auto *xz = projection + (first_token + t) * projection_stride
                                     + head_offset + side * fragment;
                    for (int r = 0; r < rank; ++r) {
                        const int c = (head * rank + r) * width + side * fragment;
                        pack_gate(xz, mz + c, mo + c, g, t * rank + r);
                    }
                }
            }
            save_duration(start, durations[4], profiling);
        }
    }
    if (profiling) {
        for (int phase = 0; phase < 5; ++phase) {
            profile[phase] = durations[phase];
        }
    }
}

extern "C" void mamba_private_m128_group(const uint16_t *projection, const uint16_t *previous,
                                        const float *angles, const float *mx, const float *mz,
                                        const float *mo, const float *dt_bias, int first, int count,
                                        int lanes, int threads, uint16_t *packets, float *resident,
                                        uint64_t *profile) {
    private_group<pack_gate_scalar>(projection, previous, angles, mx, mz, mo, dt_bias,
                                   first, count, lanes, threads, packets, resident, profile);
}

#ifdef OLALA_PRIVATE_AVX512
extern "C" int mamba_private_avx512_supported() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl");
}

extern "C" void mamba_private_m128_group_avx512(const uint16_t *projection, const uint16_t *previous,
                                               const float *angles, const float *mx, const float *mz,
                                               const float *mo, const float *dt_bias, int first, int count,
                                               int lanes, int threads, uint16_t *packets, float *resident,
                                               uint64_t *profile) {
    private_group<pack_gate_avx512>(projection, previous, angles, mx, mz, mo, dt_bias,
                                   first, count, lanes, threads, packets, resident, profile);
}

extern "C" void mamba_private_m128_group_avx512_values(
    const uint16_t *projection, const uint16_t *previous, const float *angles,
    const float *mx, const float *mz, const float *mo, const float *dt_bias,
    int first, int count, int lanes, int threads, uint16_t *packets, float *resident,
    uint64_t *profile) {
    private_group<pack_gate_avx512, pack_values_avx512>(projection, previous, angles, mx, mz, mo, dt_bias,
                                                       first, count, lanes, threads, packets, resident, profile);
}

extern "C" void mamba_private_m128_group_avx512_selective(
    const uint16_t *projection, const uint16_t *previous, const float *angles,
    const float *mx, const float *mz, const float *mo, const float *dt_bias,
    int first, int count, int lanes, int threads, uint16_t *packets, float *resident,
    uint64_t *profile, const float *selective, int selective_stride) {
    private_group<pack_gate_avx512, pack_values_avx512, true>(
        projection, previous, angles, mx, mz, mo, dt_bias, first, count, lanes, threads, packets, resident,
        profile, selective, selective_stride);
}

extern "C" void mamba_private_m128_group_avx512_resume(
    const uint16_t *projection, const uint16_t *previous, const float *angles,
    const float *mx, const float *mz, const float *mo, const float *dt_bias,
    int first, int count, int lanes, int threads, uint16_t *packets, float *resident,
    uint64_t *profile, const float *selective, int selective_stride, const uint16_t *previous_values) {
    private_group<pack_gate_avx512, pack_values_avx512, true>(
        projection, previous, angles, mx, mz, mo, dt_bias, first, count, lanes, threads, packets, resident,
        profile, selective, selective_stride, previous_values);
}
#endif
