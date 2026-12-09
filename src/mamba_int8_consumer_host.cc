// Reconstruct the Olala Wi tensor directly from its blocked output BO.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <type_traits>

namespace {
constexpr int tokens = 512;
constexpr int channels = 7680;
constexpr int columns = 8;
constexpr int rows = 4;
constexpr int tile = 64;
constexpr int block = 8;

inline __m128i to_bf16(__m256 values) {
    const auto bits = _mm256_castps_si256(values);
    const auto ties = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const auto rounded = _mm256_add_epi32(_mm256_add_epi32(bits, ties), _mm256_set1_epi32(0x7fff));
    const auto words = _mm256_srli_epi32(rounded, 16);
    return _mm_packus_epi32(_mm256_castsi256_si128(words), _mm256_extracti128_si256(words, 1));
}

template<typename Word>
inline void write_row(const Word *source, const float *row_scale, __m256 weight_scale,
                      uint16_t *destination) {
    __m256i extended;
    if constexpr (sizeof(Word) == 1) {
        const auto codes = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(source));
        extended = _mm256_cvtepi8_epi32(codes);
    } else {
        const auto codes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(source));
        extended = _mm256_cvtepi16_epi32(codes);
    }
    const auto values = _mm256_cvtepi32_ps(extended);
    const auto scaled = _mm256_mul_ps(_mm256_mul_ps(values, weight_scale), _mm256_broadcast_ss(row_scale));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(destination), to_bf16(scaled));
}

template<typename Word>
void unpack(const Word *source, const float *scale_a, const float *scale_b,
            uint16_t *output, int shift, int joins) {
    const int rows_per_join = rows / joins;
    const auto exponent = _mm256_set1_ps(std::ldexp(1.0f, shift));
    for (int col = 0; col < columns; ++col) {
        for (int join = 0; join < joins; ++join) {
            for (int group_n = 0; group_n < channels / (columns * tile); ++group_n) {
                const int first_channel = (group_n * columns + col) * tile;
                __m256 weights[tile / block];
                if constexpr (std::is_signed_v<Word>) {
                    for (int lane = 0; lane < tile / block; ++lane) {
                        weights[lane] = _mm256_mul_ps(_mm256_loadu_ps(scale_b + first_channel + lane * block),
                                                      exponent);
                    }
                }
                for (int group_m = 0; group_m < tokens / (rows * tile); ++group_m) {
                    for (int row = 0; row < rows_per_join; ++row) {
                        const int first_token = (group_m * rows + join * rows_per_join + row) * tile;
                        for (int block_m = 0; block_m < tile; block_m += block) {
                            for (int block_n = 0; block_n < tile; block_n += block) {
                                for (int i = 0; i < block; ++i) {
                                    const int token = first_token + block_m + i;
                                    auto *destination = output + token * channels + first_channel + block_n;
                                    if constexpr (std::is_signed_v<Word>) {
                                        write_row(source, scale_a + token, weights[block_n / block], destination);
                                    } else {
                                        std::memcpy(destination, source, block * sizeof(Word));
                                    }
                                    source += block;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
}

extern "C" int olala_int8_consumer_unpack(const void *packed, const float *scale_a, const float *scale_b,
                                         uint16_t *output, int output_bits, int shift, int joins) {
    if (!packed || !output || (joins != 1 && joins != 2) || shift < 0 || shift > 31) {
        return 1;
    }
    if (output_bits == 0) {
        unpack(static_cast<const uint16_t *>(packed), scale_a, scale_b, output, 0, joins);
    } else if (!scale_a || !scale_b) {
        return 1;
    } else if (output_bits == 16) {
        unpack(static_cast<const int16_t *>(packed), scale_a, scale_b, output, shift, joins);
    } else if (output_bits == 8) {
        unpack(static_cast<const int8_t *>(packed), scale_a, scale_b, output, shift, joins);
    } else {
        return 1;
    }
    return 0;
}
