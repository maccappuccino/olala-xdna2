// Experimental host producer for the contiguous BF16 and paired EBS8 A layouts.
// EBS8 RNE and exponent carry match scripts/pack-bfp16-a.py and the public
// FastFlowLM Gemma3/dequant_mm_bfp16_glu host encoder at f2122e3.
// The FP32 input contract for this experimental producer is finite activations.
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace {

constexpr size_t token_tile = 64;
constexpr size_t width = 1536;
constexpr size_t k_block = 8;
constexpr size_t lanes = 8;

struct Layout {
    size_t units;
    size_t half;
    size_t joins;
    size_t chunk;
    size_t k_tile;
    size_t ct_k;
};

bool valid(size_t rows, const Layout &l) {
    return l.units && l.half && l.joins && l.chunk && l.k_tile && l.ct_k &&
           width % l.k_tile == 0 && l.k_tile % l.ct_k == 0 && l.ct_k % k_block == 0 &&
           rows % token_tile == 0 && rows / token_tile / l.joins / l.half / l.chunk == l.units &&
           rows / token_tile == l.units * l.half * l.joins * l.chunk;
}

size_t row_index(const Layout &l, size_t join, size_t half, size_t unit, size_t tile, size_t lane) {
    const auto slab = ((join * l.units + unit) * l.chunk + tile / lanes) * l.half + half;
    return slab * token_tile + tile % lanes * lanes + lane;
}

__attribute__((target("avx2")))
__m256i bf16_bits(const float *src) {
    const auto bits = _mm256_castps_si256(_mm256_loadu_ps(src));
    const auto odd = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    return _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(bits, odd), _mm256_set1_epi32(0x7fff)), 16);
}

__attribute__((target("avx2")))
__m256i bf16_bits(const uint16_t *src) {
    return _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src)));
}

__attribute__((target("avx2")))
__m256i rounded_magnitude(__m256i sig, __m256i exp, int shared) {
    const auto shift = _mm256_min_epi32(_mm256_set1_epi32(9),
        _mm256_sub_epi32(_mm256_set1_epi32(shared + 1), exp));
    const auto one = _mm256_set1_epi32(1);
    const auto half = _mm256_sllv_epi32(one, _mm256_sub_epi32(shift, one));
    const auto odd = _mm256_and_si256(_mm256_srlv_epi32(sig, shift), one);
    return _mm256_srlv_epi32(_mm256_add_epi32(sig, _mm256_add_epi32(_mm256_sub_epi32(half, one), odd)), shift);
}

__attribute__((target("avx2")))
bool block_ebs8(__m256i bits, uint8_t *dst) {
    const auto exp = _mm256_and_si256(_mm256_srli_epi32(bits, 7), _mm256_set1_epi32(255));
    auto max_exp = _mm_max_epi32(_mm256_castsi256_si128(exp), _mm256_extracti128_si256(exp, 1));
    max_exp = _mm_max_epi32(max_exp, _mm_shuffle_epi32(max_exp, _MM_SHUFFLE(1, 0, 3, 2)));
    max_exp = _mm_max_epi32(max_exp, _mm_shuffle_epi32(max_exp, _MM_SHUFFLE(2, 3, 0, 1)));
    int shared = _mm_cvtsi128_si32(max_exp);
    if (shared == 255) {
        return false;
    }

    const auto normal = _mm256_cmpgt_epi32(exp, _mm256_setzero_si256());
    const auto sig = _mm256_or_si256(_mm256_and_si256(bits, _mm256_set1_epi32(127)),
                                     _mm256_and_si256(normal, _mm256_set1_epi32(128)));
    const auto sign = _mm256_srai_epi32(_mm256_slli_epi32(bits, 16), 31);
    const auto effective = _mm256_max_epi32(exp, _mm256_set1_epi32(1));
    auto magnitude = shared == 0 ? sig : rounded_magnitude(sig, effective, shared);
    const auto positive = _mm256_andnot_si256(sign, magnitude);
    if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(positive, _mm256_set1_epi32(127)))) {
        if (++shared == 255) {
            return false;
        }
        magnitude = rounded_magnitude(sig, effective, shared);
    }
    const auto signed_mantissa = _mm256_sub_epi32(_mm256_xor_si256(magnitude, sign), sign);
    const auto words = _mm_packs_epi32(_mm256_castsi256_si128(signed_mantissa),
                                       _mm256_extracti128_si256(signed_mantissa, 1));
    const auto bytes = _mm_packs_epi16(words, words);
    dst[0] = static_cast<uint8_t>(shared);
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst + 1), bytes);
    return true;
}

template <bool EBS8, typename Source, typename Destination>
__attribute__((target("avx2")))
int convert(const Source *src, Destination *dst, const Layout &l) {
    for (size_t join = 0; join < l.joins; ++join) {
        for (size_t half = 0; half < l.half; ++half) {
            for (size_t unit = 0; unit < l.units; ++unit) {
                for (size_t k_panel = 0; k_panel < width; k_panel += l.ct_k) {
                    const size_t pair_size = EBS8 ? 2 : 1;
                    for (size_t tile = 0; tile < l.chunk * lanes; tile += pair_size) {
                        const Source *row[2][lanes];
                        for (size_t side = 0; side < pair_size; ++side) {
                            for (size_t lane = 0; lane < lanes; ++lane) {
                                row[side][lane] = src + row_index(l, join, half, unit, tile + side, lane) * width + k_panel;
                            }
                        }
                        for (size_t k = 0; k < l.ct_k; k += k_block) {
                            for (size_t side = 0; side < pair_size; ++side) {
                                for (const auto *lane : row[side]) {
                                    if constexpr (EBS8) {
                                        if (!block_ebs8(bf16_bits(lane + k), dst)) {
                                            return -1;
                                        }
                                        dst += 9;
                                    } else {
                                        const auto words = bf16_bits(lane + k);
                                        const auto packed = _mm_packus_epi32(_mm256_castsi256_si128(words),
                                                                            _mm256_extracti128_si256(words, 1));
                                        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst), packed);
                                        dst += k_block;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}

} // namespace

extern "C" int olala_pack_a(const void *src, void *dst, size_t rows, size_t joins, size_t half,
                            size_t chunk, size_t k_tile, size_t ct_k, int fp32, int ebs8) {
    if (!src || !dst || !joins || !half || !chunk || rows / token_tile / joins / half / chunk == 0) {
        return -2;
    }
    const Layout layout{rows / token_tile / joins / half / chunk, half, joins, chunk, k_tile, ct_k};
    if (!valid(rows, layout) || !__builtin_cpu_supports("avx2")) {
        return -2;
    }
    if (fp32) {
        auto *source = static_cast<const float *>(src);
        return ebs8 ? convert<true>(source, static_cast<uint8_t *>(dst), layout)
                    : convert<false>(source, static_cast<uint16_t *>(dst), layout);
    }
    auto *source = static_cast<const uint16_t *>(src);
    return ebs8 ? convert<true>(source, static_cast<uint8_t *>(dst), layout)
                : convert<false>(source, static_cast<uint16_t *>(dst), layout);
}
