// M8 uses the same AIE2P MMUL layout as the Olala Wi INT8 projection.
#include <aie_api/aie.hpp>
#include <cstdint>

namespace {
constexpr unsigned width = 1536;
constexpr unsigned tile = 8;
constexpr unsigned block = 64;
constexpr unsigned group = 128;
constexpr unsigned blocks_in_group = group / tile;
constexpr unsigned payload = width * tile;
constexpr unsigned activation_stride = payload + width / group * tile * sizeof(float);
constexpr unsigned scratch_stride = group * tile;
constexpr unsigned scale_cache_stride = width / group * block;
using Matrix = aie::mmul<8, 8, 8, int8, int8>;

inline aie::vector<float, 32> rows4(const float *scales) {
    return aie::concat(aie::broadcast<float,8>(scales[0]), aie::broadcast<float,8>(scales[1]),
                       aie::broadcast<float,8>(scales[2]), aie::broadcast<float,8>(scales[3]));
}

inline aie::vector<float, 64> rows8(const float *scales) {
    return aie::concat(rows4(scales), rows4(scales + 4));
}

inline aie::vector<float, 64> cols8(const float *scales) {
    const auto eight = aie::load_v<8>(scales);
    const auto half = aie::concat(eight, eight, eight, eight);
    return aie::concat(half, half);
}

inline float from_bits(std::uint32_t bits) {
    float result;
    __builtin_memcpy(&result, &bits, sizeof(result));
    return result;
}

inline float group_scale(float peak, float &reciprocal) {
    // Smallest power of two covering the measured positive peak in 127 codes.
    // The chosen scale depends on the token and its current 128 channels.
    if (peak == 0) {
        reciprocal = 1.0f;
        return 1.0f;
    }
    std::uint32_t bits;
    __builtin_memcpy(&bits, &peak, sizeof(bits));
    unsigned exponent = (bits >> 23) & 255;
    exponent = exponent > 6 ? exponent - 6 : 1;
    float scale = from_bits(exponent << 23);
    if (peak > 127.0f * scale) {
        ++exponent;
        scale = from_bits(exponent << 23);
    }
    reciprocal = from_bits((254 - exponent) << 23);
    return scale;
}

template<unsigned K>
inline aie::vector<int32, 64> dot(const int8 *__restrict a, const int8 *__restrict b) {
    Matrix sum;
    for (unsigned k = 0; k < K / tile; ++k) {
        sum.mac(aie::load_v<64>(a + k * block), aie::load_v<64>(b + k * block));
    }
    return sum.to_vector<int32>();
}

}

#if defined(SHARED_INT8_UP) || defined(SHARED_INT8_UP_M16)
static inline void up_block(const int8 *__restrict a, const int8 *__restrict b,
                            float *__restrict scratch, const std::int32_t *position) {
    const auto *sa = reinterpret_cast<const float *>(a + payload);
    const auto *sb = reinterpret_cast<const float *>(b + payload);
    const auto raw = aie::to_float(dot<width>(a, b), 0);
    const auto weighted = aie::mul(raw, cols8(sb)).to_vector<float>();
    const auto projected = aie::mul(weighted, rows8(sa)).to_vector<float>();
    const auto positive = aie::max(projected, aie::zeros<float, 64>());
    aie::store_v(scratch + *position * block, aie::mul(positive, positive).to_vector<float>());
}

#if defined(SHARED_INT8_UP_M16)
extern "C" void shared_int8_up_m16(const int8 *__restrict a, const int8 *__restrict b,
                                  float *__restrict scratch, const std::int32_t *position, int lane) {
    up_block(a + lane * activation_stride, b, scratch + lane * scratch_stride, position);
}
#else
extern "C" void shared_int8_up(const int8 *__restrict a, const int8 *__restrict b,
                               float *__restrict scratch, const std::int32_t *position) {
    up_block(a, b, scratch, position);
}
#endif

#elif defined(SHARED_INT8_RESET)
extern "C" void shared_int8_reset(std::int32_t *position) {
    *position = 0;
}

#elif defined(SHARED_INT8_ADVANCE)
extern "C" void shared_int8_advance(std::int32_t *position) {
    ++*position;
}

#elif defined(SHARED_INT8_QUANTIZE) || defined(SHARED_INT8_QUANTIZE_M16)
static inline void quantize_block(const float *__restrict scratch,
                                  int8 *__restrict intermediate, unsigned position) {
    auto *scales = reinterpret_cast<float *>(intermediate + payload);
    float reciprocal[tile];
    for (unsigned token = 0; token < tile; ++token) {
        float peak = 0;
        for (unsigned panel = 0; panel < blocks_in_group; ++panel) {
            const auto part = aie::load_v<8>(scratch + panel * block + token * tile);
            const auto value = aie::reduce_max(part);
            peak = value > peak ? value : peak;
        }
        scales[position * tile + token] = group_scale(peak, reciprocal[token]);
    }
    const auto inverse = rows8(reciprocal);
    for (unsigned panel = 0; panel < blocks_in_group; ++panel) {
        const auto values = aie::load_v<64>(scratch + panel * block);
        const auto scaled = aie::mul(values, inverse).to_vector<float>();
        aie::store_v(intermediate + position * group * tile + panel * block,
                     aie::to_fixed<int8>(scaled));
    }
}

#if defined(SHARED_INT8_QUANTIZE_M16)
extern "C" void shared_int8_quantize_m16(float *__restrict scratch,
                                         int8 *__restrict hidden, std::int32_t *position) {
    const unsigned group_index = *position;
    quantize_block(scratch, hidden, group_index);
    quantize_block(scratch + scratch_stride, hidden + activation_stride, group_index);
#ifdef SHARED_INT8_CACHE_SCALES
    // Both ReLU scratch panels precede the expanded per-token scale cache.
    auto *cached = scratch + 2 * scratch_stride + group_index * block;
    const auto *sa = reinterpret_cast<const float *>(hidden + payload) + group_index * tile;
    const auto *sb = reinterpret_cast<const float *>(hidden + activation_stride + payload) + group_index * tile;
    aie::store_v(cached, rows8(sa));
    aie::store_v(cached + scale_cache_stride, rows8(sb));
#endif
    ++*position;
}
#else
extern "C" void shared_int8_quantize(const float *__restrict scratch,
                                     int8 *__restrict intermediate, std::int32_t *position) {
    quantize_block(scratch, intermediate, *position);
    ++*position;
}
#endif

#elif defined(SHARED_INT8_DOWN) || defined(SHARED_INT8_DOWN_M16)
static inline void down_block(const int8 *__restrict intermediate,
                              const int8 *__restrict weights, float *__restrict output
#ifdef SHARED_INT8_CACHE_SCALES
                              , const float *__restrict scales
#endif
                              ) {
#ifndef SHARED_INT8_CACHE_SCALES
    const auto *scales = reinterpret_cast<const float *>(intermediate + payload);
#endif
    auto sum = aie::zeros<accfloat, 64>();
    for (unsigned k = 0; k < width / group; ++k) {
        const auto *activation = intermediate + k * group * tile;
        const auto *weight = weights + k * group * tile;
        const auto values = aie::to_float(dot<group>(activation, weight), 0);
#ifdef SHARED_INT8_CACHE_SCALES
        const auto expanded = aie::load_v<block>(scales + k * block);
#else
        const auto expanded = rows8(scales + k * tile);
#endif
        sum = aie::mac(sum, values, expanded);
    }
    const auto *sb = reinterpret_cast<const float *>(weights + payload);
    const auto scaled = aie::mul(sum.to_vector<float>(), cols8(sb)).to_vector<float>();
    aie::store_v(output, scaled);
}

#if defined(SHARED_INT8_DOWN_M16)
extern "C" void shared_int8_down_m16(const int8 *__restrict hidden,
                                     const int8 *__restrict weights, float *__restrict output, int lane
#ifdef SHARED_INT8_CACHE_SCALES
                                     , const float *__restrict scratch
#endif
                                     ) {
#ifdef SHARED_INT8_CACHE_SCALES
    const auto *scales = scratch + 2 * scratch_stride + lane * scale_cache_stride;
    down_block(hidden + lane * activation_stride, weights, output + lane * block, scales);
#else
    down_block(hidden + lane * activation_stride, weights, output + lane * block);
#endif
}
#else
extern "C" void shared_int8_down(const int8 *__restrict intermediate,
                                 const int8 *__restrict weights, float *__restrict output) {
    down_block(intermediate, weights, output);
}
#endif
#endif
