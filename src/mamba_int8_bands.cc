#include <aie_api/aie.hpp>

namespace {
constexpr unsigned lanes = 64;
constexpr unsigned step_bytes = 2 * lanes;
constexpr unsigned half_bytes = 16 * step_bytes;
constexpr unsigned next_row = 8 * lanes;
constexpr unsigned output_shift = 8;
using Matrix = aie::mmul<8, 8, 8, int8, int8>;

template <bool initialize>
inline Matrix load_partial(const int32 *storage) {
    if constexpr (initialize) {
        return Matrix();
    } else {
        return Matrix(aie::load_v<lanes>(storage));
    }
}

template <unsigned steps, bool initialize, bool finish>
inline void accumulate_band(const int8 *__restrict a, const int8 *__restrict b,
                            const int32 *partials, int32 *updated, int16 *output) {
    Matrix c00 = load_partial<initialize>(partials);
    Matrix c01 = load_partial<initialize>(partials + lanes);
    Matrix c10 = load_partial<initialize>(partials + next_row);
    Matrix c11 = load_partial<initialize>(partials + next_row + lanes);
    const int8 *a_second = a + lanes;
#ifndef BAND_SHARED_B_CURSOR
    const int8 *b_second = b + lanes;
#endif

#pragma clang loop unroll_count(4)
    for (unsigned k = 0; k < steps; ++k) {
        const auto a0 = aie::load_v<lanes>(a);
        const auto a1 = aie::load_v<lanes>(a_second);
        const auto b0 = aie::load_v<lanes>(b);
#ifdef BAND_SHARED_B_CURSOR
        const auto b1 = aie::load_v<lanes>(b + lanes);
#else
        const auto b1 = aie::load_v<lanes>(b_second);
#endif
        a += step_bytes;
        a_second += step_bytes;
        b += step_bytes;
#ifndef BAND_SHARED_B_CURSOR
        b_second += step_bytes;
#endif
        c00.mac(a0, b0);
        c01.mac(a0, b1);
        c10.mac(a1, b0);
        c11.mac(a1, b1);
    }

    if constexpr (finish) {
        aie::set_rounding(aie::rounding_mode::conv_even);
        aie::set_saturation(aie::saturation_mode::saturate);
        aie::store_v(output, c00.to_vector<int16>(output_shift));
        aie::store_v(output + lanes, c01.to_vector<int16>(output_shift));
        aie::store_v(output + next_row, c10.to_vector<int16>(output_shift));
        aie::store_v(output + next_row + lanes, c11.to_vector<int16>(output_shift));
    } else {
        aie::store_v(updated, c00.to_vector<int32>());
        aie::store_v(updated + lanes, c01.to_vector<int32>());
        aie::store_v(updated + next_row, c10.to_vector<int32>());
        aie::store_v(updated + next_row + lanes, c11.to_vector<int32>());
    }
}
}

#if defined(BAND_INIT2)
extern "C" void mamba_int8_band_init2(const int8 *__restrict a, const int8 *__restrict b,
                                     int32 *__restrict c, int32 offset) {
    accumulate_band<32, true, false>(a, b, c + offset, c + offset, nullptr);
}
#elif defined(BAND_UPDATE2)
extern "C" void mamba_int8_band_update2(const int8 *__restrict a, const int8 *__restrict b,
                                       int32 *__restrict c, int32 offset) {
    accumulate_band<32, false, false>(a, b, c + offset, c + offset, nullptr);
}
#elif defined(BAND_FINAL2)
extern "C" void mamba_int8_band_final2(const int8 *__restrict a, const int8 *__restrict b,
                                      const int32 *__restrict c, int16 *__restrict output, int32 offset) {
    accumulate_band<32, false, true>(a, b, c + offset, nullptr, output + offset);
}
#elif defined(BAND_INIT1)
extern "C" void mamba_int8_band_init1(const int8 *__restrict a, const int8 *__restrict b,
                                     int32 *__restrict c, int32 offset, int32 half) {
    accumulate_band<16, true, false>(a + half * half_bytes, b + half * half_bytes,
                                     c + offset, c + offset, nullptr);
}
#elif defined(BAND_UPDATE1)
extern "C" void mamba_int8_band_update1(const int8 *__restrict a, const int8 *__restrict b,
                                       int32 *__restrict c, int32 offset, int32 half) {
    accumulate_band<16, false, false>(a + half * half_bytes, b + half * half_bytes,
                                      c + offset, c + offset, nullptr);
}
#elif defined(BAND_FINISH)
extern "C" void mamba_int8_band_finish(const int32 *__restrict c, int16 *__restrict output, int32 offset) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    aie::set_saturation(aie::saturation_mode::saturate);
    c += offset;
    output += offset;
    const auto drain = [&](unsigned block) {
        const auto acc = aie::from_vector<acc32>(aie::load_v<lanes>(c + block));
        aie::store_v(output + block, acc.to_vector<int16>(output_shift));
    };
    drain(0);
    drain(lanes);
    drain(next_row);
    drain(next_row + lanes);
}
#endif
