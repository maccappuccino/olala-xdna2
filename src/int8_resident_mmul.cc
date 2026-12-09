#include <aie_api/aie.hpp>

#ifndef RESIDENT_PASSES
#define RESIDENT_PASSES 8192
#endif

// Four independent 8x8 accumulators keep partial sums in registers and reuse
// each operand panel twice. Each 64-wide K panel stays in tile-local SRAM.
extern "C" void int8_resident_mmul(const int8 *__restrict a, const int8 *__restrict b,
                                   int32 *__restrict c) {
    using Matrix = aie::mmul<8, 8, 8, int8, int8>;
    Matrix c00, c01, c10, c11;
    const auto zero = aie::zeros<int8, 64>();
    c00.mul(zero, zero);
    c01.mul(zero, zero);
    c10.mul(zero, zero);
    c11.mul(zero, zero);
    for (unsigned pass = 0; pass < RESIDENT_PASSES; ++pass) {
        for (unsigned k = 0; k < 8; ++k) {
            const auto a0 = aie::load_v<64>(a + k * 128);
            const auto a1 = aie::load_v<64>(a + k * 128 + 64);
            const auto b0 = aie::load_v<64>(b + k * 128);
            const auto b1 = aie::load_v<64>(b + k * 128 + 64);
            c00.mac(a0, b0);
            c01.mac(a0, b1);
            c10.mac(a1, b0);
            c11.mac(a1, b1);
        }
    }
    aie::store_v(c, c00.to_vector<int32>());
    aie::store_v(c + 64, c01.to_vector<int32>());
    aie::store_v(c + 128, c10.to_vector<int32>());
    aie::store_v(c + 192, c11.to_vector<int32>());
}
