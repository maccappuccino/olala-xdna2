#include <aie_api/aie.hpp>

namespace {
constexpr unsigned tile = 64;
constexpr unsigned lanes = 16;
}

#if defined(FLOOR_TOUCH)
extern "C" void floor_touch(const int8 *a, const int8 *b, int32 *tag) {
    *tag += static_cast<int32>(a[0]) + static_cast<int32>(b[0]);
}
#elif defined(FLOOR_CLEAR)
extern "C" void floor_clear(int32 *tag) { *tag = 0; }
#elif defined(FLOOR_SEND)
extern "C" void floor_send(const int32 *tag) {
    const auto value = aie::broadcast<int32, lanes>(*tag);
#ifdef FLOOR_COMPACT
    put_mcd(static_cast<v16int32>(value));
#else
    for (unsigned i = 0; i < tile * tile / lanes; ++i) {
        put_mcd(static_cast<v16int32>(value));
    }
#endif
}
#elif defined(FLOOR_RECEIVE)
extern "C" void floor_receive(const int32 *tag, int32 *out) {
    const auto local = aie::broadcast<int32, lanes>(*tag);
#ifdef FLOOR_COMPACT
    const auto combined = aie::add(local, aie::vector<int32, lanes>(get_scd_v16int32()));
#endif
    for (unsigned i = 0; i < tile * tile; i += lanes) {
#ifdef FLOOR_COMPACT
        aie::store_v(out + i, combined);
#else
        const aie::vector<int32, lanes> remote(get_scd_v16int32());
        aie::store_v(out + i, aie::add(local, remote));
#endif
    }
}
#elif defined(FLOOR_FINISH)
extern "C" void floor_finish(const int8 *__restrict a, const int8 *__restrict b,
                             const int32 *__restrict tag, bfloat16 *__restrict out) {
    constexpr unsigned panel_k = 96;
    const auto *sa = reinterpret_cast<const float *>(a + tile * panel_k);
    const auto *sb = reinterpret_cast<const float *>(b + tile * panel_k);
    const auto local = aie::broadcast<int32, lanes>(*tag);
    aie::set_rounding(aie::rounding_mode::conv_even);
    for (unsigned m = 0; m < tile / 8; ++m) {
        for (unsigned n = 0; n < tile / 8; ++n) {
            const auto weights = aie::load_v<8>(sb + n * 8);
            for (unsigned i = 0; i < 8; i += 2) {
                const auto sums = aie::add(local, aie::vector<int32, lanes>(get_scd_v16int32()));
                const auto first = aie::mul(aie::to_float(sums.extract<8>(0), 0), weights).to_vector<float>();
                const auto second = aie::mul(aie::to_float(sums.extract<8>(1), 0), weights).to_vector<float>();
                const unsigned offset = (m * 8 + i) * tile + n * 8;
                aie::store_v(out + offset, aie::mul(first, sa[m * 8 + i]).to_vector<bfloat16>());
                aie::store_v(out + offset + tile, aie::mul(second, sa[m * 8 + i + 1]).to_vector<bfloat16>());
            }
        }
    }
}
#endif
