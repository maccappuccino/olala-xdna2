// Pack the four B/C waves from one projection column into eight-token panels.
#include <aie_api/aie.hpp>

namespace {
constexpr unsigned rms_width = 128;
constexpr unsigned rms_steps = 8;
constexpr unsigned rms_lanes = 32;
using RmsVector = aie::vector<float, rms_lanes>;

static inline RmsVector widen_rms(const bfloat16 *in) {
    return aie::accum<accfloat, rms_lanes>(aie::load_v<rms_lanes>(in)).to_vector<float>();
}

static inline float rms_factor(const bfloat16 *in) {
    auto square = aie::mul(widen_rms(in), widen_rms(in));
    for (unsigned i = rms_lanes; i < rms_width; i += rms_lanes) {
        const auto value = widen_rms(in + i);
        square = aie::mac(square, value, value);
    }
    return aie::invsqrt(aie::reduce_add(square.to_vector<float>()) / rms_width + 1.0e-6f);
}
}

// Copy helpers for the four-wave MemTile relay graph.  Sizes are BF16 words.
#ifdef ENABLE_COPY_4096
extern "C" void mamba_bc_copy_4096(const bfloat16 *__restrict input,
                                    bfloat16 *__restrict output) {
    for (unsigned i = 0; i < 4096; i += 32)
        aie::store_v(output + i, aie::load_v<32>(input + i));
}

#endif

#ifdef ENABLE_COPY_8192
extern "C" void mamba_bc_copy_8192(const bfloat16 *__restrict input,
                                    bfloat16 *__restrict output) {
    for (unsigned i = 0; i < 8192; i += 32)
        aie::store_v(output + i, aie::load_v<32>(input + i));
}

// Each wave is a row-major 64x64 BF16 fragment.  The four inputs are ordered
// rankA-low, rankB-low, rankA-high, rankB-high.  Select eight consecutive rows
// and join each rank's low/high 64-channel halves into contiguous 128-vectors.
#endif

#ifdef ENABLE_PACK_8X128
extern "C" void mamba_bc_pack_8x128(const bfloat16 *__restrict rank_a_low,
                                    const bfloat16 *__restrict rank_b_low,
                                    const bfloat16 *__restrict rank_a_high,
                                    const bfloat16 *__restrict rank_b_high,
                                    bfloat16 *__restrict output,
                                    unsigned row_offset, unsigned block) {
    for (unsigned token = 0; token < 8; ++token) {
        const unsigned row = row_offset + token;
        const bfloat16 *sources[4] = {
            rank_a_low + row * 64, rank_b_low + row * 64,
            rank_a_high + row * 64, rank_b_high + row * 64};
        for (unsigned rank = 0; rank < 2; ++rank) {
            auto *destination = output + (block * 16 + rank * 8 + token) * 128;
            aie::store_v(destination, aie::load_v<32>(sources[rank]));
            aie::store_v(destination + 32, aie::load_v<32>(sources[rank] + 32));
            aie::store_v(destination + 64, aie::load_v<32>(sources[rank + 2]));
            aie::store_v(destination + 96, aie::load_v<32>(sources[rank + 2] + 32));
        }
    }
}
#endif

#ifdef ENABLE_PACK_RMS
extern "C" void mamba_bc_pack_8x128_rms(const bfloat16 *__restrict rank_a_low,
                                         const bfloat16 *__restrict rank_b_low,
                                         const bfloat16 *__restrict rank_a_high,
                                         const bfloat16 *__restrict rank_b_high,
                                         bfloat16 *__restrict output,
                                         unsigned row_offset, unsigned block) {
    auto *factors = reinterpret_cast<float *>(output + block * 2080 + 2048);
    for (unsigned token = 0; token < rms_steps; ++token) {
        const unsigned row = row_offset + token;
        const bfloat16 *sources[4] = {
            rank_a_low + row * 64, rank_b_low + row * 64,
            rank_a_high + row * 64, rank_b_high + row * 64};
        for (unsigned rank = 0; rank < 2; ++rank) {
            auto *destination = output + block * 2080 + (rank * 8 + token) * rms_width;
            const auto *low = sources[rank];
            const auto *high = sources[rank + 2];
            aie::store_v(destination, aie::load_v<32>(low));
            aie::store_v(destination + 32, aie::load_v<32>(low + 32));
            aie::store_v(destination + 64, aie::load_v<32>(high));
            aie::store_v(destination + 96, aie::load_v<32>(high + 32));
            factors[rank * rms_steps + token] = rms_factor(destination);
        }
    }
}
#endif

#ifdef ENABLE_UNPACK_PAIR
extern "C" void mamba_bc_unpack_pair(const bfloat16 *__restrict input,
                                      bfloat16 *__restrict output, unsigned block) {
    for (unsigned column = 0; column < 4; ++column) {
        const auto *source = input + (column * 2 + block) * 2048;
        auto *destination = output + column * 2048;
        for (unsigned i = 0; i < 2048; i += 32)
            aie::store_v(destination + i, aie::load_v<32>(source + i));
    }
}
#endif

#ifdef ENABLE_UNPACK_PAIR_RMS
extern "C" void mamba_bc_unpack_pair_rms(const bfloat16 *__restrict input,
                                           bfloat16 *__restrict output, unsigned block) {
#ifdef TRACE_COPY
    event0();
#endif
    for (unsigned column = 0; column < 4; ++column) {
        const auto *source = input + (column * 2 + block) * 2080;
        auto *destination = output + column * 2080;
        for (unsigned i = 0; i < 2080; i += 32)
            aie::store_v(destination + i, aie::load_v<32>(source + i));
    }
#ifdef TRACE_COPY
    event1();
#endif
}
#endif

#ifdef ENABLE_COPY_8320
extern "C" void mamba_bc_copy_8320(const bfloat16 *__restrict input,
                                    bfloat16 *__restrict output) {
#ifdef TRACE_COPY
    event0();
#endif
    for (unsigned i = 0; i < 8320; i += 32)
        aie::store_v(output + i, aie::load_v<32>(input + i));
#ifdef TRACE_COPY
    event1();
#endif
}
#endif
