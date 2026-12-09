#include <aie_api/aie.hpp>

namespace {
#ifndef MAMBA_TILE_M
#define MAMBA_TILE_M 64
#endif
constexpr unsigned tile_m = MAMBA_TILE_M;
#ifndef MAMBA_TILE_N
#define MAMBA_TILE_N 64
#endif
constexpr unsigned tile_n = MAMBA_TILE_N;
#ifndef MAMBA_K_PANEL
#define MAMBA_K_PANEL 64
#endif
constexpr unsigned inner = MAMBA_K_PANEL;
#ifndef MAMBA_GROUP_K
#define MAMBA_GROUP_K 1
#endif
constexpr unsigned record_a = tile_m * (inner + sizeof(float));
constexpr unsigned record_b = tile_n * (inner + sizeof(float));
using Matrix = aie::mmul<8, 8, 8, int8, int8>;
}

#if defined(MAMBA_CLEAR)
extern "C" void mamba_int8_clear(int32 *c) {
    for (unsigned i = 0; i < tile_m * tile_n; i += 16) {
        aie::store_v(c + i, aie::zeros<int32, 16>());
    }
}

#elif defined(MAMBA_UPDATE)
static inline Matrix load_accumulator(const int32 *storage) {
#ifdef MAMBA_INIT_PANEL
    (void) storage;
    return Matrix();
#else
    return Matrix(aie::load_v<64>(storage));
#endif
}

#ifdef MAMBA_SEPARATE_K_PAIR
#define MAMBA_EXTRA_PANELS const int8 *__restrict a_next, const int8 *__restrict b_next,
#else
#define MAMBA_EXTRA_PANELS
#endif

#ifdef MAMBA_PAIR_UPDATE
extern "C" void mamba_int8_update_pair(const int8 *__restrict a, const int8 *__restrict a_other,
                                       const int8 *__restrict b, int32 *__restrict c,
                                       int32 *__restrict c_other) {
#elif defined(MAMBA_INIT_PANEL)
extern "C" void mamba_int8_init_panel(const int8 *__restrict a, const int8 *__restrict b,
                                     MAMBA_EXTRA_PANELS int32 *__restrict c) {
#elif defined(MAMBA_FINAL_UPDATE)
extern "C" void mamba_int8_final_update(const int8 *__restrict a, const int8 *__restrict b,
                                         MAMBA_EXTRA_PANELS const int32 *__restrict c,
                                         int16 *__restrict output) {
#else
extern "C" void mamba_int8_update(const int8 *__restrict a, const int8 *__restrict b,
                                    MAMBA_EXTRA_PANELS int32 *__restrict c) {
#endif
#undef MAMBA_EXTRA_PANELS
#ifdef MAMBA_FINAL_UPDATE
    aie::set_rounding(aie::rounding_mode::conv_even);
    aie::set_saturation(aie::saturation_mode::saturate);
#endif
#ifdef MAMBA_TRACE
    event0();
#endif
#ifdef MAMBA_WIDE_MICROTILE
    for (unsigned m = 0; m < tile_m / 8; m += 2) {
        for (unsigned n = 0; n < tile_n / 8; n += 4) {
            auto * c0 = c + (m * (tile_n / 8) + n) * 64;
            auto * c1 = c0 + tile_n * 8;
            Matrix first[4], second[4];
#pragma clang loop unroll(full)
            for (unsigned j = 0; j < 4; ++j) {
                first[j] = load_accumulator(c0 + j * 64);
                second[j] = load_accumulator(c1 + j * 64);
            }
            for (unsigned k = 0; k < inner / 8; ++k) {
                const auto a0 = aie::load_v<64>(a + (k * (tile_m / 8) + m) * 64);
                const auto a1 = aie::load_v<64>(a + (k * (tile_m / 8) + m + 1) * 64);
#pragma clang loop unroll(full)
                for (unsigned j = 0; j < 4; ++j) {
                    const auto weights = aie::load_v<64>(b + (k * (tile_n / 8) + n + j) * 64);
                    first[j].mac(a0, weights);
                    second[j].mac(a1, weights);
                }
            }
#pragma clang loop unroll(full)
            for (unsigned j = 0; j < 4; ++j) {
                aie::store_v(c0 + j * 64, first[j].to_vector<int32>());
                aie::store_v(c1 + j * 64, second[j].to_vector<int32>());
            }
        }
    }
#else
#ifdef MAMBA_PAIR_UPDATE
    constexpr unsigned row_step = 1;
#else
    constexpr unsigned row_step = 2;
#endif
    for (unsigned m = 0; m < tile_m / 8; m += row_step) {
        for (unsigned n = 0; n < tile_n / 8; n += 2) {
            auto *c0 = c + (m * (tile_n / 8) + n) * 64;
#ifdef MAMBA_PAIR_UPDATE
            auto *c1 = c_other + (m * (tile_n / 8) + n) * 64;
#else
            auto *c1 = c0 + tile_n * 8;
#endif
            auto c00 = load_accumulator(c0), c01 = load_accumulator(c0 + 64);
            auto c10 = load_accumulator(c1), c11 = load_accumulator(c1 + 64);
#pragma clang loop unroll(full)
            for (unsigned panel = 0; panel < MAMBA_GROUP_K; ++panel) {
#ifdef MAMBA_SEPARATE_K_PAIR
                static_assert(MAMBA_GROUP_K == 2);
                const auto *a_panel = panel == 0 ? a : a_next;
                const auto *b_panel = panel == 0 ? b : b_next;
#else
                const auto *a_panel = a + panel * record_a;
                const auto *b_panel = b + panel * record_b;
#endif
#ifdef MAMBA_PAIR_UPDATE
                const auto *a_second = a_other + panel * record_a;
#else
                const auto *a_second = a_panel + 64;
#endif
#ifdef MAMBA_CURSOR_K
                const int8 * a_cursor = a_panel + m * 64;
                const int8 * a_second_cursor = a_second + m * 64;
                const int8 * b_cursor = b_panel + n * 64;
#endif
#if defined(MAMBA_BOUNDED_K)
#pragma clang loop unroll_count(MAMBA_BOUNDED_K)
#elif defined(MAMBA_UNROLL_K)
#pragma clang loop unroll(full)
#endif
                for (unsigned k = 0; k < inner / 8; ++k) {
#ifdef MAMBA_CURSOR_K
                    const auto a0 = aie::load_v<64>(a_cursor);
                    const auto a1 = aie::load_v<64>(a_second_cursor);
                    const auto b0 = aie::load_v<64>(b_cursor);
                    const auto b1 = aie::load_v<64>(b_cursor + 64);
                    a_cursor += tile_m * 8;
                    a_second_cursor += tile_m * 8;
                    b_cursor += tile_n * 8;
#else
                    const auto a0 = aie::load_v<64>(a_panel + (k * (tile_m / 8) + m) * 64);
                    const auto a1 = aie::load_v<64>(a_second + (k * (tile_m / 8) + m) * 64);
                    const auto b0 = aie::load_v<64>(b_panel + (k * (tile_n / 8) + n) * 64);
                    const auto b1 = aie::load_v<64>(b_panel + (k * (tile_n / 8) + n + 1) * 64);
#endif
                    c00.mac(a0, b0);
                    c01.mac(a0, b1);
                    c10.mac(a1, b0);
                    c11.mac(a1, b1);
                }
            }
#ifdef MAMBA_FINAL_UPDATE
            auto *out = output + (c0 - c);
            aie::store_v(out, c00.to_vector<int16>(MAMBA_FIXED_SHIFT));
            aie::store_v(out + 64, c01.to_vector<int16>(MAMBA_FIXED_SHIFT));
            aie::store_v(out + tile_n * 8, c10.to_vector<int16>(MAMBA_FIXED_SHIFT));
            aie::store_v(out + tile_n * 8 + 64, c11.to_vector<int16>(MAMBA_FIXED_SHIFT));
#else
            aie::store_v(c0, c00.to_vector<int32>());
            aie::store_v(c0 + 64, c01.to_vector<int32>());
            aie::store_v(c1, c10.to_vector<int32>());
            aie::store_v(c1 + 64, c11.to_vector<int32>());
#endif
        }
    }
#endif
#ifdef MAMBA_TRACE
    event1();
#endif
}

#elif defined(MAMBA_STASH)
extern "C" void mamba_int8_stash(const int8 * a, const int8 * b, float * scales_a, float * scales_b) {
    const auto * sa = reinterpret_cast<const float *>(a + MAMBA_GROUP_K * record_a - tile_m * sizeof(float));
    const auto * sb = reinterpret_cast<const float *>(b + MAMBA_GROUP_K * record_b - tile_n * sizeof(float));
    aie::store_v(scales_a, aie::load_v<32>(sa));
    if constexpr (tile_m == 64) {
        aie::store_v(scales_a + 32, aie::load_v<32>(sa + 32));
    }
    for (unsigned i = 0; i < tile_n; i += 32) {
        aie::store_v(scales_b + i, aie::load_v<32>(sb + i));
    }
}
#elif defined(MAMBA_FINISH) && defined(MAMBA_FIXED_OUTPUT)
#if MAMBA_FIXED_OUTPUT == 8
using OutputCode = int8;
#else
using OutputCode = int16;
#endif

extern "C" void mamba_int8_finish(const int8 *, const int8 *, const int32 *__restrict c,
                                  OutputCode *__restrict output) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    aie::set_saturation(aie::saturation_mode::saturate);
    for (unsigned block = 0; block < tile_m * tile_n; block += 64) {
        const auto acc = aie::from_vector<acc32>(aie::load_v<64>(c + block));
        aie::store_v(output + block, acc.template to_vector<OutputCode>(MAMBA_FIXED_SHIFT));
    }
}

#elif defined(MAMBA_FINISH)
extern "C" void mamba_int8_finish(const int8 *__restrict a, const int8 *__restrict b,
                                   const int32 *__restrict c, bfloat16 *__restrict out) {
#ifdef MAMBA_TRACE
    event0();
#endif
#if defined(MAMBA_EPI_FILL)
#ifndef MAMBA_OUT_COUNT
#define MAMBA_OUT_COUNT (tile_m * tile_n)
#endif
    for (unsigned i = 0; i < MAMBA_OUT_COUNT; i += 32) {
        aie::store_v(out + i, aie::zeros<bfloat16, 32>());
    }
#else
#ifdef MAMBA_EARLY_RELEASE
    const auto *sa = reinterpret_cast<const float *>(a);
    const auto *sb = reinterpret_cast<const float *>(b);
#else
    const auto *sa = reinterpret_cast<const float *>(a + tile_m * inner);
    const auto *sb = reinterpret_cast<const float *>(b + tile_n * inner);
#endif
    aie::set_rounding(aie::rounding_mode::conv_even);
#if defined(MAMBA_EPI_PARTIAL_RMS_VECTOR)
    auto *partial = reinterpret_cast<float *>(out);
    const auto row_scales = [&](unsigned row) {
        return aie::concat(
            aie::broadcast<float, 8>(sa[row]), aie::broadcast<float, 8>(sa[row + 1]),
            aie::broadcast<float, 8>(sa[row + 2]), aie::broadcast<float, 8>(sa[row + 3]));
    };
    for (unsigned m = 0; m < tile_m / 8; ++m) {
        const auto inputs = aie::concat(row_scales(m * 8), row_scales(m * 8 + 4));
        auto squares = aie::zeros<accfloat, 64>();
        for (unsigned n = 0; n < tile_n / 8; ++n) {
            const auto weights = aie::load_v<8>(sb + n * 8);
            const auto group = aie::concat(weights, weights, weights, weights);
            const auto sums = aie::load_v<64>(c + (m * (tile_n / 8) + n) * 64);
            const auto weighted = aie::mul(aie::to_float(sums, 0), aie::concat(group, group)).to_vector<float>();
            const auto rounded = aie::mul(weighted, inputs).to_vector<bfloat16>();
            const auto widened = aie::accum<accfloat, 64>(rounded).to_vector<float>();
            squares = aie::mac(squares, widened, widened);
        }
        const auto rows = squares.to_vector<float>();
        for (unsigned row = 0; row < 8; ++row) {
            partial[m * 8 + row] = aie::reduce_add(rows.extract<8>(row));
        }
    }
#elif defined(MAMBA_EPI_PARTIAL_RMS)
    // Consume every scaled, BF16-rounded output in this tile on AIE.
    // The FP32 sums of squares are partials along N.
    auto *partial = reinterpret_cast<float *>(out);
    for (unsigned row = 0; row < tile_m; ++row) {
        float squares = 0;
        for (unsigned n = 0; n < tile_n / 8; ++n) {
            const auto offset = ((row / 8) * (tile_n / 8) + n) * 64 + (row % 8) * 8;
            const auto sum = aie::to_float(aie::load_v<8>(c + offset), 0);
            const auto weighted = aie::mul(sum, aie::load_v<8>(sb + n * 8)).to_vector<float>();
            const auto rounded = aie::mul(weighted, sa[row]).to_vector<bfloat16>();
            const auto widened = aie::accum<accfloat, 8>(rounded).to_vector<float>();
            squares += aie::reduce_add(aie::mul(widened, widened).to_vector<float>());
        }
        partial[row] = squares;
    }
#elif defined(MAMBA_EPI_SAMPLE)
    // Keep the full accumulator resident and consume one complete block.
    const auto weights = aie::load_v<8>(sb);
    for (unsigned row = 0; row < 8; row += 2) {
        const auto sums = aie::load_v<16>(c + row * 8);
        const auto scale = aie::concat(aie::broadcast<float, 8>(sa[row]),
                                       aie::broadcast<float, 8>(sa[row + 1]));
        const auto scaled = aie::mul(aie::to_float(sums, 0), aie::concat(weights, weights)).to_vector<float>();
        aie::store_v(out + row * 8, aie::mul(scaled, scale).to_vector<bfloat16>());
    }
#else
#if defined(MAMBA_EPI_WIDE) || defined(MAMBA_EPI_HOISTED) || defined(MAMBA_EPI_WIDER)
    const auto row_scales = [&](unsigned row) {
        return aie::concat(
            aie::broadcast<float, 8>(sa[row]),
            aie::broadcast<float, 8>(sa[row + 1]),
            aie::broadcast<float, 8>(sa[row + 2]),
            aie::broadcast<float, 8>(sa[row + 3]));
    };
#endif
    for (unsigned m = 0; m < tile_m / 8; ++m) {
#ifdef MAMBA_EPI_HOISTED
        const aie::vector<float, 32> inputs_by_row[] = {row_scales(m * 8), row_scales(m * 8 + 4)};
#endif
        for (unsigned n = 0; n < tile_n / 8; ++n) {
            const auto weights = aie::load_v<8>(sb + n * 8);
#ifdef MAMBA_EPI_WIDER
            const auto group = aie::concat(weights, weights, weights, weights);
            const auto duplicated = aie::concat(group, group);
            const auto inputs = aie::concat(row_scales(m * 8), row_scales(m * 8 + 4));
            const unsigned block = (m * (tile_n / 8) + n) * 64;
            const auto sums = aie::load_v<64>(c + block);
            const auto scaled = aie::mul(aie::to_float(sums, 0), duplicated).to_vector<float>();
            aie::store_v(out + block, aie::mul(scaled, inputs).to_vector<bfloat16>());
#elif defined(MAMBA_EPI_WIDE) || defined(MAMBA_EPI_HOISTED)
            const auto duplicated = aie::concat(weights, weights, weights, weights);
            const unsigned block = (m * (tile_n / 8) + n) * 64;
            for (unsigned i = 0; i < 8; i += 4) {
                const auto sums = aie::load_v<32>(c + block + i * 8);
#ifdef MAMBA_EPI_HOISTED
                const auto inputs = inputs_by_row[i / 4];
#else
                const auto inputs = row_scales(m * 8 + i);
#endif
                const auto scaled = aie::mul(aie::to_float(sums, 0), duplicated).to_vector<float>();
                aie::store_v(out + block + i * 8, aie::mul(scaled, inputs).to_vector<bfloat16>());
            }
#else
#ifdef MAMBA_EPI_BLOCKED
            const auto duplicated = aie::concat(weights, weights);
            const unsigned block = (m * (tile_n / 8) + n) * 64;
            for (unsigned i = 0; i < 8; i += 2) {
                const auto sums = aie::load_v<16>(c + block + i * 8);
                const auto inputs = aie::concat(aie::broadcast<float, 8>(sa[m * 8 + i]),
                                                aie::broadcast<float, 8>(sa[m * 8 + i + 1]));
                const auto scaled = aie::mul(aie::to_float(sums, 0), duplicated).to_vector<float>();
                aie::store_v(out + block + i * 8, aie::mul(scaled, inputs).to_vector<bfloat16>());
            }
#else
            for (unsigned i = 0; i < 8; ++i) {
                const auto sums = aie::load_v<8>(c + (m * (tile_n / 8) + n) * 64 + i * 8);
#ifdef MAMBA_EPI_CONVERT
                const auto output = aie::accum<accfloat, 8>(aie::to_float(sums, 0)).to_vector<bfloat16>();
#else
                const auto scaled = aie::mul(aie::to_float(sums, 0), weights).to_vector<float>();
                const auto output = aie::mul(scaled, sa[m * 8 + i]).to_vector<bfloat16>();
#endif
                aie::store_v(out + (m * 8 + i) * tile_n + n * 8, output);
            }
#endif
#endif
        }
    }
#endif
#endif
#ifdef MAMBA_TRACE
    event1();
#endif
}
#elif defined(MAMBA_STAMP)
extern "C" void mamba_int8_stamp(bfloat16 *out, const int32 *identifier) {
    out[0] = static_cast<bfloat16>(static_cast<float>(*identifier));
}
#endif
