// Normalize the shared dynamic B/C projections, add per-head bias and
// apply the rotary phase. Emit the native 8x8 Q/K panel layout.
#include <aie_api/aie.hpp>

namespace {
constexpr unsigned width = 128;
constexpr unsigned lanes = 32;
constexpr unsigned rank = 4;
#ifndef MAMBA_BLOCK_STEPS
#define MAMBA_BLOCK_STEPS 8
#endif
constexpr unsigned steps = MAMBA_BLOCK_STEPS;
constexpr unsigned rows = steps * rank;
constexpr unsigned panel_elements = rows * width;

using FloatVector = aie::vector<float, lanes>;

#ifdef BF16_RMS
static inline FloatVector bf16_rms_scale(const bfloat16 *in, float epsilon) {
    const auto x0 = aie::load_v<lanes>(in);
    const auto x1 = aie::load_v<lanes>(in + lanes);
    const auto x2 = aie::load_v<lanes>(in + 2 * lanes);
    const auto x3 = aie::load_v<lanes>(in + 3 * lanes);
    auto square = aie::mul(x0, x0);
    square = aie::mac(square, x1, x1);
    square = aie::mac(square, x2, x2);
    square = aie::mac(square, x3, x3);
    return aie::broadcast<float, lanes>(
        aie::invsqrt(aie::reduce_add(square.to_vector<float>()) / width + epsilon));
}
#endif

static inline FloatVector widen(const bfloat16 *data) {
    return aie::accum<accfloat, lanes>(aie::load_v<lanes>(data)).to_vector<float>();
}

static inline FloatVector weighted(FloatVector source, const float *norm, FloatVector scale) {
    const auto scaled = aie::mul(source, scale).to_vector<float>();
    return aie::mul(scaled, aie::load_v<lanes>(norm)).to_vector<float>();
}

static inline float rms_scale_scalar(FloatVector x0, FloatVector x1,
                                     FloatVector x2, FloatVector x3, float epsilon) {
    auto square = aie::mul(x0, x0);
    square = aie::mac(square, x1, x1);
    square = aie::mac(square, x2, x2);
    square = aie::mac(square, x3, x3);
    return aie::invsqrt(aie::reduce_add(square.to_vector<float>()) / width + epsilon);
}

static inline FloatVector rms_scale(FloatVector x0, FloatVector x1,
                                     FloatVector x2, FloatVector x3, float epsilon) {
    return aie::broadcast<float, lanes>(rms_scale_scalar(x0, x1, x2, x3, epsilon));
}

static inline void store_vector(bfloat16 *output, FloatVector values) {
    aie::store_v(output, aie::accum<accfloat, lanes>(values).to_vector<bfloat16>());
}

#ifdef DIRECT_QK_PACK
using Bf16Vector = aie::vector<bfloat16, lanes>;

template <unsigned Quarter>
static inline void store_qk_pair(bfloat16 *packed, unsigned row, FloatVector values,
                                 Bf16Vector &even_row, bfloat16 *carry) {
    const auto converted = aie::accum<accfloat, lanes>(values).to_vector<bfloat16>();
    if (carry != nullptr) {
        aie::store_v(carry + Quarter * lanes, converted);
    }
    if (row % 2 == 0) {
        even_row = converted;
        return;
    }
    auto *tile = packed + (row / 8 * (width / 8) + Quarter * (lanes / 8)) * 64 + (row % 8 - 1) * 8;
    aie::store_v(tile, aie::concat(even_row.extract<8>(0), converted.extract<8>(0)));
    aie::store_v(tile + 64, aie::concat(even_row.extract<8>(1), converted.extract<8>(1)));
    aie::store_v(tile + 128, aie::concat(even_row.extract<8>(2), converted.extract<8>(2)));
    aie::store_v(tile + 192, aie::concat(even_row.extract<8>(3), converted.extract<8>(3)));
}
#endif

#ifdef LOCAL_QK_PROGRAM
[[gnu::noinline]]
#endif
static inline void pack_token(bfloat16 *output, unsigned token, const bfloat16 *dense) {
    // Store two rows at a time to keep every write aligned to 32 bytes.
    for (unsigned r = 0; r < rank; r += 2) {
        const unsigned row = token * rank + r;
        for (unsigned d = 0; d < width; d += 16) {
            const auto upper = aie::load_v<16>(dense + r * width + d);
            const auto lower = aie::load_v<16>(dense + (r + 1) * width + d);
            auto *tile = output + (row / 8 * (width / 8) + d / 8) * 64 + row % 8 * 8;
            aie::store_v(tile, aie::concat(upper.extract<8>(0), lower.extract<8>(0)));
            aie::store_v(tile + 64, aie::concat(upper.extract<8>(1), lower.extract<8>(1)));
        }
    }
}
} // namespace

#ifdef SHARE_RMS
extern "C" void mamba_share_rms(const bfloat16 *__restrict dynamic,
                                 const float *__restrict epsilon,
                                 bfloat16 *__restrict output) {
#ifdef COMPACT_RMS
    auto *scales = reinterpret_cast<float *>(output);
#else
    auto *scales = reinterpret_cast<float *>(output + 2 * panel_elements);
#endif
    for (unsigned row = 0; row < 2 * rows; ++row) {
        const auto *in = dynamic + row * width;
#ifndef COMPACT_RMS
        auto *out = output + row * width;
        for (unsigned offset = 0; offset < width; offset += lanes)
            aie::store_v(out + offset, aie::load_v<lanes>(in + offset));
#endif
        scales[row] = rms_scale_scalar(widen(in), widen(in + lanes), widen(in + 2 * lanes),
                                       widen(in + 3 * lanes), *epsilon);
    }
}
#elif defined(NORMALIZE_BC)
extern "C" void mamba_normalize_bc(const bfloat16 *__restrict dynamic, float *__restrict normalized) {
    const auto *norms = reinterpret_cast<const float *>(dynamic + 2 * panel_elements);
    const auto epsilon = norms[2 * width];
    for (unsigned side = 0; side < 2; ++side) {
        const auto *norm = norms + side * width;
        for (unsigned row = 0; row < rows; ++row) {
            const unsigned offset = side * panel_elements + row * width;
            const auto *in = dynamic + offset;
            const auto x0 = widen(in), x1 = widen(in + lanes);
            const auto x2 = widen(in + 2 * lanes), x3 = widen(in + 3 * lanes);
            const auto scale = rms_scale(x0, x1, x2, x3, epsilon);
            aie::store_v(normalized + offset, weighted(x0, norm, scale));
            aie::store_v(normalized + offset + lanes, weighted(x1, norm + lanes, scale));
            aie::store_v(normalized + offset + 2 * lanes, weighted(x2, norm + 2 * lanes, scale));
            aie::store_v(normalized + offset + 3 * lanes, weighted(x3, norm + 3 * lanes, scale));
        }
    }
}
#else
#ifdef PRE_NORMALIZED
extern "C" void mamba_rotate_qk(const float *__restrict dynamic,
                                 const float *__restrict parameters,
                                 bfloat16 *__restrict result) {
#else
extern "C" void mamba_prepare_qk(const bfloat16 *__restrict dynamic,
                                  const float *__restrict parameters,
#ifdef RECURRENCE_LAYOUT
                                  bfloat16 *__restrict previous_key,
#ifdef CARRY_ROTATION
                                  float *__restrict rotation,
#endif
#endif
                                  bfloat16 *__restrict result) {
#endif
    const auto *norms = parameters;
    const auto *biases = norms + 2 * width;
    const auto *phases = biases + 2 * rank * width;
#ifndef ROUTED_QK_FLOOR
#if !defined(QK_UNIT_RMS) && !defined(SHARED_RMS)
    const float epsilon = phases[steps * 2 * lanes];
#endif
    const auto rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
    alignas(32) bfloat16 token_result[rank * width];
#ifdef RECURRENCE_LAYOUT
    // The recurrence reads [Q, K], with the previous block's last K in slot zero
    // and a zero token after the eight current keys.
    auto *keys = result + panel_elements;
    for (unsigned i = 0; i < rank * width; i += lanes)
        aie::store_v(token_result + i, aie::zeros<bfloat16, lanes>());
    const bool first_block = phases[steps * 2 * lanes + 1] == 0.0f;
    pack_token(keys, 0, first_block ? token_result : previous_key);
    pack_token(keys, steps + 1, token_result);
#endif
#endif
#ifdef DIRECT_PRIVATE
    // The DMA reads four complete adjacent heads to keep its DDR offset aligned.
    // Attach this head's Z/X rows to the Q/K panel already sent to both consumers.
    constexpr unsigned head_stride = 131, group_stride = 4 * head_stride;
    const unsigned lane = static_cast<unsigned>(phases[steps * 2 * lanes + 2]);
#ifdef SHARED_RMS
    constexpr unsigned private_offset = 2 * panel_elements + 4 * rows;
#else
    constexpr unsigned private_offset = 2 * panel_elements;
#endif
    auto *private_output = result + (2 * steps + 2) * rank * width;
    for (unsigned token = 0; token < steps; ++token) {
        const auto *source = dynamic + private_offset + token * group_stride + lane * head_stride;
        for (unsigned fragment = 0; fragment < 4; ++fragment) {
            const auto v = aie::load_unaligned_v<lanes>(source + fragment * lanes);
            aie::store_v(private_output + (token * 4 + fragment) * lanes, v);
        }
    }
#endif
#ifdef ROUTED_QK_FLOOR
    const auto block = static_cast<bfloat16>(phases[steps * 2 * lanes + 1]);
    for (unsigned offset = 0; offset < (2 * steps + 2) * rank * width; offset += lanes) {
        aie::store_v(result + offset, aie::broadcast<bfloat16, lanes>(block));
    }
#else
#ifdef CARRY_ROTATION
    alignas(32) float block_rotation[steps * 2 * lanes];
    auto real = first_block ? aie::broadcast<float, lanes>(1.0f) : aie::load_v<lanes>(rotation);
    auto imag = first_block ? aie::zeros<float, lanes>() : aie::load_v<lanes>(rotation + lanes);
    for (unsigned token = 0; token < steps; ++token) {
        const auto delta_real = aie::load_v<lanes>(phases + token * 2 * lanes);
        const auto delta_imag = aie::load_v<lanes>(phases + (token * 2 + 1) * lanes);
        auto next_real = aie::msc(aie::mul(real, delta_real), imag, delta_imag);
        auto next_imag = aie::mac(aie::mul(imag, delta_real), real, delta_imag);
        real = next_real.to_vector<float>();
        imag = next_imag.to_vector<float>();
        aie::store_v(block_rotation + token * 2 * lanes, real);
        aie::store_v(block_rotation + (token * 2 + 1) * lanes, imag);
    }
    aie::store_v(rotation, real);
    aie::store_v(rotation + lanes, imag);
    const auto *rotations = block_rotation;
#else
    const auto *rotations = phases;
#endif
    for (unsigned side = 0; side < 2; ++side) {
        const auto *norm = norms + side * width;
        for (unsigned token = 0; token < steps; ++token) {
            const auto cosine = aie::load_v<lanes>(rotations + token * 2 * lanes);
            const auto sine = aie::load_v<lanes>(rotations + (token * 2 + 1) * lanes);
#ifdef DIRECT_QK_PACK
            Bf16Vector even_row[4];
            auto *packed = side == 0 ? keys : result;
            const unsigned packed_token = token + (side == 0);
#endif
            for (unsigned r = 0; r < rank; ++r) {
                const unsigned row = token * rank + r;
#ifdef LOCAL_BC_COLUMNS
                const unsigned column = 2 * (r % 2) + side;
#ifdef LOCAL_BC_RMS
                const auto *column_data = dynamic + column * (2 * steps * (width + 2));
#else
                const auto *column_data = dynamic + column * (2 * steps * width);
#endif
                const auto *in = column_data + ((r / 2) * steps + token) * width;
#else
                const auto *in = dynamic + side * panel_elements + row * width;
#endif
                const auto *bias = biases + (side * rank + r) * width;
#ifdef PRE_NORMALIZED
                const auto n0 = aie::load_v<lanes>(in), n1 = aie::load_v<lanes>(in + lanes);
                const auto n2 = aie::load_v<lanes>(in + 2 * lanes), n3 = aie::load_v<lanes>(in + 3 * lanes);
#else
                const auto x0 = widen(in), x1 = widen(in + lanes);
                const auto x2 = widen(in + 2 * lanes), x3 = widen(in + 3 * lanes);
#ifdef QK_UNIT_RMS
                const auto scale = aie::broadcast<float, lanes>(1.0f);
#elif defined(LOCAL_BC_RMS)
                const auto *scales = reinterpret_cast<const float *>(
                    column_data + 2 * steps * width);
                const auto scale = aie::broadcast<float, lanes>(scales[(r / 2) * steps + token]);
#elif defined(SHARED_RMS)
                const auto *scales = reinterpret_cast<const float *>(dynamic + 2 * panel_elements);
                const auto scale = aie::broadcast<float, lanes>(scales[side * rows + row]);
#elif defined(BF16_RMS)
                const auto scale = bf16_rms_scale(in, epsilon);
#else
                const auto scale = rms_scale(x0, x1, x2, x3, epsilon);
#endif
                const auto n0 = weighted(x0, norm, scale), n1 = weighted(x1, norm + lanes, scale);
                const auto n2 = weighted(x2, norm + 2 * lanes, scale), n3 = weighted(x3, norm + 3 * lanes, scale);
#endif
                const auto first = aie::add(n0, aie::load_v<lanes>(bias));
                const auto third = aie::add(n2, aie::load_v<lanes>(bias + 2 * lanes));
                const auto rotated_first = aie::sub(aie::mul(first, cosine).to_vector<float>(),
                                                     aie::mul(third, sine).to_vector<float>());
                const auto rotated_third = aie::add(aie::mul(first, sine).to_vector<float>(),
                                                     aie::mul(third, cosine).to_vector<float>());
#ifdef DIRECT_QK_PACK
                auto *carry = side == 0 && token + 1 == steps ? previous_key + r * width : nullptr;
                const unsigned packed_row = packed_token * rank + r;
                store_qk_pair<0>(packed, packed_row, rotated_first, even_row[0], carry);
                store_qk_pair<1>(packed, packed_row, aie::add(n1, aie::load_v<lanes>(bias + lanes)), even_row[1], carry);
                store_qk_pair<2>(packed, packed_row, rotated_third, even_row[2], carry);
                store_qk_pair<3>(packed, packed_row, aie::add(n3, aie::load_v<lanes>(bias + 3 * lanes)), even_row[3], carry);
#else
                auto *out = token_result + r * width;
                store_vector(out, rotated_first);
                store_vector(out + lanes, aie::add(n1, aie::load_v<lanes>(bias + lanes)));
                store_vector(out + 2 * lanes, rotated_third);
                store_vector(out + 3 * lanes, aie::add(n3, aie::load_v<lanes>(bias + 3 * lanes)));
#endif
            }
#ifndef DIRECT_QK_PACK
#ifdef RECURRENCE_LAYOUT
            if (side == 0) {
                pack_token(keys, token + 1, token_result);
                if (token + 1 == steps)
                    for (unsigned i = 0; i < rank * width; i += lanes)
                        aie::store_v(previous_key + i, aie::load_v<lanes>(token_result + i));
            } else {
                pack_token(result, token, token_result);
            }
#else
            pack_token(result + side * panel_elements, token, token_result);
#endif
#endif
        }
    }
    aie::set_rounding(rounding);
#endif
}
#endif
