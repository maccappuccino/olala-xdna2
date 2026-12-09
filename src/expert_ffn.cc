#include <aie_api/aie.hpp>
#include <cstdint>

#ifndef TOKEN_GROUP
#define TOKEN_GROUP 1
#endif

namespace {
constexpr unsigned lanes = 32;
constexpr unsigned up_rows = PAYLOAD / LATENT;
constexpr unsigned down_rows = PAYLOAD / HIDDEN;
constexpr unsigned header_words = 32;

template<unsigned Width>
float dot(const bfloat16 *x, const bfloat16 *weight) {
    static_assert(Width % lanes == 0);
    auto accum = aie::mul(aie::load_v<lanes>(x), aie::load_v<lanes>(weight));
    for (unsigned i = lanes; i < Width; i += lanes) {
        accum = aie::mac(accum, aie::load_v<lanes>(x + i), aie::load_v<lanes>(weight + i));
    }
    return aie::reduce_add(accum.template to_vector<float>());
}
}

extern "C" void expert_ffn(const bfloat16 *x, const bfloat16 *record,
                           bfloat16 *hidden, float *out) {
    std::uint16_t header[2];
    __builtin_memcpy(header, record, sizeof(header));
    const unsigned row = header[0];
    const auto *weights = record + header_words;
    if (header[1] == 0) {
        for (unsigned i = 0; i < up_rows; ++i) {
            for (unsigned token = 0; token < TOKEN_GROUP; ++token) {
                const float value = static_cast<float>(static_cast<bfloat16>(
                    dot<LATENT>(x + token * LATENT, weights + i * LATENT)));
                const float positive = value > 0 ? value : 0;
                hidden[token * HIDDEN + row + i] = static_cast<bfloat16>(positive * positive);
            }
        }
    } else {
        for (unsigned i = 0; i < down_rows; ++i) {
            for (unsigned token = 0; token < TOKEN_GROUP; ++token) {
                out[token * down_rows + i] = static_cast<float>(static_cast<bfloat16>(
                    dot<HIDDEN>(hidden + token * HIDDEN, weights + i * HIDDEN)));
            }
        }
    }
}
