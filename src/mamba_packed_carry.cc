#include <aie_api/aie.hpp>

namespace {
constexpr unsigned phase_words = 64;
constexpr unsigned key_words = 512;
constexpr unsigned state_chunk = 1744;
constexpr unsigned state_remainder = 608;
constexpr unsigned vector_width = 16;
}

#ifdef UNPACK_QK_CARRY
extern "C" void mamba_unpack_qk_carry(const float *__restrict packed, bfloat16 *__restrict key,
                                     float *__restrict phase) {
    for (unsigned i = 0; i < phase_words; i += vector_width) {
        aie::store_v(phase + i, aie::load_v<vector_width>(packed + i));
    }
    const auto *source = reinterpret_cast<const bfloat16 *>(packed + phase_words);
    for (unsigned i = 0; i < key_words; i += vector_width) {
        aie::store_v(key + i, aie::load_v<vector_width>(source + i));
    }
}
#endif

#ifdef PACK_QK_TAIL
extern "C" void mamba_pack_qk_tail(const bfloat16 *__restrict key, const float *__restrict phase,
                                   float *__restrict packet, unsigned part) {
    for (unsigned i = 0; i < 256; i += vector_width) {
        aie::store_v(packet + i, aie::zeros<float, vector_width>());
    }
    if (part > 1) {
        return;
    }
    const unsigned start = part == 0 ? 0 : 384;
    const unsigned end = part == 0 ? 384 : key_words;
    if (part == 0) {
        for (unsigned i = 0; i < phase_words; i += vector_width) {
            aie::store_v(packet + i, aie::load_v<vector_width>(phase + i));
        }
    }
    auto *destination = reinterpret_cast<bfloat16 *>(packet + (part == 0 ? phase_words : 0));
    for (unsigned i = start; i < end; i += vector_width) {
        aie::store_v(destination + i - start, aie::load_v<vector_width>(key + i));
    }
}
#endif

#ifdef PACK_QK_CARRY
extern "C" void mamba_pack_qk_carry(const bfloat16 *__restrict key, const float *__restrict phase,
                                   float *__restrict packed) {
    for (unsigned i = 0; i < phase_words; i += vector_width) {
        aie::store_v(packed + i, aie::load_v<vector_width>(phase + i));
    }
    auto *destination = reinterpret_cast<bfloat16 *>(packed + phase_words);
    for (unsigned i = 0; i < key_words; i += vector_width) {
        aie::store_v(destination + i, aie::load_v<vector_width>(key + i));
    }
    for (unsigned i = phase_words + key_words / 2; i < 640; i += vector_width) {
        aie::store_v(packed + i, aie::zeros<float, vector_width>());
    }
}
#endif

#ifdef LOAD_STATE_CHUNK
extern "C" void mamba_load_state_chunk(const bfloat16 *__restrict packet, float *__restrict state,
                                      unsigned chunk) {
    const auto *source = reinterpret_cast<const float *>(packet);
    const unsigned start = chunk == 2 ? state_chunk - state_remainder : 0;
    for (unsigned i = start; i < state_chunk; i += vector_width) {
        aie::store_v(state + chunk * state_chunk + i - start, aie::load_v<vector_width>(source + i));
    }
}
#endif
