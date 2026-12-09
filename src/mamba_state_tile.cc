// Rank-four update and query of one slice of an Olala recurrent head.
// The caller supplies rotated keys/queries and activated alpha, beta, gamma.
#ifdef VECTOR
#include <aie_api/aie.hpp>
#endif

#ifndef KEY_WIDTH
#define KEY_WIDTH 32
#endif
#ifndef VALUE_WIDTH
#define VALUE_WIDTH 32
#endif
constexpr int key_width = KEY_WIDTH;
constexpr int value_width = VALUE_WIDTH;
constexpr int rank = 4;
constexpr int state_size = key_width * value_width;
constexpr int key_size = rank * key_width;
constexpr int value_size = rank * value_width;
constexpr int gate_width = 16;
constexpr int step_size = gate_width + 2 * key_size + value_size
#ifdef EXTERNAL_GATES
    + 2 * value_size
#endif
    ;

extern "C" void mamba_state_tile(const float *initial, const float *sequence, float *result) {
#ifdef MOVEMENT_ONLY
    // Keep the DMA and FIFO contract, with a tiny dependency on the input stream.
    for (int i = 0; i < state_size + key_size + value_size; ++i) {
        result[i] = initial[i];
    }
    for (int i = 0; i < STEPS * value_size; ++i) {
        result[state_size + key_size + value_size + i] = sequence[0];
    }
#else
    float *state = result;
#ifndef DIRECT_STATE
    for (int i = 0; i < state_size; ++i) {
        state[i] = initial[i];
    }
#endif
    // The test initializes previous K/V to zero and carries them across all
    // steps in this call. The single-step driver passes previous K/V explicitly.
    const float *previous_key = initial + state_size;
    const float *previous_value = previous_key + key_size;
    for (int t = 0; t < STEPS; ++t) {
        const float *step = sequence + t * step_size;
        const float *key = step + gate_width;
        const float *value = key + key_size;
        const float *query = value + value_size;
#ifdef EXTERNAL_GATES
        const float *weighted_previous = query + key_size;
        const float *weighted_current = weighted_previous + value_size;
#endif
        float *readout = result + state_size + key_size + value_size + t * value_size;
#ifdef DIRECT_STATE
        const float *prior_state = t == 0 ? initial : state;
#else
        const float *prior_state = state;
#endif
        for (int p = 0; p < value_width; ++p) {
#ifdef VECTOR
            constexpr int lanes = 16;
            auto * row = state + p * key_width;
#ifdef FUSED_READOUT
            const auto zero = aie::zeros<float, lanes>();
            decltype(aie::mul(zero, zero)) dots[rank] = {
                aie::mul(zero, zero), aie::mul(zero, zero),
                aie::mul(zero, zero), aie::mul(zero, zero),
            };
#endif
            for (int d = 0; d < key_width; d += lanes) {
                auto s = aie::mul(aie::load_v<lanes>(prior_state + p * key_width + d),
                    aie::broadcast<float, lanes>(step[0]));
                for (int r = 0; r < rank; ++r) {
                    const int value_index = r * value_width + p;
#ifdef EXTERNAL_GATES
                    const float prior_coefficient = weighted_previous[value_index];
                    const float next_coefficient = weighted_current[value_index];
#else
                    const float prior_coefficient = step[1] * previous_value[value_index];
                    const float next_coefficient = step[2] * value[value_index];
#endif
                    s = aie::mac(s, aie::load_v<lanes>(previous_key + r * key_width + d),
                        aie::broadcast<float, lanes>(prior_coefficient));
                    s = aie::mac(s, aie::load_v<lanes>(key + r * key_width + d),
                        aie::broadcast<float, lanes>(next_coefficient));
                }
                const auto updated = s.to_vector<float>();
                aie::store_v(row + d, updated);
#ifdef FUSED_READOUT
                for (int r = 0; r < rank; ++r) {
                    dots[r] = aie::mac(dots[r], updated, aie::load_v<lanes>(query + r * key_width + d));
                }
#endif
            }
            for (int r = 0; r < rank; ++r) {
#ifdef FUSED_READOUT
                readout[r * value_width + p] = aie::reduce_add(dots[r].to_vector<float>());
#else
                const auto * q = query + r * key_width;
                auto dot = aie::mul(aie::load_v<lanes>(row), aie::load_v<lanes>(q));
                for (int d = lanes; d < key_width; d += lanes) {
                    dot = aie::mac(dot, aie::load_v<lanes>(row + d), aie::load_v<lanes>(q + d));
                }
                readout[r * value_width + p] = aie::reduce_add(dot.to_vector<float>());
#endif
            }
#else
            for (int d = 0; d < key_width; ++d) {
                float before = 0;
                float after = 0;
                for (int r = 0; r < rank; ++r) {
                    before += previous_key[r * key_width + d] * previous_value[r * value_width + p];
                    after += key[r * key_width + d] * value[r * value_width + p];
                }
                auto &element = state[p * key_width + d];
                element = step[0] * prior_state[p * key_width + d] + step[1] * before + step[2] * after;
            }
            for (int r = 0; r < rank; ++r) {
                float sum = 0;
                for (int d = 0; d < key_width; ++d) {
                    sum += state[p * key_width + d] * query[r * key_width + d];
                }
                readout[r * value_width + p] = sum;
            }
#endif
        }
        previous_key = key;
        previous_value = value;
    }
    for (int i = 0; i < key_size; ++i) {
        result[state_size + i] = previous_key[i];
    }
    for (int i = 0; i < value_size; ++i) {
        result[state_size + key_size + i] = previous_value[i];
    }
#endif
}
