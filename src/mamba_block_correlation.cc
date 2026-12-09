// QK correlation of eight Olala tokens and the carried key, tiled in 8x8 blocks.
#include <aie_api/aie.hpp>

#ifndef MAMBA_BLOCK_STEPS
#define MAMBA_BLOCK_STEPS 8
#endif
constexpr unsigned block_steps = MAMBA_BLOCK_STEPS;

#ifdef STREAM_STATE_ONLY
extern "C" void mamba_stream_state(const float *__restrict state, float *__restrict output, unsigned panel) {
    constexpr unsigned panel_size = block_steps * VALUE_WIDTH;
    for (unsigned offset = 0; offset < panel_size; offset += 16) {
        aie::store_v(output + offset, aie::load_v<16>(state + panel * panel_size + offset));
    }
}
#else

#ifdef PREPARE_PRIVATE_PANEL
#include "mamba_prepare_v.cc"
#endif

constexpr unsigned value_tiles = VALUE_WIDTH / 8;
constexpr unsigned key_tiles = block_steps / 2 + 1;
constexpr unsigned padded_key_rows = key_tiles * 8;

#ifdef REUSE_QUERY
#ifdef UPDATE_STATE
constexpr unsigned weight_panel_stride = 8;
static inline auto load_weight_panel(const float *weights) {
    const auto first = aie::load_v<8>(weights);
    const auto second = aie::load_v<8>(weights + padded_key_rows);
    return aie::concat(first, first, first, first, second, second, second, second);
}
#else
constexpr unsigned weight_panel_stride = 64;
static inline auto load_weight_panel(const float *weights) {
    return aie::load_v<64>(weights);
}
#endif

static inline auto load_bfp_panel(const bfloat16 *panel) {
    const aie::accum<accfloat, 64> values(aie::load_v<64>(panel));
    return ::to_v64bfp16ebs8(values);
}

template<bool pair>
#ifdef LOCAL_QK_PROGRAM
[[gnu::noinline]]
#endif
static inline void correlate_panels(const bfloat16 *query, const bfloat16 *key, float *result,
                                    const float *weights) {
    auto first = aie::zeros<accfloat, 64>();
    auto second = aie::zeros<accfloat, 64>();
    for (unsigned pass = 0; pass < CORRELATION_PASSES; ++pass) {
        for (unsigned k = 0; k < 16; ++k) {
            const auto q = load_bfp_panel(query + k * 64);
            const auto b0 = load_bfp_panel(key + k * 64);
            first = ::mac_8x8_8x8T(q, b0, first);
            if constexpr (pair) {
                const auto b1 = load_bfp_panel(key + (16 + k) * 64);
                second = ::mac_8x8_8x8T(q, b1, second);
            }
        }
    }
#ifdef CAUSAL_CORRELATION
    aie::store_v(result, aie::mul(first.to_vector<float>(), load_weight_panel(weights)).to_vector<float>());
    if constexpr (pair) {
        aie::store_v(result + 64, aie::mul(second.to_vector<float>(),
                                          load_weight_panel(weights + weight_panel_stride)).to_vector<float>());
    }
#else
    aie::store_v(result, first.to_vector<float>());
    if constexpr (pair) {
        aie::store_v(result + 64, second.to_vector<float>());
    }
#endif
}
#endif

#ifdef FUSED_READOUT
// Keys and V share one incoming DMA object. V is tiled as V-transpose.
static inline void readout_row(const float *correlation, const bfloat16 *values,
                               unsigned live_tiles, float *result) {
    for (unsigned n = 0; n < value_tiles; n += 2) {
        auto first = aie::zeros<accfloat, 64>();
        auto second = aie::zeros<accfloat, 64>();
        for (unsigned k = 0; k < live_tiles; ++k) {
            const aie::accum<accfloat, 64> fp32(aie::load_v<64>(correlation + k * 64));
            const auto coefficients = ::to_v64bfp16ebs8(fp32);
            const auto v0 = load_bfp_panel(values + (n * key_tiles + k) * 64);
            const auto v1 = load_bfp_panel(values + ((n + 1) * key_tiles + k) * 64);
            first = ::mac_8x8_8x8T(coefficients, v0, first);
            second = ::mac_8x8_8x8T(coefficients, v1, second);
        }
        aie::store_v(result + n * 64, first.to_vector<float>());
        aie::store_v(result + (n + 1) * 64, second.to_vector<float>());
    }
}
#endif

#ifdef INCOMING_STATE
#if defined(PAIR_INCOMING_STATE) && (!defined(REDUCED_READOUT) || !defined(PERSISTENT_CHAIN))
#error "PAIR_INCOMING_STATE requires REDUCED_READOUT and PERSISTENT_CHAIN"
#endif
#ifdef UPDATE_STATE
using StateElement = float;
static inline auto load_state_panel(const float *panel) {
    return ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(panel)));
}
#else
using StateElement = bfloat16;
static inline auto load_state_panel(const bfloat16 *panel) {
    return load_bfp_panel(panel);
}
#endif

static inline void add_incoming_state(const bfloat16 *query, const StateElement *state,
                                      const float *decay, float *result) {
    // Each decay coefficient is pre-expanded to one eight-lane output row.
    const auto row_decay = aie::load_v<64>(decay);
    for (unsigned n = 0; n < value_tiles; n += 2) {
        auto first = aie::zeros<accfloat, 64>();
        auto second = aie::zeros<accfloat, 64>();
        for (unsigned k = 0; k < 16; ++k) {
            const auto q = load_bfp_panel(query + k * 64);
            const auto s0 = load_state_panel(state + (n * 16 + k) * 64);
            const auto s1 = load_state_panel(state + ((n + 1) * 16 + k) * 64);
            first = ::mac_8x8_8x8T(q, s0, first);
            second = ::mac_8x8_8x8T(q, s1, second);
        }
        auto *c = result + n * 64;
        aie::store_v(c, aie::mac(aie::accum<accfloat, 64>(aie::load_v<64>(c)),
                                 first.to_vector<float>(), row_decay).to_vector<float>());
        aie::store_v(c + 64, aie::mac(aie::accum<accfloat, 64>(aie::load_v<64>(c + 64)),
                                      second.to_vector<float>(), row_decay).to_vector<float>());
    }
}

#ifdef PAIR_INCOMING_STATE
static inline void add_incoming_state_pair(const bfloat16 *query0, const bfloat16 *query1,
                                           const StateElement *state, const float *decay0,
                                           const float *decay1, float *result0, float *result1) {
    const auto row_decay0 = aie::load_v<64>(decay0);
    const auto row_decay1 = aie::load_v<64>(decay1);
    for (unsigned n = 0; n < value_tiles; n += 2) {
        auto first0 = aie::zeros<accfloat, 64>();
        auto second0 = aie::zeros<accfloat, 64>();
        auto first1 = aie::zeros<accfloat, 64>();
        auto second1 = aie::zeros<accfloat, 64>();
        for (unsigned k = 0; k < 16; ++k) {
            // The converted state operands are independent of query m; share
            // each conversion across the two query panels in this pair.
            const auto s0 = load_state_panel(state + (n * 16 + k) * 64);
            const auto s1 = load_state_panel(state + ((n + 1) * 16 + k) * 64);
            const auto q0 = load_bfp_panel(query0 + k * 64);
            const auto q1 = load_bfp_panel(query1 + k * 64);
            first0 = ::mac_8x8_8x8T(q0, s0, first0);
            second0 = ::mac_8x8_8x8T(q0, s1, second0);
            first1 = ::mac_8x8_8x8T(q1, s0, first1);
            second1 = ::mac_8x8_8x8T(q1, s1, second1);
        }
        auto *c0 = result0 + n * 64;
        auto *c1 = result1 + n * 64;
        aie::store_v(c0, aie::mac(aie::accum<accfloat, 64>(aie::load_v<64>(c0)),
                                  first0.to_vector<float>(), row_decay0).to_vector<float>());
        aie::store_v(c0 + 64, aie::mac(aie::accum<accfloat, 64>(aie::load_v<64>(c0 + 64)),
                                       second0.to_vector<float>(), row_decay0).to_vector<float>());
        aie::store_v(c1, aie::mac(aie::accum<accfloat, 64>(aie::load_v<64>(c1)),
                                  first1.to_vector<float>(), row_decay1).to_vector<float>());
        aie::store_v(c1 + 64, aie::mac(aie::accum<accfloat, 64>(aie::load_v<64>(c1 + 64)),
                                       second1.to_vector<float>(), row_decay1).to_vector<float>());
    }
}
#endif
#endif

#ifdef UPDATE_STATE
static inline void update_state(const bfloat16 *key, const bfloat16 *values, const float *state,
                                const float *final_weights, const float *final_decay, float *result) {
    const auto decay = aie::broadcast<float, 64>(*final_decay);
#ifdef UPDATE_STATE_REUSE_KEY
    static_assert(value_tiles % 2 == 0, "2x2 state microtile requires even value_tiles");
    for (unsigned m = 0; m < value_tiles; m += 2) {
#ifdef UPDATE_STATE_CACHE_V
        // Encode the two V rows once per m pair. Their weighted BFP16 values
        // are independent of n, so retain all key panels while visiting the
        // eight n pairs. The declared type is the native result type, keeping
        // its BFP16 payload and shared exponent together without conversion.
        using EncodedPanel = decltype(::to_v64bfp16ebs8(aie::zeros<accfloat, 64>()));
        EncodedPanel scaled0_cache[key_tiles];
        EncodedPanel scaled1_cache[key_tiles];
        for (unsigned k = 0; k < key_tiles; ++k) {
            const auto w = aie::load_v<8>(final_weights + k * 8);
            const auto weights = aie::concat(w, w, w, w, w, w, w, w);
            const auto v0 = aie::load_v<64>(values + (m * key_tiles + k) * 64);
            const auto v1 = aie::load_v<64>(values + ((m + 1) * key_tiles + k) * 64);
            scaled0_cache[k] = ::to_v64bfp16ebs8(aie::mul(
                aie::accum<accfloat, 64>(v0).to_vector<float>(), weights));
            scaled1_cache[k] = ::to_v64bfp16ebs8(aie::mul(
                aie::accum<accfloat, 64>(v1).to_vector<float>(), weights));
        }
#endif
        for (unsigned n = 0; n < 16; n += 2) {
            const unsigned o00 = (m * 16 + n) * 64;
            const unsigned o01 = o00 + 64;
            const unsigned o10 = o00 + 16 * 64;
            const unsigned o11 = o10 + 64;
            auto c00 = aie::mul(aie::load_v<64>(state + o00), decay);
            auto c01 = aie::mul(aie::load_v<64>(state + o01), decay);
            auto c10 = aie::mul(aie::load_v<64>(state + o10), decay);
            auto c11 = aie::mul(aie::load_v<64>(state + o11), decay);
            for (unsigned k = 0; k < key_tiles; ++k) {
#ifdef UPDATE_STATE_CACHE_V
                const auto &scaled0 = scaled0_cache[k];
                const auto &scaled1 = scaled1_cache[k];
#else
                const auto w = aie::load_v<8>(final_weights + k * 8);
                const auto weights = aie::concat(w, w, w, w, w, w, w, w);
                const auto v0 = aie::load_v<64>(values + (m * key_tiles + k) * 64);
                const auto v1 = aie::load_v<64>(values + ((m + 1) * key_tiles + k) * 64);
                const auto scaled0 = ::to_v64bfp16ebs8(aie::mul(
                    aie::accum<accfloat, 64>(v0).to_vector<float>(), weights));
                const auto scaled1 = ::to_v64bfp16ebs8(aie::mul(
                    aie::accum<accfloat, 64>(v1).to_vector<float>(), weights));
#endif
                const auto key0 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(
                    aie::transpose(aie::load_v<64>(key + (k * 16 + n) * 64), 8, 8)));
                const auto key1 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(
                    aie::transpose(aie::load_v<64>(key + (k * 16 + n + 1) * 64), 8, 8)));
                c00 = ::mac_8x8_8x8T(scaled0, key0, c00);
                c01 = ::mac_8x8_8x8T(scaled0, key1, c01);
                c10 = ::mac_8x8_8x8T(scaled1, key0, c10);
                c11 = ::mac_8x8_8x8T(scaled1, key1, c11);
            }
            aie::store_v(result + o00, c00.to_vector<float>());
            aie::store_v(result + o01, c01.to_vector<float>());
            aie::store_v(result + o10, c10.to_vector<float>());
            aie::store_v(result + o11, c11.to_vector<float>());
        }
    }
#elif defined(UPDATE_STATE_TWO_ACC)
    for (unsigned m = 0; m < value_tiles; ++m) {
        for (unsigned n = 0; n < 16; n += 2) {
            const unsigned o0 = (m * 16 + n) * 64;
            const unsigned o1 = o0 + 64;
            auto c0 = aie::mul(aie::load_v<64>(state + o0), decay);
            auto c1 = aie::mul(aie::load_v<64>(state + o1), decay);
            for (unsigned k = 0; k < key_tiles; ++k) {
                const auto w = aie::load_v<8>(final_weights + k * 8);
                const auto weights = aie::concat(w, w, w, w, w, w, w, w);
                const auto v = aie::load_v<64>(values + (m * key_tiles + k) * 64);
                const auto scaled = ::to_v64bfp16ebs8(aie::mul(
                    aie::accum<accfloat, 64>(v).to_vector<float>(), weights));
                const auto key0 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(
                    aie::transpose(aie::load_v<64>(key + (k * 16 + n) * 64), 8, 8)));
                const auto key1 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(
                    aie::transpose(aie::load_v<64>(key + (k * 16 + n + 1) * 64), 8, 8)));
                c0 = ::mac_8x8_8x8T(scaled, key0, c0);
                c1 = ::mac_8x8_8x8T(scaled, key1, c1);
            }
            aie::store_v(result + o0, c0.to_vector<float>());
            aie::store_v(result + o1, c1.to_vector<float>());
        }
    }
#else
    for (unsigned m = 0; m < value_tiles; ++m) {
        for (unsigned n = 0; n < 16; ++n) {
            const unsigned offset = (m * 16 + n) * 64;
            auto next = aie::mul(aie::load_v<64>(state + offset), decay);
            for (unsigned k = 0; k < key_tiles; ++k) {
                const auto v = aie::load_v<64>(values + (m * key_tiles + k) * 64);
                const auto w = aie::load_v<8>(final_weights + k * 8);
                const auto weights = aie::concat(w, w, w, w, w, w, w, w);
                const auto scaled = ::to_v64bfp16ebs8(aie::mul(
                    aie::accum<accfloat, 64>(v).to_vector<float>(), weights));
                const aie::accum<accfloat, 64> key_transposed(
                    aie::transpose(aie::load_v<64>(key + (k * 16 + n) * 64), 8, 8));
                next = ::mac_8x8_8x8T(scaled, ::to_v64bfp16ebs8(key_transposed), next);
            }
            aie::store_v(result + offset, next.to_vector<float>());
        }
    }
#endif
}
#endif

#ifdef REDUCED_READOUT
static inline void reduce_readout(const float *readout, const bfloat16 *values,
                                  const bfloat16 *gate, float skip, unsigned query_panel,
                                  float *result) {
    constexpr unsigned width = VALUE_WIDTH;
    for (unsigned n = 0; n < value_tiles; ++n) {
        const auto *v = values + (n * key_tiles + query_panel) * 64;
        const auto before = aie::transpose(aie::load_v<64>(v), 8, 8);
        const auto after = aie::transpose(aie::load_v<64>(v + 64), 8, 8);
        const auto current = aie::concat(before.extract<32>(1), after.extract<32>(0));
        const auto value_f32 = aie::accum<accfloat, 64>(current).to_vector<float>();
        const auto gates = aie::accum<accfloat, 64>(aie::load_v<64>(gate + n * 64)).to_vector<float>();
        const auto sum = aie::mac(aie::accum<accfloat, 64>(aie::load_v<64>(readout + n * 64)),
                                  value_f32, aie::broadcast<float, 64>(skip)).to_vector<float>();
        const auto products = aie::mul(sum, gates).to_vector<float>();
        for (unsigned token = 0; token < 2; ++token) {
            const unsigned r = token * 4;
            const auto first = aie::add(products.extract<8>(r), products.extract<8>(r + 1));
            const auto second = aie::add(products.extract<8>(r + 2), products.extract<8>(r + 3));
            aie::store_v(result + token * width + n * 8, aie::add(first, second));
        }
    }
}
#endif

extern "C" void mamba_block_correlation(const bfloat16 *__restrict query,
                                         const bfloat16 *__restrict key,
                                         float *__restrict result
#ifdef SPLIT_QK_INPUT
                                         , const float *__restrict weights,
                                         const bfloat16 *__restrict values
#endif
#ifdef STREAM_READOUT
                                         , float *__restrict resident_state
#endif
#if defined(PREPARE_PRIVATE_PANEL) && !defined(SPLIT_QK_INPUT)
                                         , const bfloat16 *__restrict prepared_values
#endif
                                         ) {
    constexpr unsigned tile_elements = 64;
    constexpr unsigned depth_tiles = 16;
    constexpr unsigned query_tiles = block_steps / 2;
    const auto saved_rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
#ifdef REUSE_QUERY
#if defined(CAUSAL_CORRELATION) && !defined(SPLIT_QK_INPUT)
    const auto *weights = reinterpret_cast<const float *>(query + query_tiles * depth_tiles * tile_elements);
#endif
#ifdef FUSED_READOUT
    alignas(64) float local_correlation[key_tiles * tile_elements];
#if defined(SPLIT_QK_INPUT)
    // Gates and values arrived independently of the Q/K panel.
#elif defined(PREPARE_PRIVATE_PANEL)
    const auto *values = prepared_values;
#elif defined(SHARE_KEY) && defined(PACKED_PRIVATE_FIRST)
    constexpr unsigned value_payload = (40 + 32) * VALUE_WIDTH;
    const auto *values = query - value_payload;
#else
    const auto *values = key + key_tiles * depth_tiles * tile_elements;
#endif
#ifdef INCOMING_STATE
#ifdef PERSISTENT_CHAIN
    // The acquired output buffer holds both readouts and the working FP32 state.
#ifdef REDUCED_READOUT
    constexpr unsigned readout_elements = block_steps * VALUE_WIDTH;
    alignas(64) float local_readout[value_tiles * tile_elements];
#ifdef PAIR_INCOMING_STATE
    // Keep the first query readout alive while the next query is produced.
    alignas(64) float deferred_readout[value_tiles * tile_elements];
#endif
#else
    constexpr unsigned readout_elements = query_tiles * value_tiles * tile_elements;
#endif
    const auto *metadata = weights + block_steps * padded_key_rows + query_tiles * tile_elements;
#ifdef STREAM_READOUT
    float *next_state = resident_state;
#else
    float *next_state = result + PERSISTENT_CHAIN * readout_elements;
#endif
#ifdef LOAD_INITIAL_STATE
    if (*metadata < 0.0f) {
#ifdef SHARED_QUERY
        const auto *initial = reinterpret_cast<const float *>(key);
        for (unsigned i = 0; i < value_tiles * 16; ++i) {
            aie::store_v(next_state + i * tile_elements, aie::load_v<64>(initial + i * tile_elements));
        }
#else
        constexpr unsigned half_tiles = value_tiles * 16 / 2;
        const auto *first = reinterpret_cast<const float *>(query);
        const auto *second = reinterpret_cast<const float *>(key);
        for (unsigned i = 0; i < half_tiles; ++i) {
            aie::store_v(next_state + i * tile_elements, aie::load_v<64>(first + i * tile_elements));
            aie::store_v(next_state + (half_tiles + i) * tile_elements,
                         aie::load_v<64>(second + i * tile_elements));
        }
#endif
        aie::set_rounding(saved_rounding);
        return;
    }
#elif !defined(STATE_FROM_INPUT)
    if (*metadata == 0.0f) {
        for (unsigned i = 0; i < value_tiles * 16; ++i) {
            aie::store_v(next_state + i * tile_elements, aie::zeros<float, tile_elements>());
        }
    }
#endif
#ifndef STREAM_READOUT
    result += static_cast<unsigned>(*metadata) * readout_elements;
#endif
    const auto *state = next_state;
#else
    const auto *state = reinterpret_cast<const StateElement *>(
        values + key_tiles * value_tiles * tile_elements);
#endif
#ifdef UPDATE_STATE
    const auto *decay = weights + block_steps * padded_key_rows;
#else
    const auto *decay = weights + query_tiles * key_tiles * tile_elements;
#endif
#endif
#endif
    for (unsigned m = 0; m < query_tiles; ++m) {
        const auto *q = query + m * depth_tiles * tile_elements;
#ifdef FUSED_READOUT
        auto *c = local_correlation;
#else
        auto *c = result + m * key_tiles * tile_elements;
#endif
#ifdef CAUSAL_CORRELATION
#ifdef UPDATE_STATE
        const auto *w = weights + m * 2 * padded_key_rows;
#else
        const auto *w = weights + m * key_tiles * tile_elements;
#endif
#else
        const float *w = nullptr;
#endif
        correlate_panels<true>(q, key, c, w);
#if MAMBA_BLOCK_STEPS == 4
        if (m == 1) {
            correlate_panels<false>(q, key + 2 * depth_tiles * tile_elements,
                                    c + 2 * tile_elements, w + 2 * weight_panel_stride);
        }
#else
#ifdef CAUSAL_CORRELATION
        if (m >= 2) {
#endif
            correlate_panels<true>(q, key + 2 * depth_tiles * tile_elements, c + 2 * tile_elements,
                                  w == nullptr ? nullptr : w + 2 * weight_panel_stride);
#ifdef CAUSAL_CORRELATION
        } else {
            if (m == 1) {
                correlate_panels<false>(q, key + 2 * depth_tiles * tile_elements, c + 2 * tile_elements,
                                       w + 2 * weight_panel_stride);
            } else {
                aie::store_v(c + 2 * tile_elements, aie::zeros<float, tile_elements>());
            }
            aie::store_v(c + 3 * tile_elements, aie::zeros<float, tile_elements>());
        }
        if (m == 3) {
#endif
            correlate_panels<false>(q, key + 4 * depth_tiles * tile_elements, c + 4 * tile_elements,
                                   w == nullptr ? nullptr : w + 4 * weight_panel_stride);
#ifdef CAUSAL_CORRELATION
        } else {
            aie::store_v(c + 4 * tile_elements, aie::zeros<float, tile_elements>());
        }
#endif
#endif
#ifdef FUSED_READOUT
#ifdef REDUCED_READOUT
#ifdef PAIR_INCOMING_STATE
        auto *readout = (m & 1) ? local_readout : deferred_readout;
#else
        auto *readout = local_readout;
#endif
#else
        auto *readout = result + m * value_tiles * tile_elements;
#endif
        readout_row(c, values, m + 2, readout);
#ifdef INCOMING_STATE
#ifndef PAIR_INCOMING_STATE
        add_incoming_state(q, state, decay + m * tile_elements, readout);
#endif
#endif
#ifdef REDUCED_READOUT
        const auto *gate = values + key_tiles * value_tiles * tile_elements;
#ifdef PAIR_INCOMING_STATE
        if (m & 1) {
            add_incoming_state_pair(query + (m - 1) * depth_tiles * tile_elements, q, state,
                                    decay + (m - 1) * tile_elements, decay + m * tile_elements,
                                    deferred_readout, local_readout);
            reduce_readout(deferred_readout, values, gate + (m - 1) * value_tiles * tile_elements,
                           metadata[1], m - 1, result + (m - 1) * 2 * VALUE_WIDTH);
            reduce_readout(local_readout, values, gate + m * value_tiles * tile_elements,
                           metadata[1], m, result + m * 2 * VALUE_WIDTH);
        }
#else
        reduce_readout(readout, values, gate + m * value_tiles * tile_elements,
                       metadata[1], m, result + m * 2 * VALUE_WIDTH);
#endif
#endif
#endif
    }
#ifdef UPDATE_STATE
    const auto *final_weights = weights + (block_steps - 1) * padded_key_rows;
#ifndef PERSISTENT_CHAIN
    auto *next_state = result + query_tiles * value_tiles * tile_elements;
#endif
    update_state(key, values, state, final_weights, decay + (query_tiles - 1) * tile_elements + 56,
                 next_state);
#endif
#else
    for (unsigned m = 0; m < query_tiles; ++m) {
        for (unsigned n = 0; n < key_tiles; ++n) {
#ifdef NATIVE_BFP
            aie::accum<accfloat, tile_elements> correlation = aie::zeros<accfloat, tile_elements>();
#else
            aie::mmul<8, 8, 8, bfloat16, bfloat16> correlation;
#endif
            for (unsigned pass = 0; pass < CORRELATION_PASSES; ++pass) {
                for (unsigned k = 0; k < depth_tiles; ++k) {
                    const auto q = aie::load_v<tile_elements>(query + (m * depth_tiles + k) * tile_elements);
                    const auto b = aie::load_v<tile_elements>(key + (n * depth_tiles + k) * tile_elements);
#ifdef NATIVE_BFP
                    const aie::accum<accfloat, tile_elements> q_float(q), b_float(b);
                    correlation = ::mac_8x8_8x8T(::to_v64bfp16ebs8(q_float),
                                                 ::to_v64bfp16ebs8(b_float), correlation);
#else
                    correlation.mac(q, aie::transpose(b, 8, 8));
#endif
                }
            }
            aie::store_v(result + (m * key_tiles + n) * tile_elements, correlation.to_vector<float>());
        }
    }
#endif
    aie::set_rounding(saved_rounding);
}

#ifdef SPLIT_QK_INPUT
extern "C" void mamba_split_qk(const bfloat16 *__restrict qk,
                                 const bfloat16 *__restrict sidecar,
#ifdef STREAM_READOUT
                                 float *__restrict resident_state,
#endif
                                 float *__restrict result) {
    constexpr unsigned query_elements = block_steps * 4 * 128;
    constexpr unsigned weight_elements = block_steps * (padded_key_rows + 32) + 16;
    const auto *weights = reinterpret_cast<const float *>(sidecar);
#ifdef ROUTED_RECURRENCE_FLOOR
    const auto *metadata = weights + weight_elements - 16;
    float marker = metadata[3];
#ifdef ROUTED_QK_FLOOR
    if (static_cast<float>(qk[0]) != metadata[0]) {
        marker = 0.0f;
    }
#endif
    for (unsigned offset = 0; offset < block_steps * VALUE_WIDTH; offset += 16) {
        aie::store_v(result + offset, aie::broadcast<float, 16>(marker));
    }
    if (metadata[0] == 0.0f) {
        for (unsigned offset = 0; offset < 128 * VALUE_WIDTH; offset += 16) {
            aie::store_v(resident_state + offset, aie::broadcast<float, 16>(-marker));
        }
    }
#else
    const auto *values = sidecar + 2 * weight_elements;
#ifdef PREPARE_PRIVATE_PANEL
    alignas(64) static bfloat16 prepared[(padded_key_rows + block_steps * 4) * VALUE_WIDTH];
#ifdef DIRECT_PRIVATE
    alignas(64) static bfloat16 input[(2 * block_steps + 1) * VALUE_WIDTH];
    const auto *metadata = weights + block_steps * (padded_key_rows + 32);
    const unsigned side = static_cast<unsigned>(metadata[2]);
    if (*metadata == 0.0f) {
        aie::store_v(input, aie::zeros<bfloat16, VALUE_WIDTH>());
    }
    const auto *projected = qk + (block_steps * 4 + padded_key_rows) * 128;
    for (unsigned token = 0; token < block_steps; ++token) {
        const auto *row = projected + (token * 4 + side) * VALUE_WIDTH;
        aie::store_v(input + (token + 1) * VALUE_WIDTH, aie::load_v<VALUE_WIDTH>(row + 2 * VALUE_WIDTH));
        aie::store_v(input + (token + block_steps + 1) * VALUE_WIDTH, aie::load_v<VALUE_WIDTH>(row));
    }
    mamba_prepare_v(input, reinterpret_cast<const float *>(values), prepared);
    aie::store_v(input, aie::load_v<VALUE_WIDTH>(input + block_steps * VALUE_WIDTH));
#else
    constexpr unsigned raw_elements = 17 * VALUE_WIDTH;
    mamba_prepare_v(values, reinterpret_cast<const float *>(values + raw_elements), prepared);
#endif
    values = prepared;
#endif
    mamba_block_correlation(qk, qk + query_elements, result, weights, values
#ifdef STREAM_READOUT
                            , resident_state
#endif
    );
#endif
}

#endif

#ifdef PACKED_HEAD_INPUT
#ifdef PACKED_PRIVATE_FIRST
extern "C" void mamba_packed_head_prefix(const bfloat16 *__restrict input, float *__restrict result) {
#else
extern "C" void mamba_packed_head(const bfloat16 *__restrict input, float *__restrict result) {
#endif
    // Q, compact gate rows, expanded decay and the block metadata share one panel.
    constexpr unsigned query_elements = 32 * 128 + 2 * (8 * 40 + 32 * 8) + 32;
#ifdef SHARE_KEY
#ifdef PREPARE_PRIVATE_PANEL
    constexpr unsigned raw_elements = 17 * VALUE_WIDTH;
    constexpr unsigned private_elements = raw_elements + 2 * 3 * 4 * VALUE_WIDTH;
#else
    constexpr unsigned private_elements = (40 + 32) * VALUE_WIDTH;
#endif
#ifdef PACKED_PRIVATE_FIRST
    const auto *query = input + private_elements;
#else
    const auto *query = input;
#endif
    const auto *private_data = query + query_elements;
#elif defined(PACKED_PRIVATE_FIRST)
    const auto *query = input + 2 * VALUE_WIDTH * 128;
    const auto *private_data = input;
#else
    const auto *query = input;
    const auto *private_data = input + query_elements;
#endif
#ifdef HEAD_DMA_FLOOR
    const auto *metadata = reinterpret_cast<const float *>(query + query_elements - 32);
    if (metadata[0] == 3.0f) {
        const auto sentinel = aie::broadcast<float, 32>(metadata[1]);
#ifdef HEAD_DMA_SHORT
        aie::store_v(result, sentinel);
#else
        for (unsigned i = 0; i < (32 + 128) * VALUE_WIDTH; i += 32) {
            aie::store_v(result + i, sentinel);
        }
#endif
    }
#else
#ifdef PREPARE_PRIVATE_PANEL
    const auto *raw =
#ifdef PACKED_PRIVATE_FIRST
        input;
#else
        private_data + 40 * 128;
#endif
    alignas(64) static bfloat16 prepared[(40 + 32) * VALUE_WIDTH];
    mamba_prepare_v(raw, reinterpret_cast<const float *>(raw + raw_elements), prepared);
    mamba_block_correlation(query, private_data, result, prepared);
#else
    mamba_block_correlation(query, private_data, result);
#endif
#endif
}
#endif
#endif // STREAM_STATE_ONLY
