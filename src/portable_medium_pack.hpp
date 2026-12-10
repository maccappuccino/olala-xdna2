// Port of IRON pack_b (Apache-2.0) and MLIR-AIE bfp.encode
// (Apache-2.0 WITH LLVM-exception), adapted for GGML BF16 inputs.
// SPDX-FileCopyrightText: Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "ggml.h"

namespace olala_medium {

constexpr std::size_t inputs = 1536;
constexpr std::size_t static_outputs = 6288;
constexpr std::size_t outputs = 7344;
constexpr std::size_t padded_outputs = 7680;
constexpr std::size_t packed_bytes = inputs * padded_outputs / 8 * 9;

inline unsigned exponent(std::uint16_t bits) {
    return (bits >> 7) & 0xffu;
}

inline void encode_block(const ggml_bf16_t * values, std::uint8_t * target) {
    unsigned shared = 0;
    for (unsigned lane = 0; lane < 8; ++lane) {
        shared = std::max(shared, exponent(values[lane].bits));
    }
    if (shared == 255) {
        throw std::runtime_error("MEDIUM projection weights must be finite");
    }
    target[0] = static_cast<std::uint8_t>(shared);
    for (unsigned lane = 0; lane < 8; ++lane) {
        const auto bits = values[lane].bits;
        const unsigned exp = exponent(bits);
        const unsigned distance = shared - exp;
        const bool negative = (bits & 0x8000u) != 0;
        int mantissa = negative && distance >= 32 ? -1 : 0;
        if (distance < 8) {
            const unsigned significant = (bits & 0x7fu) | (exp ? 0x80u : 0u);
            const unsigned divisor = 2u << distance;
            const unsigned magnitude = significant / divisor;
            const unsigned fraction = significant % divisor;
            const unsigned half = divisor / 2;
            const unsigned rounded = magnitude + (fraction > half || (fraction == half && (magnitude & 1u)));
            mantissa = negative ? -static_cast<int>(rounded) : static_cast<int>(std::min(rounded, 127u));
        }
        target[lane + 1] = static_cast<std::uint8_t>(mantissa);
    }
}

inline void pack(const ggml_bf16_t * static_weight, const ggml_bf16_t * dynamic_weight, std::uint8_t * output) {
    constexpr std::size_t tile_n = 64;
    constexpr std::size_t slice_k = 128;
    constexpr std::size_t block = 8;
    const ggml_bf16_t zeros[block]{};
    // IRON order is N tile, K panel/slice, N sub-block, K sub-block,
    // output lane, reduction lane. The K panel boundary is a slice boundary.
    for (std::size_t n_tile = 0; n_tile < padded_outputs; n_tile += tile_n) {
        for (std::size_t k_slice = 0; k_slice < inputs; k_slice += slice_k) {
            for (std::size_t n_block = 0; n_block < tile_n; n_block += block) {
                for (std::size_t k = k_slice; k < k_slice + slice_k; k += block) {
                    for (std::size_t lane = 0; lane < block; ++lane) {
                        const std::size_t n = n_tile + n_block + lane;
                        const auto * values = n < static_outputs ? static_weight + n * inputs + k
                            : n < outputs ? dynamic_weight + (n - static_outputs) * inputs + k : zeros;
                        encode_block(values, output);
                        output += block + 1;
                    }
                }
            }
        }
    }
}

} // namespace olala_medium
