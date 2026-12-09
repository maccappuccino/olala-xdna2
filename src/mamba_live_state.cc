// FP32 GGML cache ABI to/from the M128 packed AIE state, including all boundary carries.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
constexpr int head_count = 48, value_width = 64, key_width = 128, rank = 4;
constexpr int angle_width = 32, fragment_width = 32, state_packet_width = 256;
constexpr int readout_records = 16, full_records = 32, carry_width = 640;
constexpr int fragment_words = full_records * state_packet_width;
constexpr int state_words = head_count * value_width * key_width;
constexpr int key_words = head_count * rank * key_width;
constexpr int value_words = head_count * rank * value_width;
constexpr int head_key_words = rank * key_width, head_value_words = rank * value_width;
constexpr int head_projection_stride = 131;

uint16_t narrow(float value) {
    const auto bits = std::bit_cast<uint32_t>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return uint16_t((bits >> 16) | 0x40);
    }
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

float widen(uint16_t word) {
    return std::bit_cast<float>(uint32_t(word) << 16);
}

int packed_index(int row, int column) {
    return ((row / 8) * (key_width / 8) + column / 8) * 64 + (row % 8) * 8 + column % 8;
}
}

extern "C" void olala_mamba_live_import(const float *ggml, int first_head, int heads,
                                       float *state, float *carry, uint16_t *values) {
    const float *keys = ggml + state_words;
    const float *old_v = keys + key_words;
    const float *angles = old_v + value_words;
    for (int local = 0; local < heads; ++local) {
        const int head = first_head + local;
        for (int side = 0; side < 2; ++side) {
            const float *source = ggml + (head * value_width + side * fragment_width) * key_width;
            auto *target = state + (local * 2 + side) * fragment_words + readout_records * state_packet_width;
            for (int y = 0; y < fragment_width; ++y) {
                for (int x = 0; x < key_width; ++x) {
                    target[packed_index(y, x)] = source[y * key_width + x];
                }
            }
        }
        auto *packed = carry + local * carry_width;
        for (int angle = 0; angle < angle_width; ++angle) {
            const float theta = angles[head * angle_width + angle];
            packed[angle] = std::cos(theta);
            packed[angle_width + angle] = std::sin(theta);
        }
        uint16_t key[head_key_words];
        for (int i = 0; i < head_key_words; ++i) {
            key[i] = narrow(keys[head * head_key_words + i]);
        }
        std::memcpy(packed + 2 * angle_width, key, sizeof(key));
        for (int i = 0; i < head_value_words; ++i) {
            values[head * head_value_words + i] = narrow(old_v[head * head_value_words + i]);
        }
    }
}

extern "C" void olala_mamba_live_export_strided(const float *state, const float *carry,
                                               const uint16_t *values, int first_head, int heads,
                                               float *ggml, int carry_stride) {
    auto *keys = ggml + state_words;
    auto *old_v = keys + key_words;
    auto *angles = old_v + value_words;
    for (int local = 0; local < heads; ++local) {
        const int head = first_head + local;
        for (int side = 0; side < 2; ++side) {
            const auto *source = state + (local * 2 + side) * fragment_words + readout_records * state_packet_width;
            auto *target = ggml + (head * value_width + side * fragment_width) * key_width;
            for (int y = 0; y < fragment_width; ++y) {
                for (int x = 0; x < key_width; ++x) {
                    target[y * key_width + x] = source[packed_index(y, x)];
                }
            }
        }
        const auto *packed = carry + local * carry_stride;
        for (int angle = 0; angle < angle_width; ++angle) {
            angles[head * angle_width + angle] = std::atan2(packed[angle_width + angle], packed[angle]);
        }
        uint16_t key[head_key_words];
        std::memcpy(key, packed + 2 * angle_width, sizeof(key));
        for (int i = 0; i < head_key_words; ++i) {
            keys[head * head_key_words + i] = widen(key[i]);
        }
        for (int i = 0; i < head_value_words; ++i) {
            old_v[head * head_value_words + i] = widen(values[head * head_value_words + i]);
        }
    }
}

extern "C" void olala_mamba_live_export(const float *state, const float *carry,
                                       const uint16_t *values, int first_head, int heads, float *ggml) {
    olala_mamba_live_export_strided(state, carry, values, first_head, heads, ggml, carry_width);
}

extern "C" void olala_mamba_live_tail(const uint16_t *projection_last_row, const float *mx,
                                     uint16_t *values) {
    for (int head = 0; head < head_count; ++head) {
        const auto *x = projection_last_row + head * head_projection_stride + value_width;
        for (int r = 0; r < rank; ++r) {
            for (int dim = 0; dim < value_width; ++dim) {
                const int index = (head * rank + r) * value_width + dim;
                values[index] = narrow(widen(x[dim]) * mx[index]);
            }
        }
    }
}
