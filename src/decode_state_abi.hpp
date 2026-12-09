#pragma once

#include <cstdint>

namespace olala_xdna2 {

struct DecodeHead {
    float * state;
    float * previous_key;
    float * previous_value;
    float * output;
    float alpha, beta, gamma;
    float key[4 * 128];
    float query[4 * 128];
    float value[4 * 64];
    float output_weight[4 * 64];
};

using DecodeStep = int (*)(const char *, int layer, std::int64_t position,
                           const void * state_identity, DecodeHead *);

}
