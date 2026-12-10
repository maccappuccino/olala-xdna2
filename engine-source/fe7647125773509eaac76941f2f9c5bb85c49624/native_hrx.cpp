#include "ggml.h"
#include "ggml-cpu.h"
#include "decode_state_abi.hpp"
#include <hrx/hrx_amdxdna.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
#ifndef OLALA_DECODE_TILE_ROWS
#define OLALA_DECODE_TILE_ROWS 16
#endif
constexpr char entry_name[] = "MLIR_AIE";

void check(hrx_status_t status, const char * operation) {
    if (hrx_status_is_ok(status)) {
        return;
    }
    char * message = nullptr;
    size_t length = 0;
    hrx_status_ignore(hrx_status_to_string(status, &message, &length));
    std::string detail(message ? message : "", message ? length : 0);
    if (message) {
        hrx_status_free_message(message);
    }
    hrx_status_ignore(status);
    throw std::runtime_error(std::string(operation) + ": " + detail);
}

std::vector<char> read_bytes(const std::filesystem::path & path) {
    std::ifstream stream(path, std::ios::binary);
    std::vector<char> data((std::istreambuf_iterator<char>(stream)), {});
    if (data.empty()) {
        throw std::runtime_error("cannot load " + path.string());
    }
    return data;
}

struct Buffer {
    hrx_buffer_ref_t binding{};
    void * mapping = nullptr;

    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer & operator=(const Buffer &) = delete;
    ~Buffer() {
        if (binding.buffer) {
            hrx_buffer_release(binding.buffer);
        }
    }

    void allocate(hrx_stream_t stream, size_t bytes) {
        binding.length = bytes;
        check(hrx_buffer_allocate(stream, bytes,
            HRX_MEMORY_TYPE_HOST_VISIBLE | HRX_MEMORY_TYPE_HOST_CACHED | HRX_MEMORY_TYPE_DEVICE_VISIBLE,
            HRX_BUFFER_USAGE_DEFAULT | HRX_BUFFER_USAGE_MAPPING_PERSISTENT,
            &binding.buffer), "allocate");
        check(hrx_buffer_map_with_mode(binding.buffer, HRX_MAPPING_MODE_PERSISTENT,
            HRX_MAP_READ | HRX_MAP_WRITE, 0, bytes, &mapping), "map");
    }
    void flush(size_t bytes) const {
        check(hrx_buffer_flush_range(binding.buffer, 0, bytes), "flush");
    }
    void invalidate(size_t bytes) const {
        check(hrx_buffer_invalidate_range(binding.buffer, 0, bytes), "invalidate");
    }
};

struct Program {
    hrx_executable_t executable = nullptr;
    uint32_t ordinal = 0;
    size_t dispatches = 0;
    ~Program() {
        if (executable) {
            hrx_executable_release(executable);
        }
    }

    void load(hrx_device_t device, const std::filesystem::path & base) {
        const auto image = read_bytes(base.string() + ".xclbin");
        const auto instructions = read_bytes(base.string() + ".txn");
        const hrx_const_byte_span_t image_span{image.data(), image.size()};
        auto run = hrx_amdxdna_executable_run_default();
        run.transaction = {instructions.data(), instructions.size()};
        auto entry = hrx_amdxdna_executable_entry_point_default();
        entry.name = {entry_name, sizeof(entry_name) - 1};
        entry.runs = &run;
        entry.run_count = 1;
        auto params = hrx_amdxdna_executable_create_params_default();
        params.xclbins = &image_span;
        params.xclbin_count = 1;
        params.entry_points = &entry;
        params.entry_point_count = 1;
        check(hrx_amdxdna_executable_create(device, &params, &executable), "create executable");
        check(hrx_executable_lookup_export_by_name(executable, entry_name, &ordinal), "lookup export");
    }
};

struct Runtime {
    hrx_device_t device = nullptr;
    hrx_stream_t stream = nullptr;
    bool initialized = false;
    void open() {
        check(hrx_gpu_initialize(0), "initialize HRX");
        initialized = true;
        check(hrx_gpu_device_get(0, &device), "get NPU");
        check(hrx_stream_create(device, 0, &stream), "create stream");
    }
    ~Runtime() {
        if (stream) {
            hrx_stream_release(stream);
        }
        if (device) {
            hrx_device_release(device);
        }
        if (initialized) {
            hrx_status_ignore(hrx_gpu_shutdown());
        }
    }
};

Runtime & runtime_instance() {
    static Runtime runtime;
    return runtime;
}

class DecodeState {
    static constexpr int head_count = 48;
    static constexpr int rows = OLALA_DECODE_TILE_ROWS;
    static_assert(rows == 16 || rows == 32);
    static constexpr int tiles_per_head = 64 / rows;
    static constexpr int key = 128;
    static constexpr int rank = 4;
    static constexpr int state_width = rows * key;
    static constexpr int prev_key_width = rank * key;
    static constexpr int prev_value_width = rank * rows;
    static constexpr int state_size = state_width + prev_key_width + prev_value_width;
    static constexpr int base_input_size = 16 + 2 * prev_key_width + prev_value_width;
#ifdef OLALA_DECODE_EXTERNAL_GATES
    static constexpr int input_size = base_input_size + 2 * prev_value_width;
#else
    static constexpr int input_size = base_input_size;
#endif
    static constexpr int stride = state_size + prev_value_width;
    static constexpr int tiles = head_count * 64 / rows;

    struct LayerState {
        std::array<Buffer, 2> state;
        size_t active = 0;
        int64_t position = -1;
        const void * identity = nullptr;
    };

    Runtime & runtime;
    Program program;
    Buffer input;
    std::array<LayerState, 36> layers;
    size_t dispatches = 0;
    size_t reuses = 0;
    double max_relative_error = 0;
    std::array<double, 6> phase_us{};

public:
    explicit DecodeState(Runtime & runtime) : runtime(runtime) {}

    void run(const char * directory, int il, int64_t position, const void * identity,
             olala_xdna2::DecodeHead * heads) {
        const bool verify = std::getenv("OLALA_XDNA2_DECODE_VERIFY") != nullptr;
        std::vector<float> reference;
        if (verify) {
            for (int h = 0; h < head_count; ++h) {
                const auto & head = heads[h];
                for (int p = 0; p < 64; p += 17) {
                    float dots[rank]{};
                    for (int d = 0; d < key; ++d) {
                        float before = 0, after = 0;
                        for (int r = 0; r < rank; ++r) {
                            before += head.previous_key[r * key + d] * head.previous_value[r * 64 + p];
                            after += head.key[r * key + d] * head.value[r * 64 + p];
                        }
                        const float state = head.alpha * head.state[p * key + d] +
                            head.beta * before + head.gamma * after;
                        reference.push_back(state);
                        for (int r = 0; r < rank; ++r) {
                            dots[r] += state * head.query[r * key + d];
                        }
                    }
                    float value = head.output[p];
                    for (int r = 0; r < rank; ++r) {
                        value += dots[r] * head.output_weight[r * 64 + p];
                    }
                    reference.push_back(value);
                }
            }
        }
        if (!runtime.stream) {
            runtime.open();
        }
        if (!program.executable) {
            program.load(runtime.device, std::filesystem::path(directory) / "decode-state");
            input.allocate(runtime.stream, tiles * input_size * sizeof(float));
        }
        auto & layer = layers.at(il);
        for (auto & buffer : layer.state) {
            if (!buffer.mapping) {
                buffer.allocate(runtime.stream, tiles * stride * sizeof(float));
            }
        }
        auto & previous = layer.state[layer.active];
        auto & next = layer.state[1 - layer.active];
        const bool reuse = std::getenv("OLALA_XDNA2_KEEP_DECODE_STATE") &&
                           position > 0 && layer.position + 1 == position && layer.identity == identity;
        using Clock = std::chrono::steady_clock;
        const bool profiling = std::getenv("OLALA_XDNA2_DECODE_PROFILE") != nullptr;
        auto last = profiling ? Clock::now() : Clock::time_point{};
        const auto mark = [&](size_t phase) {
            if (profiling) {
                const auto now = Clock::now();
                phase_us[phase] += std::chrono::duration<double, std::micro>(now - last).count();
                last = now;
            }
        };
        auto * arguments = static_cast<float *>(input.mapping);
        auto * initial = static_cast<float *>(previous.mapping);
        for (int tile = 0; tile < tiles; ++tile) {
            const auto & head = heads[tile / tiles_per_head];
            const int p = (tile % tiles_per_head) * rows;
            auto * in = arguments + tile * input_size;
            auto * state = initial + tile * stride;
            in[0] = head.alpha;
            in[1] = head.beta;
            in[2] = head.gamma;
            std::memcpy(in + 16, head.key, sizeof(head.key));
            std::memcpy(in + 16 + prev_key_width + prev_value_width, head.query, sizeof(head.query));
            if (!reuse) {
                std::memcpy(state, head.state + p * key, state_width * sizeof(float));
                std::memcpy(state + state_width, head.previous_key, sizeof(head.key));
            }
            for (int r = 0; r < rank; ++r) {
                std::memcpy(in + 16 + prev_key_width + r * rows,
                    head.value + r * 64 + p, rows * sizeof(float));
                if (!reuse) {
                    std::memcpy(state + state_width + prev_key_width + r * rows,
                        head.previous_value + r * 64 + p, rows * sizeof(float));
                }
#ifdef OLALA_DECODE_EXTERNAL_GATES
                auto * prior = in + base_input_size + r * rows;
                auto * current = prior + prev_value_width;
                for (int i = 0; i < rows; ++i) {
                    prior[i] = head.beta * head.previous_value[r * 64 + p + i];
                    current[i] = head.gamma * head.value[r * 64 + p + i];
                }
#endif
            }
        }
        input.flush(input.binding.length);
        if (!reuse) {
            previous.flush(previous.binding.length);
        }
        mark(0);
        const std::array bindings{previous.binding, input.binding, next.binding};
        const hrx_dispatch_config_t config{{1, 1, 1}, {1, 1, 1}, 0};
        check(hrx_stream_dispatch(runtime.stream, program.executable, program.ordinal, &config,
            nullptr, 0, bindings.data(), bindings.size(), HRX_DISPATCH_FLAG_NONE), "decode dispatch");
        mark(1);
        if (profiling) {
            check(hrx_stream_flush(runtime.stream), "decode submit");
            mark(2);
            check(hrx_stream_wait(runtime.stream), "decode wait");
        } else {
            check(hrx_stream_synchronize(runtime.stream), "decode synchronize");
        }
        mark(3);
        next.invalidate(next.binding.length);
        mark(4);
        const auto * output = static_cast<const float *>(next.mapping);
        for (int tile = 0; tile < tiles; ++tile) {
            auto & head = heads[tile / tiles_per_head];
            const int p = (tile % tiles_per_head) * rows;
            const auto * data = output + tile * stride;
            // The CPU cache is canonical for prefill, resets and sequence migration.
            std::memcpy(head.state + p * key, data, state_width * sizeof(float));
            for (int r = 0; r < rank; ++r) {
                for (int v = 0; v < rows; ++v) {
                    head.output[p + v] += head.output_weight[r * 64 + p + v] *
                        data[state_size + r * rows + v];
                }
            }
            if (p == 0) {
                std::memcpy(head.previous_key, head.key, sizeof(head.key));
                std::memcpy(head.previous_value, head.value, sizeof(head.value));
            }
        }
        mark(5);
        layer.active = 1 - layer.active;
        layer.position = position;
        layer.identity = identity;
        ++dispatches;
        reuses += reuse;
        if (verify) {
            double error = 0, magnitude = 0;
            size_t i = 0;
            const auto compare = [&](float value) {
                const double expected = reference[i++];
                const double delta = expected - value;
                error += delta * delta;
                magnitude += expected * expected;
            };
            for (int h = 0; h < head_count; ++h) {
                for (int p = 0; p < 64; p += 17) {
                    for (int d = 0; d < key; ++d) {
                        compare(heads[h].state[p * key + d]);
                    }
                    compare(heads[h].output[p]);
                }
            }
            const double relative = std::sqrt(error / (magnitude + 1e-30));
            if (!(relative < 0.001)) {
                throw std::runtime_error("decode state relative L2 " + std::to_string(relative));
            }
            if (relative > max_relative_error) {
                max_relative_error = relative;
            }
        }
    }

    ~DecodeState() {
        if (dispatches) {
            std::fprintf(stderr, "Native XDNA 2 recurrence: %zu whole-layer steps, %zu persistent-state reuses\n",
                dispatches, reuses);
            if (std::getenv("OLALA_XDNA2_DECODE_VERIFY")) {
                std::fprintf(stderr, "Native XDNA 2 recurrence: max sampled relative L2 %.6g\n", max_relative_error);
            }
            if (std::getenv("OLALA_XDNA2_DECODE_PROFILE")) {
                std::fprintf(stderr,
                    "Native XDNA 2 recurrence: us/step pack+flush %.2f record %.2f submit %.2f wait %.2f invalidate %.2f mirror+reduce %.2f\n",
                    phase_us[0] / dispatches, phase_us[1] / dispatches, phase_us[2] / dispatches,
                    phase_us[3] / dispatches, phase_us[4] / dispatches, phase_us[5] / dispatches);
            }
        }
    }
};

class Projection {
    Runtime & runtime;
    const char * name;
    size_t input_size;
    size_t output_size;
    size_t padded_size;
    std::array<Program, 4> programs;
    std::array<Buffer, 36> weights;
    Buffer input;
    Buffer output;
    std::vector<std::uint8_t> quantized;
    std::vector<float> unquantized;
    size_t resident = 0;
    double max_error = 0;
    std::array<double, 4> phase_us{};

    void verify(const ggml_tensor * weight, const float * activation,
                const float * destination, size_t tokens, size_t width) {
        std::vector<float> row(input_size);
        const auto dequantize = ggml_get_type_traits(weight->type)->to_float;
        double error = 0;
        double reference = 0;
        for (size_t i = 0; i < width; i += 29) {
            const auto * raw = static_cast<const char *>(weight->data) + i * weight->nb[1];
            if (weight->type == GGML_TYPE_BF16) {
                ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(raw), row.data(), input_size);
            } else {
                dequantize(raw, row.data(), input_size);
            }
            for (size_t t = 0; t < tokens; t += tokens == 1 ? 1 : tokens - 1) {
                double expected = 0;
                for (size_t k = 0; k < input_size; ++k) {
                    expected += static_cast<double>(row[k]) * activation[t * input_size + k];
                }
                const double delta = expected - destination[t * width + i];
                error += delta * delta;
                reference += expected * expected;
            }
        }
        const double relative = std::sqrt(error / (reference + 1e-30));
        if (!(relative < 0.01)) {
            throw std::runtime_error(std::string(name) + " sampled relative L2 " +
                                     std::to_string(relative) + " exceeds 1%");
        }
        if (relative > max_error) {
            max_error = relative;
        }
    }

public:
    Projection(Runtime & runtime, const char * name, size_t inputs, size_t outputs, size_t padded)
        : runtime(runtime), name(name), input_size(inputs), output_size(outputs), padded_size(padded) {}

    void run(const char * directory, const ggml_tensor * weight, const ggml_tensor * second,
             const float * activation,
             float * destination, size_t tokens, size_t layer) {
        const bool fixed_image = second && std::getenv("OLALA_XDNA2_SINGLE_IMAGE");
        const size_t capacity = fixed_image ? 512
            : tokens == 1 ? 1 : tokens <= 128 ? 128 : tokens <= 256 ? 256 : 512;
        auto & program = programs[capacity == 1 ? 0 : capacity == 128 ? 1 : capacity == 256 ? 2 : 3];
        if (!runtime.stream) {
            runtime.open();
        }
        if (!input.mapping) {
            input.allocate(runtime.stream, 512 * input_size * sizeof(ggml_bf16_t));
            output.allocate(runtime.stream, 512 * padded_size * sizeof(ggml_bf16_t));
        }
        if (!program.executable) {
            program.load(runtime.device, std::filesystem::path(directory) /
                (std::string(name) + "-" + std::to_string(capacity)));
        }
        auto & stored = weights.at(layer);
        if (!stored.mapping) {
            const size_t bytes = input_size * padded_size * sizeof(ggml_bf16_t);
            stored.allocate(runtime.stream, bytes);
            if (weight->type == GGML_TYPE_BF16 && output_size == padded_size) {
                std::memcpy(stored.mapping, weight->data, bytes);
            } else {
                auto * target = static_cast<ggml_bf16_t *>(stored.mapping);
                std::vector<float> row(input_size);
                size_t written = 0;
                for (const auto * matrix : {weight, second}) {
                    if (!matrix) {
                        continue;
                    }
                    const auto from_quantized = ggml_get_type_traits(matrix->type)->to_float;
                    for (int64_t i = 0; i < matrix->ne[1]; ++i) {
                        from_quantized(static_cast<const char *>(matrix->data) + i * matrix->nb[1],
                            row.data(), input_size);
                        ggml_fp32_to_bf16_row(row.data(), target + written * input_size, input_size);
                        ++written;
                    }
                }
                std::memset(target + written * input_size, 0,
                    (padded_size - written) * input_size * sizeof(ggml_bf16_t));
            }
            stored.flush(bytes);
            ++resident;
        }
        using Clock = std::chrono::steady_clock;
        const bool profiling = std::getenv("OLALA_XDNA2_NATIVE_PROFILE") != nullptr;
        auto last = profiling ? Clock::now() : Clock::time_point{};
        const auto mark = [&](size_t phase) {
            if (profiling) {
                const auto now = Clock::now();
                phase_us[phase] += std::chrono::duration<double, std::micro>(now - last).count();
                last = now;
            }
        };
        auto a = input.binding;
        auto c = output.binding;
        a.length = capacity * input_size * sizeof(ggml_bf16_t);
        c.length = capacity * padded_size * sizeof(ggml_bf16_t);
        auto * input_data = static_cast<ggml_bf16_t *>(input.mapping);
        const auto elements = tokens * input_size;
        if (weight->type == GGML_TYPE_Q8_0 && std::getenv("OLALA_XDNA2_ACT_Q8")) {
            quantized.resize(ggml_row_size(GGML_TYPE_Q8_0, elements));
            unquantized.resize(elements);
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(activation, quantized.data(), elements);
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(quantized.data(), unquantized.data(), elements);
            ggml_fp32_to_bf16_row(unquantized.data(), input_data, elements);
        } else {
            ggml_fp32_to_bf16_row(activation, input_data, elements);
        }
        std::memset(input_data + tokens * input_size, 0,
            (capacity - tokens) * input_size * sizeof(ggml_bf16_t));
        input.flush(a.length);
        mark(0);
        const std::array bindings = tokens == 1
            ? std::array{stored.binding, a, c}
            : std::array{a, stored.binding, c};
        const hrx_dispatch_config_t config{{1, 1, 1}, {1, 1, 1}, 0};
        check(hrx_stream_dispatch(runtime.stream, program.executable, program.ordinal, &config,
            nullptr, 0, bindings.data(), bindings.size(), HRX_DISPATCH_FLAG_NONE), "dispatch");
        check(hrx_stream_synchronize(runtime.stream), "synchronize");
        mark(1);
        output.invalidate(c.length);
        mark(2);
        const auto * result = static_cast<const ggml_bf16_t *>(output.mapping);
        const auto first_width = static_cast<size_t>(weight->ne[1]);
        if (second) {
            const auto second_width = static_cast<size_t>(second->ne[1]);
            auto * second_dst = destination + tokens * first_width;
            for (size_t i = 0; i < tokens; ++i) {
                ggml_bf16_to_fp32_row(result + i * padded_size, destination + i * first_width, first_width);
                ggml_bf16_to_fp32_row(result + i * padded_size + first_width,
                    second_dst + i * second_width, second_width);
            }
        } else if (padded_size == output_size) {
            ggml_bf16_to_fp32_row(result, destination, tokens * output_size);
        } else {
            for (size_t i = 0; i < tokens; ++i) {
                ggml_bf16_to_fp32_row(result + i * padded_size, destination + i * output_size, output_size);
            }
        }
        mark(3);
        if (std::getenv("OLALA_XDNA2_NATIVE_VERIFY")) {
            verify(weight, activation, destination, tokens, first_width);
            if (second) {
                verify(second, activation, destination + tokens * first_width, tokens, second->ne[1]);
            }
        }
        ++program.dispatches;
    }

    ~Projection() {
        if (resident) {
            std::fprintf(stderr, "Native XDNA 2 %s: %zu resident layers, dispatches {1: %zu, 128: %zu, 256: %zu, 512: %zu}\n",
                name, resident, programs[0].dispatches, programs[1].dispatches,
                programs[2].dispatches, programs[3].dispatches);
            if (std::getenv("OLALA_XDNA2_NATIVE_VERIFY")) {
                std::fprintf(stderr, "Native XDNA 2 %s: max sampled relative L2 %.6g\n", name, max_error);
            }
            if (std::getenv("OLALA_XDNA2_NATIVE_PROFILE")) {
                size_t total = 0;
                for (const auto & program : programs) {
                    total += program.dispatches;
                }
                if (total) {
                    std::fprintf(stderr,
                        "Native XDNA 2 %s: us/dispatch input+flush %.2f schedule+wait %.2f invalidate %.2f unpack %.2f\n",
                        name, phase_us[0] / total, phase_us[1] / total,
                        phase_us[2] / total, phase_us[3] / total);
                }
            }
        }
    }
};
}

extern "C" int olala_native_project_v2(const char * directory, const ggml_tensor * weight, const ggml_tensor * second,
    const float * activation, float * destination, size_t tokens, size_t layer) {
    try {
        auto & runtime = runtime_instance();
        static Projection latent(runtime, "latent", 384, 1536, 1536);
        static Projection mamba_static(runtime, "mamba-static", 1536, 6288, 6400);
        static Projection mamba_dynamic(runtime, "mamba-dynamic", 1536, 1056, 1152);
        static Projection mamba_fused(runtime, "mamba-fused", 1536, 7344, 7680);
        auto & projection = second ? mamba_fused : weight->ne[0] == 384 ? latent
            : weight->ne[1] == 6288 ? mamba_static : mamba_dynamic;
        projection.run(directory, weight, second, activation, destination, tokens, layer);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "Native XDNA 2: %s\n", error.what());
        return 1;
    }
}

extern "C" int olala_native_decode_state(const char * directory, int layer, int64_t position,
    const void * identity, olala_xdna2::DecodeHead * heads) {
    try {
        static DecodeState decode(runtime_instance());
        decode.run(directory, layer, position, identity, heads);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "Native XDNA 2 recurrence: %s\n", error.what());
        return 1;
    }
}
