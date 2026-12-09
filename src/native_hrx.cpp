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
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if (defined(OLALA_EXPERIMENT_AVX2_UNPACK) || defined(OLALA_EXPERIMENT_RESIDENT_A_SIMD)) && \
    defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace {
#if defined(OLALA_EXPERIMENT_AVX2_UNPACK) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
void unpack_bf16_avx2(const ggml_bf16_t *src, float *dst, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
        const auto bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(bits));
    }
    if (i < n) {
        ggml_bf16_to_fp32_row(src + i, dst + i, n - i);
    }
}
#endif

auto unpack_bf16() -> decltype(&ggml_bf16_to_fp32_row) {
#if defined(OLALA_EXPERIMENT_AVX2_UNPACK) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (std::getenv("OLALA_XDNA2_NATIVE_AVX2_UNPACK") && __builtin_cpu_supports("avx2")) {
        return unpack_bf16_avx2;
    }
#endif
    return ggml_bf16_to_fp32_row;
}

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

constexpr size_t mamba_weight_layer_bytes = 1536 * 7680 / 8 * 9;
constexpr size_t mamba_arena_layers = 29;
constexpr size_t mamba_layer_limit = 36;

struct WeightStorageStats {
    size_t allocations = 0;
    size_t bytes = 0;
    size_t dispatches = 0;
    size_t dispatch_bytes = 0;
    double allocation_us = 0;
    double read_us = 0;
    double staging_us = 0;
    double flush_us = 0;

    void report(const char * mode) const {
        std::fprintf(stderr,
            "Native XDNA 2 packed Mamba weights %s: BOs %zu bytes %zu dispatches %zu dispatch_bytes %zu "
            "allocate_us %.2f read_us %.2f staging_us %.2f flush_us %.2f\n",
            mode, allocations, bytes, dispatches, dispatch_bytes, allocation_us, read_us, staging_us, flush_us);
    }
};

class MambaWeightArena {
    using Clock = std::chrono::steady_clock;

    Buffer storage;
    struct Slice {
        size_t offset = 0;
        size_t length = 0;
        size_t dispatches = 0;
    };
    std::array<Slice, mamba_layer_limit> slices{};
    WeightStorageStats stats;

public:
    void load(hrx_stream_t stream, const char * payload, const char * index_path) {
        const size_t total = mamba_arena_layers * mamba_weight_layer_bytes;
        std::ifstream index(index_path);
        std::string version;
        size_t declared = 0;
        if (!(index >> version >> declared) || version != "olala-xdna2-mamba-shared-v1" || declared != total) {
            throw std::runtime_error("invalid Mamba weight arena index header");
        }
        for (size_t i = 0; i < mamba_arena_layers; ++i) {
            size_t layer, offset, length;
            if (!(index >> layer >> offset >> length) || layer >= slices.size() ||
                slices[layer].length || offset != i * mamba_weight_layer_bytes || length != mamba_weight_layer_bytes) {
                throw std::runtime_error("invalid Mamba weight arena index record " + std::to_string(i + 1));
            }
            slices[layer] = {offset, length, 0};
        }
        std::string excess;
        if (index >> excess || !index.eof()) {
            throw std::runtime_error("unexpected data at end of Mamba weight arena index");
        }
        std::ifstream data(payload, std::ios::binary | std::ios::ate);
        if (!data || data.tellg() != static_cast<std::streamoff>(total)) {
            throw std::runtime_error("invalid Mamba weight arena payload size");
        }
        data.seekg(0);
        const auto started = Clock::now();
        storage.allocate(stream, total);
        const auto allocated = Clock::now();
        if (!data.read(static_cast<char *>(storage.mapping), static_cast<std::streamsize>(total)) ||
            data.peek() != std::char_traits<char>::eof()) {
            throw std::runtime_error("could not read exact Mamba weight arena payload into the BO");
        }
        const auto loaded = Clock::now();
        storage.flush(total);
        const auto flushed = Clock::now();
        stats.allocations = 1;
        stats.bytes = total;
        stats.allocation_us = std::chrono::duration<double, std::micro>(allocated - started).count();
        stats.read_us = std::chrono::duration<double, std::micro>(loaded - allocated).count();
        stats.flush_us = std::chrono::duration<double, std::micro>(flushed - loaded).count();
    }

    hrx_buffer_ref_t binding(size_t layer) const {
        const auto & slice = slices.at(layer);
        if (!slice.length) {
            throw std::runtime_error("Mamba weight layer missing from arena index: " + std::to_string(layer));
        }
        return {storage.binding.buffer, slice.offset, slice.length};
    }

    void mark_dispatch(size_t layer) {
        auto & slice = slices.at(layer);
        ++slice.dispatches;
        ++stats.dispatches;
        stats.dispatch_bytes += slice.length;
    }

    void report() const {
        stats.report("arena");
        for (size_t layer = 0; layer < slices.size(); ++layer) {
            const auto & slice = slices[layer];
            if (slice.dispatches) {
                std::fprintf(stderr,
                    "Native XDNA 2 packed Mamba weight arena layer %zu: offset %zu length %zu dispatches %zu\n",
                    layer, slice.offset, slice.length, slice.dispatches);
            }
        }
    }
};

struct Runtime {
    hrx_device_t device = nullptr;
    hrx_stream_t stream = nullptr;
    bool initialized = false;
    std::unique_ptr<MambaWeightArena> weight_arena;
    WeightStorageStats packed_weight_stats;

    MambaWeightArena * mamba_weight_arena() {
        if (!weight_arena) {
            const auto * payload = std::getenv("OLALA_XDNA2_NATIVE_WEIGHT_ARENA");
            const auto * index = std::getenv("OLALA_XDNA2_NATIVE_WEIGHT_INDEX");
            if (!payload && !index) {
                return nullptr;
            }
            if (!payload || !index || !*payload || !*index) {
                throw std::runtime_error("Mamba weight arena needs both payload and index paths");
            }
            auto candidate = std::make_unique<MambaWeightArena>();
            candidate->load(stream, payload, index);
            weight_arena = std::move(candidate);
        }
        return weight_arena.get();
    }

    void open() {
        check(hrx_gpu_initialize(0), "initialize HRX");
        initialized = true;
        check(hrx_gpu_device_get(0, &device), "get NPU");
        check(hrx_stream_create(device, 0, &stream), "create stream");
    }
    ~Runtime() {
        if (weight_arena) {
            weight_arena->report();
            weight_arena.reset();
        }
        if (packed_weight_stats.allocations) {
            packed_weight_stats.report("per-layer");
        }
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

void pack_resident_mamba_a(const float * source, ggml_bf16_t * destination, size_t tokens) {
    constexpr size_t width = 1536;
    constexpr size_t tile_m = 64;
    const size_t slice_k = tokens == 256 ? 128 : 256;
    const size_t units = tokens / (4 * tile_m);
    constexpr size_t lanes = 8;
    alignas(64) ggml_bf16_t rows[lanes][256];
    for (size_t row = 0; row < 4; ++row) {
        for (size_t unit = 0; unit < units; ++unit) {
            const size_t token_base = ((row / 2) * (2 * units) + unit * 2 + row % 2) * tile_m;
            for (size_t k = 0; k < width; k += slice_k) {
                for (size_t band = 0; band < tile_m; band += lanes) {
                    for (size_t r = 0; r < lanes; ++r) {
                        ggml_fp32_to_bf16_row(source + (token_base + band + r) * width + k,
                                             rows[r], slice_k);
                    }
                    for (size_t offset = 0; offset < slice_k; offset += lanes) {
                        for (const auto & values : rows) {
                            std::memcpy(destination, values + offset, lanes * sizeof(ggml_bf16_t));
                            destination += lanes;
                        }
                    }
                }
            }
        }
    }
}

#if defined(OLALA_EXPERIMENT_RESIDENT_A_SIMD) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
bool fastflow_a_simd_enabled() {
    return std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A_SIMD") &&
        __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512vl");
}

__attribute__((target("avx512bf16,avx512vl")))
void convert_fastflow_a_simd(const float * source, ggml_bf16_t * destination, size_t count) {
    // All supported packed FastFlow activations have a size divisible by 32.
    for (size_t i = 0; i < count; i += 32) {
        const auto bf16 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(source + i + 16), _mm512_loadu_ps(source + i));
        std::memcpy(destination + i, &bf16, 32 * sizeof(ggml_bf16_t));
    }
}

__attribute__((target("avx512bf16,avx512vl")))
void pack_resident_mamba_a_simd(const float * source, ggml_bf16_t * destination, size_t tokens) {
    constexpr size_t width = 1536;
    constexpr size_t tile_m = 64;
    const size_t slice_k = tokens == 256 ? 128 : 256;
    const size_t units = tokens / (4 * tile_m);
    constexpr size_t lanes = 8;
    for (size_t row = 0; row < 4; ++row) {
        for (size_t unit = 0; unit < units; ++unit) {
            const size_t token_base = ((row / 2) * (2 * units) + unit * 2 + row % 2) * tile_m;
            for (size_t k = 0; k < width; k += slice_k) {
                for (size_t band = 0; band < tile_m; band += lanes) {
                    const auto * block = source + (token_base + band) * width + k;
                    for (size_t offset = 0; offset < slice_k; offset += lanes) {
                        for (size_t r = 0; r < lanes; ++r) {
                            const auto bf16 = _mm256_cvtneps_pbh(_mm256_loadu_ps(block + r * width + offset));
                            std::memcpy(destination, &bf16, lanes * sizeof(ggml_bf16_t));
                            destination += lanes;
                        }
                    }
                }
            }
        }
    }
}
#endif

void prepare_resident_mamba_a(const float * source, ggml_bf16_t * destination, size_t tokens) {
#if defined(OLALA_EXPERIMENT_RESIDENT_A_SIMD) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (fastflow_a_simd_enabled()) {
        pack_resident_mamba_a_simd(source, destination, tokens);
        return;
    }
#endif
    pack_resident_mamba_a(source, destination, tokens);
}

class Projection {
    Runtime & runtime;
    const char * name;
    size_t input_size;
    size_t output_size;
    size_t padded_size;
    bool resident_input;
    std::array<Program, 4> programs;
    std::array<Buffer, mamba_layer_limit> weights;
    std::array<bool, mamba_layer_limit> arena_used_layers{};
    Buffer input;
    Buffer output;
    std::vector<std::uint8_t> quantized;
    std::vector<float> unquantized;
    size_t resident = 0;
    size_t resident_weight_bytes = 0;
    size_t packed_short_dispatches = 0;
    double max_error = 0;
    std::array<double, 4> phase_us{};
    double weight_copy_us = 0.0;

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
    Projection(Runtime & runtime, const char * name, size_t inputs, size_t outputs, size_t padded,
               bool resident_input = false)
        : runtime(runtime), name(name), input_size(inputs), output_size(outputs), padded_size(padded),
          resident_input(resident_input) {}

    void run(const char * directory, const ggml_tensor * weight, const ggml_tensor * second,
             const float * activation,
             float * destination, size_t tokens, size_t layer, bool packed_bfp16 = false,
             ggml_bf16_t * bf16_destination = nullptr) {
        using Clock = std::chrono::steady_clock;
        const bool fixed_image = second && std::getenv("OLALA_XDNA2_SINGLE_IMAGE") && !packed_bfp16;
        const bool pad128 = second && packed_bfp16 && tokens == 128 &&
            std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_PAD128");
        const size_t capacity = fixed_image ? 512
            : pad128 ? 256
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
            const char * programs_directory = directory;
            if (second && packed_bfp16 && capacity == 128 && padded_size == 7680) {
                if (const char * shared = std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_SHARED_IMAGE")) {
                    programs_directory = shared;
                }
            }
            program.load(runtime.device, std::filesystem::path(programs_directory) /
                (std::string(name) + "-" + std::to_string(capacity)));
        }
        const bool arena_compatible = packed_bfp16 && second && input_size == 1536 && output_size == 7344 &&
            padded_size == 7680 && std::strcmp(name, "mamba-flm") == 0;
        auto * arena = arena_compatible ? runtime.mamba_weight_arena() : nullptr;
        const bool weight_profile = std::getenv("OLALA_XDNA2_WEIGHT_PROFILE") != nullptr;
        const bool packed_weight_profile = arena_compatible && weight_profile && !arena;
        auto & stored = weights.at(layer);
        if (!arena && !stored.mapping) {
            const size_t values = input_size * padded_size;
            const size_t bytes = packed_bfp16 ? values / 8 * 9 : values * sizeof(ggml_bf16_t);
            std::vector<char> packed_weights;
            const auto read_start = packed_weight_profile ? Clock::now() : Clock::time_point{};
            if (packed_bfp16) {
                const auto path = std::filesystem::path(directory) /
                    ("layer-" + std::to_string(layer) + ".bfp16");
                packed_weights = read_bytes(path);
                if (packed_weights.size() != bytes) {
                    throw std::runtime_error("invalid FastFlowLM weight file " + path.string());
                }
            }
            const auto allocated_start = packed_weight_profile ? Clock::now() : Clock::time_point{};
            stored.allocate(runtime.stream, bytes);
            const bool measure_copy = weight_profile;
            const auto copy_start = measure_copy ? Clock::now() : Clock::time_point{};
            if (packed_bfp16) {
                std::memcpy(stored.mapping, packed_weights.data(), bytes);
            } else if (!second && weight->type == GGML_TYPE_BF16 && output_size == padded_size) {
                std::memcpy(stored.mapping, weight->data, bytes);
            } else {
                auto * target = static_cast<ggml_bf16_t *>(stored.mapping);
                std::vector<float> row;
                size_t written = 0;
                for (const auto * matrix : {weight, second}) {
                    if (!matrix) {
                        continue;
                    }
                    if (matrix->type == GGML_TYPE_BF16 && ggml_is_contiguous(matrix)) {
                        const auto rows = static_cast<size_t>(matrix->ne[1]);
                        std::memcpy(target + written * input_size, matrix->data,
                            rows * input_size * sizeof(ggml_bf16_t));
                        written += rows;
                        continue;
                    }
                    row.resize(input_size);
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
            if (measure_copy) {
                weight_copy_us += std::chrono::duration<double, std::micro>(Clock::now() - copy_start).count();
            }
            const auto flush_start = packed_weight_profile ? Clock::now() : Clock::time_point{};
            stored.flush(bytes);
            if (packed_weight_profile) {
                auto & stats = runtime.packed_weight_stats;
                const auto flushed = Clock::now();
                ++stats.allocations;
                stats.bytes += bytes;
                stats.read_us += std::chrono::duration<double, std::micro>(allocated_start - read_start).count();
                stats.allocation_us += std::chrono::duration<double, std::micro>(copy_start - allocated_start).count();
                stats.staging_us += std::chrono::duration<double, std::micro>(flush_start - copy_start).count();
                stats.flush_us += std::chrono::duration<double, std::micro>(flushed - flush_start).count();
            }
            ++resident;
            resident_weight_bytes += bytes;
        }
        const auto weight_binding = arena ? arena->binding(layer) : stored.binding;
        if (arena && !arena_used_layers.at(layer)) {
            arena_used_layers[layer] = true;
            ++resident;
        }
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
        if (resident_input) {
            prepare_resident_mamba_a(activation, input_data, tokens);
        } else if (weight->type == GGML_TYPE_Q8_0 && std::getenv("OLALA_XDNA2_ACT_Q8")) {
            quantized.resize(ggml_row_size(GGML_TYPE_Q8_0, elements));
            unquantized.resize(elements);
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(activation, quantized.data(), elements);
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(quantized.data(), unquantized.data(), elements);
            ggml_fp32_to_bf16_row(unquantized.data(), input_data, elements);
#if defined(OLALA_EXPERIMENT_RESIDENT_A_SIMD) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        } else if (packed_bfp16 && elements % 32 == 0 && fastflow_a_simd_enabled()) {
            convert_fastflow_a_simd(activation, input_data, elements);
#endif
        } else {
            ggml_fp32_to_bf16_row(activation, input_data, elements);
        }
        std::memset(input_data + tokens * input_size, 0,
            (capacity - tokens) * input_size * sizeof(ggml_bf16_t));
        input.flush(a.length);
        mark(0);
        const std::array bindings = tokens == 1
            ? std::array{weight_binding, a, c}
            : std::array{a, weight_binding, c};
        const hrx_dispatch_config_t config{{1, 1, 1}, {1, 1, 1}, 0};
        check(hrx_stream_dispatch(runtime.stream, program.executable, program.ordinal, &config,
            nullptr, 0, bindings.data(), bindings.size(), HRX_DISPATCH_FLAG_NONE), "dispatch");
        check(hrx_stream_synchronize(runtime.stream), "synchronize");
        if (arena) {
            arena->mark_dispatch(layer);
        } else if (packed_weight_profile) {
            ++runtime.packed_weight_stats.dispatches;
            runtime.packed_weight_stats.dispatch_bytes += weight_binding.length;
        }
        mark(1);
        output.invalidate(c.length);
        mark(2);
        const auto * result = static_cast<const ggml_bf16_t *>(output.mapping);
        const auto unpack = unpack_bf16();
        const auto first_width = static_cast<size_t>(weight->ne[1]);
        if (bf16_destination && std::getenv("OLALA_XDNA2_EXPERIMENTAL_MAMBA_ROW_MAJOR")) {
            if (padded_size != 7680) {
                throw std::runtime_error("row-major Mamba output requires the N7680 image");
            }
            std::memcpy(bf16_destination, result, tokens * padded_size * sizeof(ggml_bf16_t));
        } else if (bf16_destination) {
            const auto second_width = static_cast<size_t>(second->ne[1]);
            auto * second_dst = bf16_destination + tokens * first_width;
            for (size_t i = 0; i < tokens; ++i) {
                std::memcpy(bf16_destination + i * first_width, result + i * padded_size,
                            first_width * sizeof(ggml_bf16_t));
                std::memcpy(second_dst + i * second_width, result + i * padded_size + first_width,
                            second_width * sizeof(ggml_bf16_t));
            }
        } else if (second) {
            const auto second_width = static_cast<size_t>(second->ne[1]);
            auto * second_dst = destination + tokens * first_width;
            for (size_t i = 0; i < tokens; ++i) {
                unpack(result + i * padded_size, destination + i * first_width, first_width);
                unpack(result + i * padded_size + first_width,
                    second_dst + i * second_width, second_width);
            }
        } else if (padded_size == output_size) {
            unpack(result, destination, tokens * output_size);
        } else {
            for (size_t i = 0; i < tokens; ++i) {
                unpack(result + i * padded_size, destination + i * output_size, output_size);
            }
        }
        mark(3);
        if (!bf16_destination && std::getenv("OLALA_XDNA2_NATIVE_VERIFY")) {
            verify(weight, activation, destination, tokens, first_width);
            if (second) {
                verify(second, activation, destination + tokens * first_width, tokens, second->ne[1]);
            }
        }
        ++program.dispatches;
        packed_short_dispatches += packed_bfp16 && tokens == 64;
    }

    ~Projection() {
        if (resident) {
            std::fprintf(stderr, "Native XDNA 2 %s: %zu resident layers, dispatches {1: %zu, 128: %zu, 256: %zu, 512: %zu}\n",
                name, resident, programs[0].dispatches, programs[1].dispatches,
                programs[2].dispatches, programs[3].dispatches);
            if (packed_short_dispatches) {
                std::fprintf(stderr, "Native XDNA 2 %s: %zu M64 dispatches on the M128 image\n",
                             name, packed_short_dispatches);
            }
            if (std::getenv("OLALA_XDNA2_NATIVE_VERIFY")) {
                std::fprintf(stderr, "Native XDNA 2 %s: max sampled relative L2 %.6g\n", name, max_error);
            }
            if (std::getenv("OLALA_XDNA2_WEIGHT_PROFILE")) {
                std::fprintf(stderr, "Native XDNA 2 %s: weight staging %.2f ms, %zu bytes resident\n",
                    name, weight_copy_us / 1000.0, resident_weight_bytes);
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

const char * packed_mamba_directory(size_t tokens) {
    if (tokens == 256 || (tokens == 64 && std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_SHORT128")) ||
        (tokens == 128 && (std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_PAD128") ||
                                      std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_EXACT128")))) {
        if (const char * directory = std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256")) {
            return directory;
        }
    }
    const size_t legacy_tokens = std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_M256") ? 256 : 512;
    return tokens == legacy_tokens ? std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16") : nullptr;
}

bool packed_mamba_weights(const ggml_tensor * weight, const ggml_tensor * second) {
    return second && second->type == GGML_TYPE_BF16 &&
        (weight->type == GGML_TYPE_BF16 ||
         (weight->type == GGML_TYPE_Q8_0 && std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_STATIC_Q8")));
}

Projection & packed_mamba_projection(Runtime & runtime, size_t tokens) {
    static Projection short_prefill(runtime, "mamba-flm", 1536, 7344, 7680);
    if (tokens == 256 || tokens == 128 || tokens == 64) {
        const char * short_directory = std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256");
        const char * full_directory = std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16");
        const bool shared = short_directory && full_directory &&
            std::strcmp(short_directory, full_directory) == 0 &&
            !std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A") &&
            !std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_COMPACT");
        if (short_directory && !shared) {
            return short_prefill;
        }
    }
    static Projection full(runtime, "mamba-flm", 1536, 7344, 7680);
    static Projection compact(runtime, "mamba-flm-compact", 1536, 7344, 7360);
    static Projection resident(runtime, "mamba-flm-resident-a", 1536, 7344, 7680, true);
    if (std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_RESIDENT_A")) {
        return resident;
    }
    return std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_COMPACT") ? compact : full;
}

class SharedExpert {
    using Clock = std::chrono::steady_clock;
    static constexpr size_t elements = 128 * 1536;
    static constexpr size_t activation_bytes = elements * sizeof(ggml_bf16_t);
    static constexpr size_t weight_bytes = 1536 * 1536 / 8 * 9;
    Runtime & runtime;
    Program up, down;
    Buffer input, intermediate, output;
    std::array<std::array<Buffer, 2>, 36> weights;
    bool pending = false;
    size_t dispatches = 0;
    size_t profiled = 0;
    size_t complete_at_join = 0;
    std::array<double, 4> phase_us{};

public:
    explicit SharedExpert(Runtime & runtime) : runtime(runtime) {}

    void submit(const std::filesystem::path & directory, const float * activation, size_t layer) {
        if (pending) {
            check(hrx_stream_wait(runtime.stream), "drain previous shared expert");
            pending = false;
        }
        if (!runtime.stream) {
            runtime.open();
        }
        if (!up.executable) {
            up.load(runtime.device, directory / "shared-up-128");
            down.load(runtime.device, directory / "shared-down-128");
            input.allocate(runtime.stream, activation_bytes);
            intermediate.allocate(runtime.stream, activation_bytes);
            output.allocate(runtime.stream, activation_bytes);
        }
        auto & layer_weights = weights.at(layer);
        for (size_t i = 0; i < layer_weights.size(); ++i) {
            auto & weight = layer_weights[i];
            if (!weight.mapping) {
                const auto data = read_bytes(directory /
                    ("layer-" + std::to_string(layer) + (i == 0 ? "-up.bfp16" : "-down.bfp16")));
                if (data.size() != weight_bytes) {
                    throw std::runtime_error("invalid FastFlowLM shared expert weights");
                }
                weight.allocate(runtime.stream, weight_bytes);
                std::memcpy(weight.mapping, data.data(), weight_bytes);
                weight.flush(weight_bytes);
            }
        }
        const bool profiling = std::getenv("OLALA_XDNA2_NATIVE_PROFILE") != nullptr;
        const auto start = profiling ? Clock::now() : Clock::time_point{};
        auto * converted = static_cast<ggml_bf16_t *>(input.mapping);
#if defined(OLALA_EXPERIMENT_RESIDENT_A_SIMD) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (fastflow_a_simd_enabled()) {
            convert_fastflow_a_simd(activation, converted, elements);
        } else
#endif
        {
            ggml_fp32_to_bf16_row(activation, converted, elements);
        }
        input.flush(activation_bytes);
        const auto prepared = profiling ? Clock::now() : Clock::time_point{};
        const hrx_dispatch_config_t config{{1, 1, 1}, {1, 1, 1}, 0};
        const std::array up_bindings{input.binding, layer_weights[0].binding, intermediate.binding};
        const std::array down_bindings{intermediate.binding, layer_weights[1].binding, output.binding};
        check(hrx_stream_dispatch(runtime.stream, up.executable, up.ordinal, &config, nullptr, 0,
            up_bindings.data(), up_bindings.size(), HRX_DISPATCH_FLAG_NONE), "record shared up");
        check(hrx_stream_dispatch(runtime.stream, down.executable, down.ordinal, &config, nullptr, 0,
            down_bindings.data(), down_bindings.size(), HRX_DISPATCH_FLAG_NONE), "record shared down");
        check(hrx_stream_flush(runtime.stream), "submit shared expert");
        pending = true;
        if (profiling) {
            phase_us[0] += std::chrono::duration<double, std::micro>(prepared - start).count();
            phase_us[1] += std::chrono::duration<double, std::micro>(Clock::now() - prepared).count();
        }
    }

    void collect(float * destination) {
        if (!pending) {
            throw std::runtime_error("shared expert collected without a submission");
        }
        const bool profiling = std::getenv("OLALA_XDNA2_NATIVE_PROFILE") != nullptr;
        if (profiling) {
            bool complete = false;
            check(hrx_stream_query(runtime.stream, &complete), "query shared expert before join");
            complete_at_join += complete;
        }
        const auto join_start = profiling ? Clock::now() : Clock::time_point{};
        check(hrx_stream_wait(runtime.stream), "join shared expert");
        const auto joined = profiling ? Clock::now() : Clock::time_point{};
        pending = false;
        output.invalidate(activation_bytes);
        unpack_bf16()(static_cast<const ggml_bf16_t *>(output.mapping), destination, elements);
        ++dispatches;
        if (profiling) {
            ++profiled;
            phase_us[2] += std::chrono::duration<double, std::micro>(joined - join_start).count();
            phase_us[3] += std::chrono::duration<double, std::micro>(Clock::now() - joined).count();
        }
    }

    ~SharedExpert() {
        if (pending) {
            hrx_status_ignore(hrx_stream_wait(runtime.stream));
        }
        if (dispatches) {
            std::fprintf(stderr, "Native XDNA 2 shared expert: %zu M128 chains\n", dispatches);
        }
        if (profiled) {
            std::fprintf(stderr,
                "Native XDNA 2 shared expert: us/chain input+flush %.2f record+submit %.2f wait %.2f read+expand %.2f ready at join %zu/%zu\n",
                phase_us[0] / profiled, phase_us[1] / profiled, phase_us[2] / profiled,
                phase_us[3] / profiled, complete_at_join, profiled);
        }
    }
};
}

extern "C" int olala_native_shared_expert(const char * directory, const float * activation,
    float * destination, size_t layer) {
    try {
        static SharedExpert shared(runtime_instance());
        if (activation) {
            shared.submit(directory, activation, layer);
        } else {
            shared.collect(destination);
        }
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "Native XDNA 2 shared expert: %s\n", error.what());
        return 1;
    }
}

extern "C" int olala_native_project_bf16(const char *, const ggml_tensor * weight, const ggml_tensor * second,
    const float * activation, void * destination, size_t tokens, size_t layer) {
    try {
        const char * packed = packed_mamba_directory(tokens);
        if (!packed || !packed_mamba_weights(weight, second)) {
            throw std::runtime_error("BF16 output requires the packed FastFlowLM projection at a configured token count");
        }
        packed_mamba_projection(runtime_instance(), tokens).run(packed, weight, second, activation, nullptr,
            tokens, layer, true, static_cast<ggml_bf16_t *>(destination));
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "Native XDNA 2: %s\n", error.what());
        return 1;
    }
}

extern "C" int olala_native_project_v2(const char * directory, const ggml_tensor * weight, const ggml_tensor * second,
    const float * activation, float * destination, size_t tokens, size_t layer) {
    try {
        auto & runtime = runtime_instance();
        static Projection latent(runtime, "latent", 384, 1536, 1536);
        static Projection mamba_static(runtime, "mamba-static", 1536, 6288, 6400);
        static Projection mamba_dynamic(runtime, "mamba-dynamic", 1536, 1056, 1152);
        static Projection mamba_fused(runtime, "mamba-fused", 1536, 7344, 7680);
        if (!second && tokens == 128 && weight->ne[0] == 3072 && weight->ne[1] == 1536) {
            const char * output_bundle = std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_MAMBA_OUT");
            if (!output_bundle) {
                throw std::runtime_error("missing FastFlowLM Mamba output bundle");
            }
            static Projection mixer_output(runtime, "mamba-flm-out", 3072, 1536, 1536);
            mixer_output.run(output_bundle, weight, nullptr, activation, destination, tokens, layer, true);
            return 0;
        }
        const char * packed = packed_mamba_directory(tokens);
        if (packed && packed_mamba_weights(weight, second)) {
            packed_mamba_projection(runtime, tokens).run(packed, weight, second, activation, destination, tokens, layer, true);
            return 0;
        }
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
