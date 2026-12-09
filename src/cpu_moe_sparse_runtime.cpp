// Experimental read-only sidecars for Olala's BF16 expert down projections.
#include <immintrin.h>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <fcntl.h>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

constexpr int inputs = 768;
constexpr int outputs = 384;
constexpr int experts = 256;
constexpr int tile_outputs = 64;
constexpr int first_layer = 28;
constexpr int layer_count = 8;
constexpr std::size_t expert_words = inputs * outputs;
constexpr std::size_t file_bytes = experts * expert_words * sizeof(uint16_t);

struct MappedLayer {
    std::once_flag once;
    std::once_flag discard_once;
    std::atomic<bool> decode_seen{false};
    const uint16_t * data = nullptr;

    ~MappedLayer() {
        if (data) {
            munmap(const_cast<uint16_t *>(data), file_bytes);
        }
    }

    void open(const char * directory, const char * name) {
        const auto path = std::filesystem::path(directory) / (std::string(name) + ".bf16");
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            return;
        }
        struct stat info {};
        if (fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_size == file_bytes) {
            void * mapped = mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
            if (mapped != MAP_FAILED) {
                data = static_cast<const uint16_t *>(mapped);
                std::fprintf(stderr, "OLALA_MOE_SPARSE mapped %s bytes=%zu\n", name, file_bytes);
            }
        }
        close(fd);
    }
};

std::array<MappedLayer, layer_count> layers;

MappedLayer * layer_for(const char * name) {
    int layer = -1;
    int name_length = 0;
    if (std::sscanf(name, "blk.%d.ffn_down_exps.weight%n", &layer, &name_length) != 1 ||
            name_length == 0 || name[name_length] != '\0' ||
            layer < first_layer || layer >= first_layer + layer_count) {
        return nullptr;
    }
    return &layers[layer - first_layer];
}

} // namespace

extern "C" const uint16_t * olala_moe_sparse_weights(const char * name, int expert) {
    const char * directory = std::getenv("OLALA_MOE_SPARSE_DIR");
    if (!directory || expert < 0 || expert >= experts) {
        return nullptr;
    }
    auto * entry = layer_for(name);
    if (!entry) {
        return nullptr;
    }
    std::call_once(entry->once, [&] { entry->open(directory, name); });
    return entry->data ? entry->data + expert * expert_words : nullptr;
}

extern "C" void olala_moe_sparse_release_original(const char * name, const void * original) {
    const char * model = std::getenv("OLALA_MOE_SPARSE_REPLACE_MODEL");
    if (!model) {
        return;
    }
    auto * entry = layer_for(name);
    if (!entry) {
        return;
    }
    std::call_once(entry->discard_once, [&] {
        const auto start = reinterpret_cast<std::uintptr_t>(original);
        const auto end = start + file_bytes;
        std::ifstream maps("/proc/self/maps");
        std::string line;
        while (std::getline(maps, line)) {
            std::uintptr_t lo = 0, hi = 0;
            char permissions[5] = {};
            int path_offset = 0;
            if (std::sscanf(line.c_str(), "%lx-%lx %4s %*x %*s %*u %n",
                        &lo, &hi, permissions, &path_offset) != 3 ||
                    !path_offset || permissions[0] != 'r' || permissions[1] != '-' ||
                    (permissions[3] != 'p' && permissions[3] != 's') ||
                    start < lo || end > hi ||
                    line.compare(path_offset, std::string::npos, model) != 0) {
                continue;
            }
            const long page = sysconf(_SC_PAGESIZE);
            if (page > 0) {
                const auto aligned_start = (start + page - 1) / page * page;
                const auto aligned_end = end / page * page;
                const auto length = aligned_end - aligned_start;
                if (madvise(reinterpret_cast<void *>(aligned_start), length, MADV_DONTNEED) == 0) {
                    std::fprintf(stderr, "OLALA_MOE_SPARSE released %s bytes=%zu\n", name, length);
                }
            }
            return;
        }
    });
}

extern "C" void olala_moe_sparse_note_decode(const char * name) {
    auto * entry = layer_for(name);
    if (entry && !entry->decode_seen.load(std::memory_order_relaxed) &&
            !entry->decode_seen.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "OLALA_MOE_SPARSE decoded %s\n", name);
    }
}

template<int vectors>
static void accumulate_outputs(const uint16_t * weights, const uint16_t * first,
                               const uint16_t * second, const int * selected, int count,
                               float * out_first, float * out_second, int row,
                               int first_lane = 0, int last_lane = vectors * 16) {
    const int tile = row / tile_outputs;
    const int offset = row % tile_outputs;
    const auto * panel = weights + tile * tile_outputs * inputs + 2 * offset;
    __m512 sum_first[vectors], sum_second[vectors];
    for (int group = 0; group < vectors; ++group) {
        sum_first[group] = sum_second[group] = _mm512_setzero_ps();
    }
    for (int i = 0; i < count; ++i) {
        const int k = selected[i];
        const uint32_t a = first[2 * k] | (uint32_t(first[2 * k + 1]) << 16);
        const auto first_pair = (__m512bh) _mm512_set1_epi32(static_cast<int>(a));
        const uint32_t b = second ? second[2 * k] | (uint32_t(second[2 * k + 1]) << 16) : 0;
        const auto second_pair = (__m512bh) _mm512_set1_epi32(static_cast<int>(b));
        for (int group = 0; group < vectors; ++group) {
            const auto v = (__m512bh) _mm512_loadu_si512(panel + 2 * tile_outputs * k + group * 32);
            sum_first[group] = _mm512_dpbf16_ps(sum_first[group], v, first_pair);
            if (second) {
                sum_second[group] = _mm512_dpbf16_ps(sum_second[group], v, second_pair);
            }
        }
    }
    if constexpr (vectors == 1) {
        const auto mask = static_cast<__mmask16>(((1u << last_lane) - 1) ^ ((1u << first_lane) - 1));
        _mm512_mask_storeu_ps(out_first + row, mask, sum_first[0]);
        if (second) {
            _mm512_mask_storeu_ps(out_second + row, mask, sum_second[0]);
        }
    } else {
        for (int group = 0; group < vectors; ++group) {
            _mm512_storeu_ps(out_first + row + group * 16, sum_first[group]);
            if (second) {
                _mm512_storeu_ps(out_second + row + group * 16, sum_second[group]);
            }
        }
    }
}

extern "C" int olala_moe_sparse_select_scalar(const uint16_t * first, const uint16_t * second,
                                               int * selected) {
    int count = 0;
    for (int k = 0; k < inputs / 2; ++k) {
        const int offset = 2 * k;
        uint16_t bits = first[offset] | first[offset + 1];
        if (second) {
            bits |= second[offset] | second[offset + 1];
        }
        if (bits & 0x7fff) {
            selected[count++] = k;
        }
    }
    return count;
}

extern "C" int olala_moe_sparse_select_simd(const uint16_t * first, const uint16_t * second,
                                             int * selected) {
    constexpr int lanes = 16;
    const auto offsets = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const auto magnitudes = _mm512_set1_epi32(0x7fff7fff);
    int count = 0;
    for (int k = 0; k < inputs / 2; k += lanes) {
        auto bits = _mm512_loadu_si512(first + 2 * k);
        if (second) {
            bits = _mm512_or_si512(bits, _mm512_loadu_si512(second + 2 * k));
        }
        const auto active = _mm512_test_epi32_mask(bits, magnitudes);
        const auto positions = _mm512_add_epi32(offsets, _mm512_set1_epi32(k));
        _mm512_mask_compressstoreu_epi32(selected + count, active, positions);
        count += __builtin_popcount(static_cast<unsigned>(active));
    }
    return count;
}

extern "C" void olala_moe_sparse_rows(const uint16_t * weights, const uint16_t * first,
                                      const uint16_t * second, float * out_first,
                                      float * out_second, int begin, int end) {
    static const bool simd_scan = std::getenv("OLALA_MOE_SPARSE_SIMD_SCAN") != nullptr;
    int selected[inputs / 2];
    const int count = simd_scan ? olala_moe_sparse_select_simd(first, second, selected)
                                : olala_moe_sparse_select_scalar(first, second, selected);
    for (int row = begin; row < end;) {
        if (row % tile_outputs == 0 && end - row >= tile_outputs) {
            accumulate_outputs<4>(weights, first, second, selected, count, out_first, out_second, row);
            row += tile_outputs;
        } else {
            const int vector_row = row / 16 * 16;
            const int next = end < vector_row + 16 ? end : vector_row + 16;
            accumulate_outputs<1>(weights, first, second, selected, count, out_first, out_second,
                                   vector_row, row - vector_row, next - vector_row);
            row = next;
        }
    }
}
