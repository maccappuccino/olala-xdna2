#pragma once

// Experimental local handoff for a single Olala sequence. GGML owns the
// recurrent row, including zeros, moves and forks. The worker receives a
// complete snapshot and only a successful dispatch is committed to that row.

#include "ggml.h"

#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unordered_map>
#include <unistd.h>

namespace olala_mamba_live {

constexpr std::int64_t tokens = 128;
constexpr std::int64_t width = 1536;
constexpr std::int64_t state_count = 48 * (64 * 128 + 4 * (128 + 64) + 32);
constexpr std::size_t activation_count = tokens * width;
constexpr std::uint32_t magic = 0x4f4c4d33;
constexpr std::uint32_t batch_magic = 0x4f420000;
constexpr std::size_t batch_activation_count = 512 * width;

inline const char * socket_path() {
    return std::getenv("OLALA_XDNA2_EXPERIMENTAL_MAMBA_MIXER");
}

inline bool local_wait_enabled() {
    const char * value = std::getenv("OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT");
    return value && std::strcmp(value, "1") == 0;
}

inline bool eligible_tokens(std::int64_t count) {
    const char * value = std::getenv("OLALA_XDNA2_EXPERIMENTAL_MAMBA_LARGE_BATCH");
    if (count == tokens) {
        return true;
    }
    return value && (std::strcmp(value, "512") == 0 ? count == 256 || count == 512
                                                    : std::strcmp(value, "256") == 0 && count == 256);
}

inline bool eligible_layer(int layer) {
    const char * socket = socket_path();
    if (!socket || !*socket) {
        return false;
    }
    const char * value = std::getenv("OLALA_XDNA2_EXPERIMENTAL_MAMBA_MIXER_LAYER_LIMIT");
    if (!value) {
        return true;
    }
    char * end = nullptr;
    const long limit = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || limit < 1 || limit > 36) {
        GGML_ABORT("Mamba mixer layer limit must be in [1, 36]");
    }
    return layer < limit;
}

inline void put_u32(unsigned char * out, std::uint32_t value) {
    for (unsigned byte = 0; byte < 4; ++byte) {
        out[byte] = static_cast<unsigned char>(value >> (8 * byte));
    }
}

class channel {
public:
    channel() {
        const char * mode = std::getenv("OLALA_XDNA2_EXPERIMENTAL_MAMBA_NATIVE_PROJECTIONS");
        batch = mode && std::strcmp(mode, "1") == 0;
        capacity = batch ? batch_activation_count : activation_count;
        mapping_bytes = 2 * (capacity + state_count) * sizeof(float);
        const char * address = socket_path();
        sockaddr_un peer{};
        if (!address || std::strlen(address) >= sizeof(peer.sun_path)) {
            GGML_ABORT("invalid local Mamba mixer socket path");
        }
        const std::string file = std::string(address) + ".bin";
        const int mapping_fd = ::open(file.c_str(), O_RDWR | O_CLOEXEC);
        if (mapping_fd < 0) {
            GGML_ABORT("opening Mamba mixer buffer '%s': %s", file.c_str(), std::strerror(errno));
        }
        struct stat info{};
        if (::fstat(mapping_fd, &info) < 0 || !S_ISREG(info.st_mode) ||
            info.st_size != static_cast<off_t>(mapping_bytes)) {
            ::close(mapping_fd);
            GGML_ABORT("invalid Mamba mixer buffer '%s'", file.c_str());
        }
        void * mapping = ::mmap(nullptr, mapping_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, mapping_fd, 0);
        const int map_error = errno;
        ::close(mapping_fd);
        if (mapping == MAP_FAILED) {
            GGML_ABORT("mapping Mamba mixer buffer: %s", std::strerror(map_error));
        }
        memory = static_cast<float *>(mapping);

        fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0) {
            GGML_ABORT("opening Mamba mixer socket: %s", std::strerror(errno));
        }
        peer.sun_family = AF_UNIX;
        std::memcpy(peer.sun_path, address, std::strlen(address) + 1);
        if (::connect(fd, reinterpret_cast<const sockaddr *>(&peer), sizeof(peer)) < 0) {
            GGML_ABORT("connecting Mamba mixer socket '%s': %s", address, std::strerror(errno));
        }
    }

    channel(const channel &) = delete;
    channel & operator=(const channel &) = delete;

    ~channel() {
        ::close(fd);
        ::munmap(memory, mapping_bytes);
    }

    void evaluate(const void * activation, const void * state, void * output, void * next,
                  std::uint32_t layer, std::uint32_t slot, std::uint32_t position, std::size_t count = tokens) {
        GGML_ASSERT(count * width <= capacity);
        const std::lock_guard<std::mutex> guard(mutex);
        using clock = std::chrono::steady_clock;
        static const bool budget = std::getenv("OLALA_XDNA2_EXPERIMENTAL_MAMBA_BUDGET") != nullptr;
        const auto start = budget ? clock::now() : clock::time_point{};
        const auto elements = count * width;
        std::memcpy(memory, activation, elements * sizeof(float));
        std::memcpy(memory + capacity, state, state_count * sizeof(float));
        const auto copied = budget ? clock::now() : clock::time_point{};
        std::array<unsigned char, 16> request{};
        put_u32(request.data(), batch ? batch_magic | static_cast<std::uint32_t>(count) : magic);
        put_u32(request.data() + 4, layer);
        put_u32(request.data() + 8, slot);
        put_u32(request.data() + 12, position);
        std::array<unsigned char, 4> reply{};
        transfer(request.data(), request.size(), true);
        transfer(reply.data(), reply.size(), false);
        if (reply != std::array<unsigned char, 4>{}) {
            GGML_ABORT("Mamba mixer worker rejected layer %u, source slot %u, position %u", layer, slot, position);
        }
        const auto replied = budget ? clock::now() : clock::time_point{};
        const float * result = memory + capacity + state_count;
        std::memcpy(output, result, elements * sizeof(float));
        std::memcpy(next, result + capacity, state_count * sizeof(float));
        if (budget) {
            const auto stop = clock::now();
            const auto ns = [](auto duration) {
                return static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count());
            };
            std::fprintf(stderr, "mamba-budget %u %u %u %lld %lld %lld\n", layer, slot, position,
                         ns(copied - start), ns(replied - copied), ns(stop - replied));
        }
    }

    bool accepts_batch() const {
        return batch;
    }

private:
    void transfer(unsigned char * bytes, std::size_t size, bool outgoing) const {
        while (size != 0) {
            const ssize_t count = outgoing ? ::send(fd, bytes, size, MSG_NOSIGNAL) : ::recv(fd, bytes, size, 0);
            if (count < 0 && errno == EINTR) {
                continue;
            }
            if (count <= 0) {
                GGML_ABORT("Mamba mixer worker connection stopped: %s",
                           count == 0 ? "end of stream" : std::strerror(errno));
            }
            bytes += count;
            size -= static_cast<std::size_t>(count);
        }
    }

    int fd = -1;
    float * memory = nullptr;
    std::size_t capacity = 0;
    std::size_t mapping_bytes = 0;
    bool batch = false;
    std::mutex mutex;
};

inline void evaluate(ggml_tensor * output, int thread, int, void * layer) {
    if (thread != 0) {
        return;
    }
    const auto * activation = output->src[0];
    const auto * states = output->src[1];
    const auto * ids = output->src[2];
    auto * next = output->src[3];
    const auto * positions = output->src[4];
    GGML_ASSERT(activation->type == GGML_TYPE_F32 && ggml_is_contiguous(activation));
    GGML_ASSERT(states->type == GGML_TYPE_F32 && states->ne[0] == state_count);
    GGML_ASSERT(next->type == GGML_TYPE_F32 && next->ne[0] == state_count && next->ne[1] == 1);
    GGML_ASSERT(states->nb[0] == sizeof(float) && next->nb[0] == sizeof(float));
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[0] == 1);
    const auto count = activation->ne[1];
    GGML_ASSERT(positions->type == GGML_TYPE_I32 && positions->ne[0] >= count);
    GGML_ASSERT(eligible_tokens(count));
    const auto id = *static_cast<const std::int32_t *>(ids->data);
    GGML_ASSERT(id >= 0 && id < states->ne[1]);
    const auto * position_data = static_cast<const std::int32_t *>(positions->data);
    const auto * source_row = static_cast<const char *>(states->data) + id * states->nb[1];
    static channel worker;
    const auto layer_id = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(layer));
    bool consecutive = worker.accepts_batch();
    if (consecutive) {
        for (std::int64_t start = tokens; start < count; start += tokens) {
            if (position_data[start] != position_data[0] + start) {
                consecutive = false;
                break;
            }
        }
    }
    if (count == tokens || consecutive) {
        worker.evaluate(activation->data, source_row, output->data, next->data,
                        layer_id, static_cast<std::uint32_t>(id), position_data[0], count);
        return;
    }

    // Keep GGML's graph batch intact and advance the same resident M128
    // image causally. Commit the GGML cache row after the last window.
    const auto * input_data = static_cast<const float *>(activation->data);
    auto * output_data = static_cast<float *>(output->data);
    const std::unique_ptr<float[]> staging(new float[state_count]);
    const void * state = source_row;
    for (std::int64_t start = 0; start < count; start += tokens) {
        void * target = start + tokens == count ? next->data : staging.get();
        worker.evaluate(input_data + start * width, state, output_data + start * width, target,
                        layer_id, static_cast<std::uint32_t>(id), position_data[start]);
        state = target;
    }
}

class local_node_wait {
public:
    template <typename Evaluate>
    void run(const ggml_tensor * node, int thread, int threads, Evaluate evaluate_node) {
        std::unique_lock<std::mutex> lock(mutex);
        auto & call = calls.try_emplace(node, threads).first->second;
        if (thread == 0) {
            lock.unlock();
            evaluate_node();
            lock.lock();
            call.finished = true;
            call.ready.notify_all();
        } else {
            call.ready.wait(lock, [&call] { return call.finished; });
        }

        // Keep completion visible even if a peer enters after the result is
        // ready. GGML's closing barrier prevents this tensor being evaluated
        // again before every participant has left this rendezvous.
        if (--call.remaining == 0) {
            calls.erase(node);
        }
    }

private:
    struct invocation {
        explicit invocation(int threads) : remaining(threads) {}
        int remaining;
        bool finished = false;
        std::condition_variable ready;
    };

    std::mutex mutex;
    std::unordered_map<const ggml_tensor *, invocation> calls;
};

inline void evaluate_local(ggml_tensor * output, int thread, int threads, void * layer) {
    if (threads == 1) {
        evaluate(output, thread, threads, layer);
        return;
    }
    static local_node_wait wait;
    wait.run(output, thread, threads, [&] { evaluate(output, thread, threads, layer); });
}

} // namespace olala_mamba_live
