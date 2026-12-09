#include "llama.h"

#include <algorithm>
#include <barrier>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <latch>
#include <memory>
#include <mutex>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

namespace {
constexpr int prompt_tokens = 512;
constexpr int seed_tokens = 64;
constexpr int sequences = 2;

std::int64_t monotonic_ns() {
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) {
        throw std::runtime_error("clock_gettime");
    }
    return ts.tv_sec * INT64_C(1000000000) + ts.tv_nsec;
}

std::vector<int> cpu_list(const char *arg) {
    std::istringstream input(arg);
    std::vector<int> result;
    for (std::string value; std::getline(input, value, ',');) {
        size_t parsed = 0;
        const int cpu = std::stoi(value, &parsed);
        if (parsed != value.size() || cpu < 0 || cpu >= CPU_SETSIZE ||
            std::find(result.begin(), result.end(), cpu) != result.end()) {
            throw std::runtime_error("invalid CPU list");
        }
        result.push_back(cpu);
    }
    if (result.empty()) {
        throw std::runtime_error("empty CPU list");
    }
    return result;
}

void pin(const std::vector<int> &cpus) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int cpu : cpus) {
        CPU_SET(cpu, &set);
    }
    if (sched_setaffinity(0, sizeof(set), &set)) {
        throw std::runtime_error("sched_setaffinity");
    }
}

std::vector<llama_token> prompt(const llama_vocab *vocab, const std::string &text, int count) {
    std::string repeated;
    for (int i = 0; i < count; ++i) {
        repeated += text;
        repeated += '\n';
    }
    int capacity = -llama_tokenize(vocab, repeated.data(), repeated.size(), nullptr, 0, true, false);
    if (capacity < count) {
        throw std::runtime_error("tokenize length");
    }
    std::vector<llama_token> tokens(capacity);
    if (llama_tokenize(vocab, repeated.data(), repeated.size(), tokens.data(), capacity, true, false) != capacity) {
        throw std::runtime_error("tokenize result");
    }
    tokens.resize(count);
    return tokens;
}

using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
using Batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;

Context context(llama_model *model, int threads, int n_seq_max, int ubatch = prompt_tokens) {
    auto params = llama_context_default_params();
    params.n_ctx = 1024;
    params.n_batch = prompt_tokens;
    params.n_ubatch = ubatch;
    params.n_seq_max = n_seq_max;
    params.n_threads = threads;
    params.n_threads_batch = threads;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.kv_unified = false;
    Context ctx(llama_init_from_model(model, params), llama_free);
    if (!ctx) {
        throw std::runtime_error("llama_init_from_model");
    }
    return ctx;
}

void append(llama_batch_ext *batch, int sequence, llama_token token, llama_pos pos, bool logits) {
    const int entry = llama_batch_ext_add_token(batch, sequence, token);
    if (entry < 0 || !llama_batch_ext_set_pos(batch, entry, &pos) ||
        !llama_batch_ext_set_output_logits(batch, entry, logits)) {
        throw std::runtime_error("construct batch");
    }
}

void process(llama_context *ctx, llama_batch_ext *batch) {
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        throw std::runtime_error("llama_process");
    }
    llama_synchronize(ctx);
}

llama_token greedy(llama_context *ctx, int index, int vocab) {
    const float *logits = llama_get_logits_ith(ctx, index);
    if (!logits) {
        throw std::runtime_error("missing logits");
    }
    const auto *best = std::max_element(logits, logits + vocab);
    if (!std::isfinite(*best)) {
        throw std::runtime_error("nonfinite logits");
    }
    return static_cast<llama_token>(best - logits);
}

void load_prompt(llama_context *ctx, llama_batch_ext *batch, const std::vector<llama_token> &tokens,
                 int sequence) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < static_cast<int>(tokens.size()); ++i) {
        append(batch, sequence, tokens[i], i, i + 1 == static_cast<int>(tokens.size()));
    }
    process(ctx, batch);
}

long peak_rss_kib() {
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);) {
        if (line.rfind("VmHWM:", 0) == 0) {
            return std::stol(line.substr(6));
        }
    }
    return -1;
}

template<typename T>
void json_array(const std::vector<T> &values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) {
            std::cout << ',';
        }
        std::cout << values[i];
    }
    std::cout << ']';
}
}

int main(int argc, char **argv) {
    try {
        if (argc < 10 || argc > 13) {
            throw std::runtime_error("usage: model serial|overlap prefill_cpus decode_cpus batch steps reps logits single|split|batched [prefill_ubatch [prefill_lead [decode_window_ms]]]");
        }
        const std::string mode(argv[2]);
        const bool overlap = mode == "overlap";
        const auto prefill_cpus = cpu_list(argv[3]);
        const auto decode_cpus = cpu_list(argv[4]);
        const int batch_size = std::stoi(argv[5]);
        const int steps = std::stoi(argv[6]);
        const int repetitions = std::stoi(argv[7]);
        const std::string prefill_mode(argv[9]);
        const int prefill_ubatch = argc >= 11 ? std::stoi(argv[10]) : prompt_tokens;
        const int prefill_lead = argc >= 12 ? std::stoi(argv[11]) : 0;
        const int decode_window_ms = argc == 13 ? std::stoi(argv[12]) : 0;
        const int n_prefills = prefill_mode == "single" ? 1 : 2;
        if ((mode != "serial" && !overlap) || batch_size < 1 || batch_size > sequences ||
            steps < 1 || steps > 384 || repetitions < 1 || prefill_ubatch < 1 || prefill_ubatch > prompt_tokens ||
            (prefill_mode != "single" && prefill_mode != "split" && prefill_mode != "batched")) {
            throw std::runtime_error("invalid workload");
        }
        if (prefill_lead < 0 ||
            (prefill_lead > 0 && (prefill_mode != "single" || prefill_lead >= prompt_tokens / prefill_ubatch))) {
            throw std::runtime_error("invalid number of prefill batches before decode");
        }
        if (decode_window_ms < 0 || (decode_window_ms > 0 && (prefill_lead || prefill_mode != "single"))) {
            throw std::runtime_error("decode window requires a single prefill without a prefill lead");
        }
        if (overlap) {
            for (int cpu : prefill_cpus) {
                if (std::find(decode_cpus.begin(), decode_cpus.end(), cpu) != decode_cpus.end()) {
                    throw std::runtime_error("prefill and decode CPU masks overlap");
                }
            }
        } else if (prefill_cpus != decode_cpus) {
            throw std::runtime_error("serial mode requires the same CPU set for both phases");
        }
        llama_backend_init();
        llama_log_set([](ggml_log_level level, const char *text, void *) {
            if (level >= GGML_LOG_LEVEL_WARN) {
                std::cerr << text;
            }
        }, nullptr);
        auto params = llama_model_default_params();
        params.n_gpu_layers = 0;
        params.use_extra_bufts = false;
        Model model(llama_model_load_from_file(argv[1], params), llama_model_free);
        if (!model) {
            throw std::runtime_error("llama_model_load_from_file");
        }
        const auto *vocab = llama_model_get_vocab(model.get());
        const int n_vocab = llama_vocab_n_tokens(vocab);
        std::vector<std::vector<llama_token>> prefill_prompts = {
            prompt(vocab, "A long-context benchmark measures how input length changes inference.", prompt_tokens / n_prefills),
        };
        if (n_prefills == 2) {
            prefill_prompts.push_back(prompt(vocab, "Le serveur traite plusieurs requêtes dans la même fenêtre.",
                                            prompt_tokens / n_prefills));
        }
        const std::vector<std::vector<llama_token>> seeds = {
            prompt(vocab, "A recipe for bread begins with flour, water, salt and yeast.", seed_tokens),
            prompt(vocab, "Explique en français la différence entre latitude et longitude.", seed_tokens),
        };
        auto prefill = context(model.get(), prefill_cpus.size(), n_prefills, prefill_ubatch);
        auto decode = context(model.get(), decode_cpus.size(), sequences);
        Batch prefill_batch(llama_batch_ext_init(prefill.get()), llama_batch_ext_free);
        Batch decode_batch(llama_batch_ext_init(decode.get()), llama_batch_ext_free);
        if (!prefill_batch || !decode_batch) {
            throw std::runtime_error("llama_batch_ext_init");
        }
        pin(decode_cpus);
        for (int rep = 0; rep <= repetitions; ++rep) {
            llama_memory_clear(llama_get_memory(prefill.get()), false);
            llama_memory_clear(llama_get_memory(decode.get()), false);
            std::vector<llama_token> next(sequences);
            for (int seq = 0; seq < sequences; ++seq) {
                load_prompt(decode.get(), decode_batch.get(), seeds[seq], seq);
                next[seq] = greedy(decode.get(), -1, n_vocab);
            }
            std::int64_t prefill_start = 0, prefill_end = 0;
            std::vector<std::int64_t> prefill_ready(n_prefills);
            std::vector<float> prefill_logits(rep == 1 ? n_vocab * n_prefills : 0);
            auto save_logits = [&](int slot, int batch_index) {
                if (rep == 1) {
                    const auto *logits = llama_get_logits_ith(prefill.get(), batch_index);
                    if (!logits) {
                        throw std::runtime_error("missing prefill logits");
                    }
                    std::copy_n(logits, n_vocab, prefill_logits.data() + slot * n_vocab);
                }
            };
            std::latch decode_ready(1);
            std::mutex progress_mutex;
            std::condition_variable_any progress;
            std::int64_t last_decode = 0;
            bool decode_done = false;
            int deferred_batches = 0;
            std::int64_t deferred_ns = 0;
            bool decode_released = false;
            auto release_decode = [&] {
                if (!decode_released) {
                    decode_ready.count_down();
                    decode_released = true;
                }
            };
            auto do_prefill = [&](std::stop_token stop) {
                prefill_start = monotonic_ns();
                if (prefill_lead > 0 || decode_window_ms > 0) {
                    for (int begin = 0; begin < prompt_tokens; begin += prefill_ubatch) {
                        if (overlap && decode_window_ms > 0) {
                            std::unique_lock lock(progress_mutex);
                            const auto now = monotonic_ns();
                            if (!decode_done && (last_decode == 0 ||
                                now - last_decode >= INT64_C(1000000) * decode_window_ms)) {
                                const auto observed = last_decode;
                                ++deferred_batches;
                                if (!progress.wait(lock, stop, [&] { return decode_done || last_decode != observed; })) {
                                    return;
                                }
                                deferred_ns += monotonic_ns() - now;
                            }
                        }
                        const int end = std::min(begin + prefill_ubatch, prompt_tokens);
                        llama_batch_ext_clear(prefill_batch.get());
                        for (int pos = begin; pos < end; ++pos) {
                            append(prefill_batch.get(), 0, prefill_prompts[0][pos], pos, pos + 1 == prompt_tokens);
                        }
                        process(prefill.get(), prefill_batch.get());
                        if (end == prefill_lead * prefill_ubatch) {
                            release_decode();
                        }
                    }
                    prefill_ready[0] = monotonic_ns();
                    save_logits(0, -1);
                } else if (prefill_mode == "batched") {
                    llama_batch_ext_clear(prefill_batch.get());
                    const int length = prompt_tokens / n_prefills;
                    for (int seq = 0; seq < n_prefills; ++seq) {
                        for (int pos = 0; pos < length; ++pos) {
                            append(prefill_batch.get(), seq, prefill_prompts[seq][pos], pos, pos + 1 == length);
                        }
                    }
                    process(prefill.get(), prefill_batch.get());
                    std::fill(prefill_ready.begin(), prefill_ready.end(), monotonic_ns());
                    for (int seq = 0; seq < n_prefills; ++seq) {
                        save_logits(seq, (seq + 1) * length - 1);
                    }
                } else {
                    for (int seq = 0; seq < n_prefills; ++seq) {
                        load_prompt(prefill.get(), prefill_batch.get(), prefill_prompts[seq], seq);
                        prefill_ready[seq] = monotonic_ns();
                        save_logits(seq, -1);
                    }
                }
                prefill_end = monotonic_ns();
            };
            std::exception_ptr error;
            std::barrier gate(2);
            std::jthread worker;
            if (overlap) {
                worker = std::jthread([&](std::stop_token stop) {
                    gate.arrive_and_wait();
                    try {
                        pin(prefill_cpus);
                        do_prefill(stop);
                    } catch (...) {
                        error = std::current_exception();
                    }
                    release_decode();
                });
                gate.arrive_and_wait();
                if (prefill_lead > 0) {
                    decode_ready.wait();
                }
            } else {
                do_prefill({});
            }
            std::vector<std::int64_t> output_times[sequences];
            std::vector<llama_token> generated[sequences];
            for (int seq = 0; seq < sequences; ++seq) {
                output_times[seq].reserve(steps);
                generated[seq].reserve(steps);
            }
            const auto decode_start = monotonic_ns();
            for (int step = 0; step < steps; ++step) {
                for (int seq = 0; seq < sequences; seq += batch_size) {
                    llama_batch_ext_clear(decode_batch.get());
                    const int end = std::min(seq + batch_size, sequences);
                    for (int lane = seq; lane < end; ++lane) {
                        append(decode_batch.get(), lane, next[lane], seed_tokens + step, true);
                        generated[lane].push_back(next[lane]);
                    }
                    process(decode.get(), decode_batch.get());
                    for (int lane = seq; lane < end; ++lane) {
                        next[lane] = greedy(decode.get(), lane - seq, n_vocab);
                        output_times[lane].push_back(monotonic_ns());
                    }
                }
                if (overlap && decode_window_ms > 0) {
                    {
                        std::lock_guard lock(progress_mutex);
                        last_decode = monotonic_ns();
                    }
                    progress.notify_one();
                }
            }
            const auto decode_end = monotonic_ns();
            if (worker.joinable()) {
                {
                    std::lock_guard lock(progress_mutex);
                    decode_done = true;
                }
                progress.notify_one();
                worker.join();
            }
            if (error) {
                std::rethrow_exception(error);
            }
            if (rep == 0) {
                continue;
            }
            if (rep == 1) {
                std::ofstream output(argv[8], std::ios::binary);
                if (!output.write(reinterpret_cast<const char *>(prefill_logits.data()),
                                  prefill_logits.size() * sizeof(float))) {
                    throw std::runtime_error("save prefill logits");
                }
            }
            std::cout << "{\"prefill_start\":" << prefill_start << ",\"prefill_end\":" << prefill_end
                      << ",\"decode_start\":" << decode_start << ",\"decode_end\":" << decode_end
                      << ",\"prefill_tokens\":" << prompt_tokens << ",\"decode_tokens\":" << sequences * steps
                      << ",\"deferred_batches\":" << deferred_batches << ",\"deferred_ns\":" << deferred_ns
                      << ",\"peak_rss_kib\":" << peak_rss_kib() << ",\"prefill_ready\":";
            json_array(prefill_ready);
            std::cout << ",\"output_times\":[";
            json_array(output_times[0]);
            std::cout << ',';
            json_array(output_times[1]);
            std::cout << "],\"generated\":[";
            json_array(generated[0]);
            std::cout << ',';
            json_array(generated[1]);
            std::cout << "]}\n" << std::flush;
        }
    } catch (const std::exception &error) {
        std::cerr << "request overlap: " << error.what() << '\n';
        return 1;
    }
}
