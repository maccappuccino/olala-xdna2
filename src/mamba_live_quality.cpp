#include "llama.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int mixer_tokens = 128;
constexpr int sequences = 2;
namespace fs = std::filesystem;
using clock_type = std::chrono::steady_clock;

struct Options {
    fs::path model;
    fs::path corpus;
    fs::path prefix;
    int tokens = 384;
    int context = 0;
    int threads = 6;
    int window = mixer_tokens;
    int ubatch = 0;
    int repeat = 1;
    int warmup = 0;
    bool timing_only = false;
};

struct Row {
    int sequence;
    int position;
    llama_token target;
};

struct State {
    int sequence;
    int position;
    std::string path;
    size_t bytes;
};

struct Run {
    int64_t prefill_ns = 0;
    int64_t decode_ns = 0;
    int prefill_tokens = 0;
    int decode_tokens = 0;
};

int integer(std::string_view text, int min, int max) {
    int value;
    auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value < min || value > max) {
        throw std::runtime_error("invalid numeric argument: " + std::string(text));
    }
    return value;
}

Options options(int argc, char ** argv) {
    Options opts;
    for (int i = 1; i < argc; ++i) {
        const std::string_view argument = argv[i];
        if (argument == "--timing-only") {
            opts.timing_only = true;
            continue;
        }
        if (argument == "--help") {
            std::cout << "mamba-live-quality --model FILE --corpus FILE --output-prefix FILE "
                      << "[--tokens N] [--context N] [--threads N] [--window N] [--ubatch N] "
                         "[--timing-only --repeat N --warmup N]\n";
            std::exit(0);
        }
        if (++i == argc) {
            throw std::runtime_error("missing value for " + std::string(argument));
        }
        const std::string_view value = argv[i];
        if (argument == "--model") {
            opts.model = value;
        } else if (argument == "--corpus") {
            opts.corpus = value;
        } else if (argument == "--output-prefix") {
            opts.prefix = value;
        } else if (argument == "--tokens") {
            opts.tokens = integer(value, 257, 32768);
        } else if (argument == "--context") {
            opts.context = integer(value, 257, 65536);
        } else if (argument == "--threads") {
            opts.threads = integer(value, 1, 128);
        } else if (argument == "--window") {
            opts.window = integer(value, mixer_tokens, 512);
        } else if (argument == "--ubatch") {
            opts.ubatch = integer(value, mixer_tokens, 512);
        } else if (argument == "--repeat") {
            opts.repeat = integer(value, 1, 1000);
        } else if (argument == "--warmup") {
            opts.warmup = integer(value, 0, 100);
        } else {
            throw std::runtime_error("unknown option: " + std::string(argument));
        }
    }
    if (opts.model.empty() || opts.corpus.empty() || opts.prefix.empty()) {
        throw std::runtime_error("provide --model, --corpus and --output-prefix");
    }
    if (opts.context == 0) {
        opts.context = ((opts.tokens + 255) / 256) * 256;
    }
    if (opts.ubatch == 0) {
        opts.ubatch = opts.window;
    }
    if (opts.window % opts.ubatch || (opts.ubatch != 128 && opts.ubatch != 256 && opts.ubatch != 512)) {
        throw std::runtime_error("the graph batch must divide the inference window and be 128, 256 or 512");
    }
    if (opts.context < opts.tokens || (!opts.timing_only && opts.repeat != 1)) {
        throw std::runtime_error("context must fit the sequence; repeated runs require --timing-only");
    }
    const auto work = fs::canonical(".work");
    const auto resolved = fs::weakly_canonical(opts.prefix);
    const auto relative = resolved.lexically_relative(work);
    if (relative.empty() || *relative.begin() == ".." || resolved == work ||
        !fs::is_directory(resolved.parent_path())) {
        throw std::runtime_error("output prefix must be below an existing directory in .work");
    }
    opts.prefix = resolved;
    return opts;
}

fs::path with_suffix(const fs::path & prefix, const std::string & suffix) {
    return prefix.string() + suffix;
}

void new_file(const fs::path & path) {
    if (fs::exists(path) || fs::is_symlink(path)) {
        throw std::runtime_error("refusing to overwrite " + path.string());
    }
}

std::string read_corpus(const fs::path & path) {
    auto stream = std::ifstream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot read corpus " + path.string());
    }
    std::string contents{std::istreambuf_iterator<char>(stream), {}};
    if (contents.empty() || contents.size() > size_t(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("unsupported corpus length");
    }
    return contents;
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, std::string_view text, int count) {
    const auto text_size = static_cast<int32_t>(text.size());
    const int32_t required = -llama_tokenize(vocab, text.data(), text_size, nullptr, 0, true, false);
    if (required < count) {
        throw std::runtime_error("corpus segment is too short for the paired sequence");
    }
    std::vector<llama_token> tokens(required);
    if (llama_tokenize(vocab, text.data(), text_size, tokens.data(), required, true, false) != required) {
        throw std::runtime_error("could not tokenize corpus segment");
    }
    tokens.resize(count);
    return tokens;
}

void read_state(llama_context * ctx, const fs::path & prefix, int sequence, int end, std::vector<State> & states) {
    constexpr auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    const auto size = llama_state_seq_get_size_ext(ctx, sequence, flags);
    std::vector<uint8_t> bytes(size);
    if (!size || llama_state_seq_get_data_ext(ctx, bytes.data(), bytes.size(), sequence, flags) != size) {
        throw std::runtime_error("failed to serialize the recurrent sequence state");
    }
    const auto path = with_suffix(prefix, ".state." + std::to_string(sequence) + "." + std::to_string(end) + ".bin");
    new_file(path);
    auto output = std::ofstream(path, std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    states.push_back({sequence, end, path.filename().string(), size});
}

double negative_log_likelihood(const float * logits, int vocab, llama_token target) {
    const double maximum = *std::max_element(logits, logits + vocab);
    double sum = 0;
    for (int i = 0; i < vocab; ++i) {
        sum += std::exp(logits[i] - maximum);
    }
    const double result = maximum + std::log(sum) - logits[target];
    if (!std::isfinite(result)) {
        throw std::runtime_error("nonfinite model logits");
    }
    return result;
}

void json_string(std::ostream & output, const std::string & value) {
    output << '"';
    for (const unsigned char character : value) {
        if (character < 0x20) {
            constexpr char hex[] = "0123456789abcdef";
            output << "\\u00" << hex[character >> 4] << hex[character & 15];
        } else {
            if (character == '\\' || character == '"') {
                output << '\\';
            }
            output << character;
        }
    }
    output << '"';
}

void manifest(const Options & opts, int vocab, const std::vector<Row> & rows, const std::vector<State> & states,
              const std::vector<Run> & runs, double nll) {
    auto output = std::ofstream(with_suffix(opts.prefix, ".json"));
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << std::setprecision(16);
    output << "{\n  \"n_vocab\": " << vocab << ",\n  \"tokens_per_seq\": " << opts.tokens
           << ",\n  \"n_sequences\": " << sequences << ",\n  \"threads\": " << opts.threads
           << ",\n  \"context_per_seq\": " << opts.context << ",\n  \"pattern\": [" << opts.window << ", 1]"
           << ",\n  \"ubatch\": " << opts.ubatch
           << ",\n  \"perplexity\": ";
    if (opts.timing_only) {
        output << "null";
    } else {
        output << std::exp(nll / (sequences * opts.tokens));
    }
    output << ",\n  \"runs\": [";
    for (size_t i = 0; i < runs.size(); ++i) {
        const auto & run = runs[i];
        if (i) {
            output << ",";
        }
        output << "\n    {\"prefill_ns\":" << run.prefill_ns << ",\"decode_ns\":" << run.decode_ns
               << ",\"prefill_tokens\":" << run.prefill_tokens << ",\"decode_tokens\":" << run.decode_tokens
               << ",\"total_ns\":" << (run.prefill_ns + run.decode_ns) << "}";
    }
    output << "\n  ],\n  \"logit_rows\": [";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto & row = rows[i];
        if (i) {
            output << ",";
        }
        output << "\n    {\"seq\":" << row.sequence << ",\"position\":" << row.position
               << ",\"target\":" << row.target << "}";
    }
    output << "\n  ],\n  \"states\": [";
    for (size_t i = 0; i < states.size(); ++i) {
        const auto & state = states[i];
        if (i) {
            output << ",";
        }
        output << "\n    {\"seq\":" << state.sequence << ",\"position\":" << state.position << ",\"path\":";
        json_string(output, state.path);
        output << ",\"bytes\":" << state.bytes << "}";
    }
    output << "\n  ]\n}\n";
}

} // namespace

int main(int argc, char ** argv) {
    try {
        const auto opts = options(argc, argv);
        const auto corpus = read_corpus(opts.corpus);
        const auto split = corpus.find('\n', corpus.size() / 2);
        if (split == std::string::npos) {
            throw std::runtime_error("need a line boundary at the second corpus segment");
        }
        llama_backend_init();
        struct Backend {
            ~Backend() { llama_backend_free(); }
        } backend;
        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = 0;
        const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(opts.model.c_str(), model_params), llama_model_free);
        if (!model) {
            throw std::runtime_error("could not load the Olala model");
        }
        const auto * vocab = llama_model_get_vocab(model.get());
        const int n_vocab = llama_vocab_n_tokens(vocab);
        const std::string_view text(corpus);
        const std::array<std::vector<llama_token>, sequences> input{
            tokenize(vocab, text.substr(0, split), opts.tokens + 1),
            tokenize(vocab, text.substr(split + 1), opts.tokens + 1),
        };
        auto params = llama_context_default_params();
        params.n_ctx = opts.context * sequences;
        params.n_batch = opts.window;
        params.n_ubatch = opts.ubatch;
        params.n_seq_max = sequences;
        params.n_threads = opts.threads;
        params.n_threads_batch = opts.threads;
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), params), llama_free);
        if (!ctx || llama_n_ctx_seq(ctx.get()) < static_cast<uint32_t>(opts.tokens)) {
            throw std::runtime_error("could not initialize a context large enough for two sequences");
        }
        struct Batch {
            explicit Batch(int window) : value(llama_batch_init(window, 0, 1)) {}
            llama_batch value;
            ~Batch() { llama_batch_free(value); }
        } allocated(opts.window);
        auto & batch = allocated.value;

        new_file(with_suffix(opts.prefix, ".json"));
        std::ofstream logits_file;
        if (!opts.timing_only) {
            const auto path = with_suffix(opts.prefix, ".logits.f32");
            new_file(path);
            logits_file.exceptions(std::ios::failbit | std::ios::badbit);
            logits_file.open(path, std::ios::binary);
        }
        std::vector<Row> rows;
        std::vector<State> states;
        std::vector<Run> runs;
        double nll = 0;
        for (int iteration = -opts.warmup; iteration < opts.repeat; ++iteration) {
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            Run run;
            const bool collect = !opts.timing_only && iteration >= 0;
            const auto begin = clock_type::now();
            for (int start = 0, step = 0; start < opts.tokens; ++step) {
                const int count = std::min(step % 2 == 0 ? opts.window : 1, opts.tokens - start);
                for (int seq = 0; seq < sequences; ++seq) {
                    batch.n_tokens = count;
                    for (int i = 0; i < count; ++i) {
                        batch.token[i] = input[seq][start + i];
                        batch.pos[i] = start + i;
                        batch.n_seq_id[i] = 1;
                        batch.seq_id[i][0] = seq;
                        batch.logits[i] = collect || i == count - 1;
                    }
                    const auto before = clock_type::now();
                    const auto status = llama_decode(ctx.get(), batch);
                    llama_synchronize(ctx.get());
                    const auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        clock_type::now() - before).count();
                    if (status != 0) {
                        throw std::runtime_error("llama_decode failed: " + std::to_string(status));
                    }
                    if (count == 1) {
                        run.decode_ns += duration;
                        run.decode_tokens++;
                    } else {
                        run.prefill_ns += duration;
                        run.prefill_tokens += count;
                    }
                    if (collect) {
                        for (int i = 0; i < count; ++i) {
                            const auto * logits = llama_get_logits_ith(ctx.get(), i);
                            if (!logits) {
                                throw std::runtime_error("missing teacher-forced logits");
                            }
                            const auto target = input[seq][start + i + 1];
                            nll += negative_log_likelihood(logits, n_vocab, target);
                            if (i == 0 || i == count - 1) {
                                logits_file.write(reinterpret_cast<const char *>(logits), n_vocab * sizeof(float));
                                rows.push_back({seq, start + i, target});
                            }
                        }
                        read_state(ctx.get(), opts.prefix, seq, start + count, states);
                    }
                }
                start += count;
            }
            if (iteration >= 0) {
                runs.push_back(run);
                std::cerr << "mamba-live iteration=" << iteration << " tokens=" << (sequences * opts.tokens)
                          << " eval_ns=" << (run.prefill_ns + run.decode_ns)
                          << " wall_ns="
                          << std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now() - begin).count()
                          << '\n';
            }
        }
        manifest(opts, n_vocab, rows, states, runs, nll);
        return 0;
    } catch (const std::exception & exception) {
        std::cerr << "mamba-live-quality: " << exception.what() << '\n';
        return 1;
    }
}
