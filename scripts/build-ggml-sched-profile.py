"""Build an isolated ggml-base with split, copy and synchronization counters."""

from pathlib import Path
import shlex
import subprocess


root = Path(__file__).resolve().parents[1]
work = root / ".work"
source = work / "llama.cpp/ggml/src/ggml-backend.cpp"
build = work / "build-vulkan/ggml/src"
objects = build / "CMakeFiles/ggml-base.dir"
output = work / "radeon/sched-profile"
output.mkdir(parents=True, exist_ok=True)

text = source.read_text()
start = text.index("static enum ggml_status ggml_backend_sched_compute_splits(")
end = text.index("\nggml_backend_sched_t ggml_backend_sched_new(", start)
function = text[start:end]
for api in ("ggml_backend_synchronize", "ggml_backend_event_synchronize", "ggml_backend_event_wait"):
    function = function.replace(api + "(", "synchronize(" + api + ", ")
function = function.replace(
    "    int prev_backend_id = -1;",
    """    const bool profiling = std::getenv("OLALA_GGML_SCHED_PROFILE") != nullptr;
    size_t bytes_to_cpu = 0, bytes_to_device = 0, copies = 0, async_copies = 0;
    size_t syncs = 0;
    int64_t sync_us = 0;
    const auto synchronize = [&](auto fn, auto... args) {
        const int64_t start = profiling ? ggml_time_us() : 0;
        fn(args...);
        if (profiling) {
            sync_us += ggml_time_us() - start;
            ++syncs;
        }
    };
    int prev_backend_id = -1;""", 1)
function = function.replace(
    "            struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);",
    """            struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);
            auto & bytes = split_backend_id == sched->n_backends - 1 ? bytes_to_cpu : bytes_to_device;
            if (profiling) {
                ++copies;
                bytes += ggml_nbytes(input);
            }""", 1)
function = function.replace(
    "                    // group consecutive experts and copy them together",
    """                    if (profiling) {
                        bytes -= ggml_nbytes(input);
                        --copies;
                    }
                    // group consecutive experts and copy them together""", 1)
function = function.replace(
    "                        ggml_backend_tensor_set_async(split_backend,",
    """                        if (profiling) {
                            bytes += expert_size_copy + padding_end;
                            ++copies;
                        }
                        ggml_backend_tensor_set_async(split_backend,""", 1)
function = function.replace(
    "                        ggml_backend_tensor_copy(input, input_cpy);\n                    }",
    """                        ggml_backend_tensor_copy(input, input_cpy);
                    } else if (profiling) {
                        ++async_copies;
                    }""", 1)
function = function.replace(
    "    return GGML_STATUS_SUCCESS;",
    """    if (profiling) {
        fprintf(stderr, "OLALA_SCHED splits=%d copies=%zu async=%zu bytes_cpu=%zu bytes_device=%zu syncs=%zu sync_us=%lld\\n",
            sched->n_splits, copies, async_copies, bytes_to_cpu, bytes_to_device, syncs, (long long) sync_us);
    }
    return GGML_STATUS_SUCCESS;""", 1)
instrumented = output / source.name
instrumented.write_text(text[:start] + function + text[end:])

flags = dict(line.split(" = ", 1) for line in (objects / "flags.make").read_text().splitlines() if " = " in line)
args = [arg for key in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS") for arg in shlex.split(flags[key])]
obj = output / "ggml-backend.cpp.o"
subprocess.run(["c++", *args, "-c", instrumented, "-o", obj], check=True)

command = shlex.split((objects / "link.txt").read_text())
command = [arg for arg in command if not arg.startswith("-Wl,--dependency-file=")]
command[command.index("-o") + 1] = str(output / "libggml-base.so.0")
command = [str(obj) if arg.endswith("/ggml-backend.cpp.o") else arg for arg in command]
subprocess.run(command, cwd=build, check=True)
print(output)
