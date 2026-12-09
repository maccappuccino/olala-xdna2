"""Build an isolated Qwen3 delegation probe from the prepared Olala fork."""

import argparse
from pathlib import Path
import json
import shlex
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--image-only", action="store_true", help="specialize the existing IRON GEMM on Krackan")
parser.add_argument("--prime-output", action="store_true",
                    help="publish the initialized first cache line of the Qwen output BO before dispatch")
parser.add_argument("--output", type=Path, help="override the build directory under .work")
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
work = root / ".work"
exp = args.output.resolve() if args.output else work / "qwen-hybrid"
if not exp.is_relative_to(work) or exp == work:
    parser.error("output must be a dedicated directory under .work")
reference = work / "bf16-boundary"
source = reference / "llama.cpp"
build = reference / "build"
sdk = work / "fastflow/fastflow-sdk-linux-x86_64"
(exp / "bin").mkdir(parents=True, exist_ok=True)

if args.image_only:
    from iron.common import Precision
    from iron.operators import GEMM

    path = exp / "programs"
    path.mkdir(parents=True, exist_ok=True)
    artifacts = GEMM(M=512, K=2048, N=2048, b_col_maj=True, precision=Precision.HIGHEST,
                     accumulate_f32=False).compile()
    assert not artifacts.full_elf and artifacts.insts is not None and len(artifacts.designs) == 1
    for name in ("qwen-q", "qwen-o"):
        (path / f"{name}-512.xclbin").write_bytes(artifacts.image.read_bytes())
        (path / f"{name}-512.txn").write_bytes(artifacts.insts.read_bytes())
    raise SystemExit(0)


def once(code, old, updated):
    assert code.count(old) == 1, old
    return code.replace(old, updated)

overlay = exp / "llama-graph.cpp"
graph = (source / "src/llama-graph.cpp").read_text()
graph = '#include "models/projection_ipc.hpp"\n' + graph
a = graph.index("ggml_tensor * llm_graph_context::build_lora_mm(")
b = graph.index("ggml_tensor * llm_graph_context::build_lora_mm_id(", a)
graph = graph[:a] + once(graph[a:b], "    ggml_tensor * res = ggml_mul_mat(ctx0, w, cur);", """    const char * qwen_prefill = std::getenv("OLALA_XDNA2_QWEN3_SQUARE_PREFILL");
    if (qwen_prefill && (std::strcmp(qwen_prefill, "q") == 0 || std::strcmp(qwen_prefill, "1") == 0) &&
        w->type == GGML_TYPE_Q8_0 && w->ne[0] == 2048 && w->ne[1] == 2048 &&
        cur->type == GGML_TYPE_F32 && cur->ne[0] == 2048 && ggml_nrows(cur) == 512 &&
        ggml_is_contiguous(w) && ggml_is_contiguous(cur) && !w_s && loras->empty()) {
        int layer = -1;
        int offset = 0;
        if (std::sscanf(w->name, "blk.%d.%n", &layer, &offset) == 1 &&
            layer >= 0 && layer < 28 && offset > 0) {
            const char * kind = w->name + offset;
            if (std::strcmp(kind, "attn_q.weight") == 0 ||
                (std::strcmp(qwen_prefill, "1") == 0 && std::strcmp(kind, "attn_output.weight") == 0)) {
                return olala_xdna2::native_node(ctx0, w, cur, layer);
            }
        }
    }
    ggml_tensor * res = ggml_mul_mat(ctx0, w, cur);""") + graph[b:]
overlay.write_text(graph)

db = json.loads((build / "compile_commands.json").read_text())
entry, = (x for x in db if x["file"].endswith("/llama-graph.cpp"))
command = shlex.split(entry["command"])
obj = exp / "llama-graph.cpp.o"
old_obj = command[command.index("-o") + 1]
command[command.index("-o") + 1] = str(obj)
command[command.index("-c") + 1] = str(overlay)
subprocess.run(command, cwd=entry["directory"], check=True)

link = shlex.split((build / "src/CMakeFiles/llama.dir/link.txt").read_text())
output = exp / "bin/libllama.so.0.5.0"
link[link.index("-o") + 1] = str(output)
link[link.index(old_obj)] = str(obj)
link = [f"-Wl,--dependency-file={exp / 'link.d'}" if x.startswith("-Wl,--dependency-file=") else x for x in link]
subprocess.run(link, cwd=build / "src", check=True)
for soname in ("libllama.so.0", "libllama.so"):
    alias = output.parent / soname
    if not alias.is_symlink():
        alias.symlink_to(output.name)
    elif alias.readlink() != Path(output.name):
        raise SystemExit(f"unexpected library symlink: {alias}")

plugin = exp / "native_hrx.cpp"
host = (root / "src/native_hrx.cpp").read_text()
host = once(host, '        static Projection latent(runtime, "latent", 384, 1536, 1536);', """        if (!second && tokens == 512 && weight->type == GGML_TYPE_Q8_0 &&
            weight->ne[0] == 2048 && weight->ne[1] == 2048 &&
            std::getenv("OLALA_XDNA2_QWEN3_SQUARE_PREFILL")) {
            static Projection query(runtime, "qwen-q", 2048, 2048, 2048);
            static Projection out(runtime, "qwen-o", 2048, 2048, 2048);
            const char * kind = std::strchr(weight->name, '.');
            kind = kind ? std::strchr(kind + 1, '.') : nullptr;
            if (kind && (std::strcmp(kind, ".attn_q.weight") == 0 ||
                         std::strcmp(kind, ".attn_output.weight") == 0)) {
                auto & projection = std::strcmp(kind, ".attn_q.weight") == 0 ? query : out;
                projection.run(directory, weight, nullptr, activation, destination, tokens, layer);
                return 0;
            }
            throw std::runtime_error("unsupported Qwen projection tensor");
        }
        static Projection latent(runtime, "latent", 384, 1536, 1536);""")
if args.prime_output:
    begin = host.index("class Projection")
    end = host.index("    ~Projection()", begin)
    marker = "        input.flush(a.length);"
    host = host[:begin] + once(host[begin:end], marker, """        // Publish the host initialization before the device overwrites the first cache line.
        if (std::strncmp(name, "qwen-", 5) == 0) {
            std::memset(output.mapping, 0, 64);
            output.flush(64);
        }
""" + marker) + host[end:]
plugin.write_text(host)
binaries = build / "bin"
subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O3", "-fPIC", "-shared",
    str(plugin), f"-I{root / 'src'}", f"-I{sdk / 'include'}",
    f"-I{source / 'ggml/include'}", f"-L{sdk / 'lib'}", f"-L{binaries}",
    f"-Wl,-rpath,{sdk / 'lib'}:{binaries}", "-lhrx", "-lggml-base", "-lggml-cpu",
    "-o", str(exp / "bin/libolala-qwen-control.so")], check=True)
