"""Build the isolated Falcon and Ministral attention control."""

import argparse
from pathlib import Path
import json
import shlex
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--image-only", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
work = root / ".work"
exp = work / "falcon-ministral-hybrid"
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
    for name, k, n in (("falcon-q", 3072, 1536), ("falcon-o", 1536, 3072), ("ministral-q", 4096, 4096)):
        artifacts = GEMM(M=512, K=k, N=n, b_col_maj=True, precision=Precision.HIGHEST,
                         accumulate_f32=False).compile()
        assert not artifacts.full_elf and artifacts.insts is not None and len(artifacts.designs) == 1
        names = (name, "ministral-o") if name == "ministral-q" else (name,)
        for alias in names:
            (path / f"{alias}-512.xclbin").write_bytes(artifacts.image.read_bytes())
            (path / f"{alias}-512.txn").write_bytes(artifacts.insts.read_bytes())
        print(name, k, n, flush=True)
    raise SystemExit(0)


def once(code, old, updated):
    assert code.count(old) == 1, old
    return code.replace(old, updated)

overlay = exp / "llama-graph.cpp"
graph = (source / "src/llama-graph.cpp").read_text()
graph = '#include "models/projection_ipc.hpp"\n' + graph
a = graph.index("ggml_tensor * llm_graph_context::build_lora_mm(")
b = graph.index("ggml_tensor * llm_graph_context::build_lora_mm_id(", a)
graph = graph[:a] + once(graph[a:b], "    ggml_tensor * res = ggml_mul_mat(ctx0, w, cur);", """    const char * model = std::getenv("OLALA_XDNA2_ATTN_PREFILL");
    if (model && w->type == GGML_TYPE_Q8_0 && cur->type == GGML_TYPE_F32 && ggml_nrows(cur) == 512 &&
        cur->ne[0] == w->ne[0] && ggml_is_contiguous(w) && ggml_is_contiguous(cur) && !w_s && loras->empty()) {
        int layer = -1;
        int offset = 0;
        if (std::sscanf(w->name, "blk.%d.%n", &layer, &offset) == 1 && layer >= 0 && offset > 0) {
            const bool query = std::strcmp(w->name + offset, "attn_q.weight") == 0;
            const bool out = std::strcmp(w->name + offset, "attn_output.weight") == 0;
            const bool falcon = std::strcmp(model, "falcon") == 0 && layer < 44 &&
                ((query && w->ne[0] == 3072 && w->ne[1] == 1536) ||
                 (out && w->ne[0] == 1536 && w->ne[1] == 3072));
            const bool ministral = std::strcmp(model, "ministral") == 0 && layer < 34 &&
                (query || out) && w->ne[0] == 4096 && w->ne[1] == 4096;
            if (falcon || ministral) {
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
host = once(host, '        static Projection latent(runtime, "latent", 384, 1536, 1536);', """        if (const char * model = std::getenv("OLALA_XDNA2_ATTN_PREFILL"); model && !second &&
            tokens == 512 && weight->type == GGML_TYPE_Q8_0) {
            const bool query = std::strstr(weight->name, ".attn_q.weight") != nullptr;
            const bool out = std::strstr(weight->name, ".attn_output.weight") != nullptr;
            if (std::strcmp(model, "falcon") == 0 && layer < 44 &&
                ((query && weight->ne[0] == 3072 && weight->ne[1] == 1536) ||
                 (out && weight->ne[0] == 1536 && weight->ne[1] == 3072))) {
                static Projection fq(runtime, "falcon-q", 3072, 1536, 1536);
                static Projection fo(runtime, "falcon-o", 1536, 3072, 3072);
                (query ? fq : fo).run(directory, weight, second, activation, destination, tokens, layer);
                return 0;
            }
            if (std::strcmp(model, "ministral") == 0 && layer < 34 && (query || out) &&
                weight->ne[0] == 4096 && weight->ne[1] == 4096) {
                static Projection mq(runtime, "ministral-q", 4096, 4096, 4096);
                static Projection mo(runtime, "ministral-o", 4096, 4096, 4096);
                (query ? mq : mo).run(directory, weight, second, activation, destination, tokens, layer);
                return 0;
            }
        }
        static Projection latent(runtime, "latent", 384, 1536, 1536);""")
# Extend only the isolated Projection cache, leaving Mamba structures intact.
begin = host.index("class Projection")
end = host.index("    ~Projection()", begin)
block = host[begin:end].replace("mamba_layer_limit> weights", "44> weights").replace("mamba_layer_limit> arena_used_layers", "44> arena_used_layers")
marker = "        input.flush(a.length);"
block = once(block, marker, """        // Preserve the first-line publication validated by the Qwen/HRX replay.
        if (std::strncmp(name, "falcon-", 7) == 0 || std::strncmp(name, "ministral-", 10) == 0) {
            std::memset(output.mapping, 0, 64);
            output.flush(64);
        }
""" + marker)
host = host[:begin] + block + host[end:]
plugin.write_text(host)
binaries = build / "bin"
subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O3", "-fPIC", "-shared",
    str(plugin), f"-I{root / 'src'}", f"-I{sdk / 'include'}",
    f"-I{source / 'ggml/include'}", f"-L{sdk / 'lib'}", f"-L{binaries}",
    f"-Wl,-rpath,{sdk / 'lib'}:{binaries}", "-lhrx", "-lggml-base", "-lggml-cpu",
    "-o", str(exp / "bin/libolala-attn-control.so")], check=True)
