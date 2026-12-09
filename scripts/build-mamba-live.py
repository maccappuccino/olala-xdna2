"""Build the experimental Olala mixer hook without replacing the stable llama library."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


root = Path(__file__).resolve().parents[1]
work = root / ".work"
stable = work / "bf16-boundary"
scratch = work / "mamba-live"
checkout = scratch / "llama.cpp"
output = scratch / "bin"
output.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(scratch)

if not checkout.exists():
    subprocess.run(["cp", "-a", "--reflink=auto", str(stable / "llama.cpp"), str(checkout)], check=True)
subprocess.run([sys.executable, "-B", str(root / "scripts/patch-mamba-live.py"), str(checkout)], check=True)
commands = json.loads((stable / "build/compile_commands.json").read_text())
model = next(command for command in commands if command["file"].endswith("/models/olala.cpp"))
argv = shlex.split(model["command"])
obj = scratch / "olala.cpp.o"
argv[argv.index("-o") + 1] = str(obj)
argv[argv.index("-c") + 1] = str(checkout / "src/models/olala.cpp")
subprocess.run(argv, cwd=model["directory"], check=True)

build_src = Path(model["directory"])
link = shlex.split((build_src / "CMakeFiles/llama.dir/link.txt").read_text())
link = [arg for arg in link if not arg.startswith("-Wl,--dependency-file=")]
old_output = Path(link[link.index("-o") + 1]).name
link[link.index("-o") + 1] = str(output / old_output)
object_index = link.index("CMakeFiles/llama.dir/models/olala.cpp.o")
link[object_index] = str(obj)
subprocess.run(link, cwd=build_src, check=True)
for name in ("libllama.so", "libllama.so.0"):
    alias = output / name
    if not alias.is_symlink():
        alias.symlink_to(old_output)
print(output / old_output)

for name, source, flags in (
    ("mamba-live-state", "mamba_live_state.cc", []),
    ("mamba-private", "mamba_private_host.cc",
     ["-fopenmp", "-ffp-contract=off", "-DOLALA_PRIVATE_AVX512", "-lmvec"]),
):
    subprocess.run(["g++", "-std=c++20", "-O3", "-fPIC", "-shared",
                    str(root / "src" / source), *flags,
                    "-o", str(scratch / f"lib{name}.so")], check=True)

stable_bin = stable / "build/bin"
subprocess.run(["c++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                "-I", str(checkout / "include"), "-I", str(checkout / "ggml/include"),
                str(root / "src/mamba_live_quality.cpp"), "-L", str(output),
                f"-Wl,-rpath,{output}:{stable_bin}", "-lllama",
                "-o", str(output / "mamba-live-quality")], check=True)
