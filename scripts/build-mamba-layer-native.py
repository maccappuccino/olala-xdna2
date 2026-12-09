"""Build the isolated M128 layer control against the existing local GGML Olala build."""

import json
import os
from pathlib import Path
import shlex
import subprocess


root = Path(__file__).resolve().parents[1]
work = root / ".work"
build = work / "bf16-boundary/build"
output = work / "mamba-layer-native"
output.mkdir(exist_ok=True)
os.environ["TMPDIR"] = str(output)
commands = json.loads((build / "compile_commands.json").read_text())
model = next(entry for entry in commands if entry["file"].endswith("/models/olala.cpp"))
compiler, *_ = shlex.split(model["command"])
ggml_include = Path(model["file"]).parents[2] / "ggml/include"
libraries = build / "bin"
library = output / "libmamba-layer-native.so"
subprocess.run(
    [compiler, "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
     "-I", str(ggml_include), "-fPIC", "-fvisibility=hidden", "-shared", "-Wl,--no-undefined",
     str(root / "src/mamba_layer_native.cc"), f"-L{libraries}", f"-Wl,-rpath,{libraries}",
     "-lggml", "-lggml-cpu", "-lggml-base", "-o", str(library)],
    cwd=root, check=True,
)
print(library)
