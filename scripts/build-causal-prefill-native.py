"""Build the isolated M128 replay bridge against the existing GGML Olala build."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--historical", action="store_true", help="build the custom-op replay with compact scratch")
args = parser.parse_args()

root = Path(__file__).resolve().parents[1]
work = root / ".work"
build = work / "bf16-boundary/build"
output = work / "causal-prefill-native"
output.mkdir(exist_ok=True)
os.environ["TMPDIR"] = str(output)
commands = json.loads((build / "compile_commands.json").read_text())
model = next(entry for entry in commands if entry["file"].endswith("/models/olala.cpp"))
compiler, *flags = shlex.split(model["command"])
flags = flags[:flags.index("-o")]
libraries = build / "bin"
mode = [f'-DOLALA_MODEL_SOURCE="{model["file"]}"'] if args.historical else []
filename = "libcausal-prefill.so" if args.historical else "libcausal-prefill-strided.so"
subprocess.run(
    [compiler, *flags, *mode, "-ffunction-sections", "-fdata-sections", "-fvisibility=hidden",
     "-shared", "-Wl,--gc-sections", "-Wl,--no-undefined",
     str(root / "src/causal_prefill_native.cc"), f"-L{libraries}", f"-Wl,-rpath,{libraries}",
     "-lggml", "-lggml-cpu", "-lggml-base", "-o", str(output / filename)],
    cwd=root, check=True,
)
