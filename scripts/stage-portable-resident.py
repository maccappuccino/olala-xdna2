"""Stage the resident worker and its historical runtime-only dependencies."""

import argparse
import ast
import json
from hashlib import sha256
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SITE = ROOT / ".work/iron/lib/python3.14/site-packages"
IMAGE = ROOT / ".work/mamba-live/resident-large"


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"unexpected resident worker source at {old!r}")
    return text.replace(old, new)


def extract(source, constants, functions):
    text = source.read_text()
    lines = text.splitlines(keepends=True)
    tree = ast.parse(text)
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = {name.id for target in node.targets for name in ast.walk(target) if isinstance(name, ast.Name)}
            if names & constants:
                selected.append(node)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in functions:
            selected.append(node)
    assert functions <= {node.name for node in selected if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    return "\n\n".join("".join(lines[node.lineno-1:node.end_lineno]) for node in selected)


def stage_worker(worker):
    for name in ("portable_resident_runtime.py", "portable_resident_supervisor.py", "mamba-private-native.py",
                 "mamba_wo_context.py", "mamba_wo_pdi.py", "mamba_resident_dispatch.py"):
        copy(SCRIPTS / name, worker / name)
    text = (SCRIPTS / "mamba-live-worker.py").read_text()
    text = replace_once(text, """import aie.iron as iron
from aie.iron.device import NPU2
from aie.utils.hostruntime.hrxruntime.context import HRXContext
from aie.utils.hostruntime.hrxruntime import _bindings as hrx_bindings
from aie.utils.npukernel import NPUKernel
""", "from portable_resident_runtime import iron, NPU2, HRXContext, hrx_bindings, NPUKernel, pack_layer\n")
    text = replace_once(text, """        path = directory / f"layer-{self.layer}.bfp16"
        if path.stat().st_size != expected:
            raise ValueError(f"{path}: unexpected packed BF16 byte count")
        weights = iron.tensor(np.fromfile(path, dtype=np.uint8), device="npu")""", """        packed = pack_layer(self.owner.entries, self.layer, directory == self.owner.output_weights)
        if packed.nbytes != expected:
            raise ValueError(f"layer {self.layer}: unexpected packed BF16 byte count")
        weights = iron.tensor(packed, device="npu")""")
    text = replace_once(text, """    work = SCRIPTS.parent / ".work"
    path = args.socket.resolve()
    if not path.is_relative_to(work) or not path.parent.is_dir():
        parser.error("the socket path must be in an existing .work directory")""",
        """    path = args.socket.resolve()
    info = path.parent.stat()
    if (args.wo_mode, args.projection_batch, args.m512_transfer) != ("resident", 512, "both"):
        parser.error("the portable worker accepts only the resident 8/24 M512 profile")
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        parser.error("the socket directory must be private to the current user")""")
    text = replace_once(text, '''                            print(json.dumps({"client_error": str(error)}), flush=True)
            finally:''', '''                            print(json.dumps({"client_error": str(error)}), flush=True)
                    break
            finally:''')
    (worker / "mamba-live-worker.py").write_text(text)
    schedule = extract(SCRIPTS / "mamba-wave-pipeline.py",
                       {"HEADS", "PROJECTION_WIDTH", "BLOCKS", "RECORDS", "EPSILON"},
                       {"private_buffers", "build_schedule"})
    (worker / "mamba-wave-pipeline.py").write_text(
        "from time import perf_counter_ns\nfrom portable_resident_runtime import iron, NPUKernel\n"
        "from ml_dtypes import bfloat16\nimport numpy as np\n\n" + schedule)
    selective = extract(SCRIPTS / "mamba-layer-compare.py", {"INPUT"}, {"SelectiveProjection"})
    (worker / "mamba-layer-compare.py").write_text(
        "import ctypes\nimport os\nfrom time import perf_counter_ns\nimport numpy as np\n\n" + selective)
    copy(SITE / "iron/operators/flm/packing.py", worker / "resident_packing.py")


def stage_runtime(worker, fork):
    files = ("helpers/npdtypes.py", "utils/bfp.py", "utils/hostruntime/buffer.py", "utils/hostruntime/coherence.py",
             "utils/hostruntime/tensor_class.py", "utils/hostruntime/torch_interop.py",
             *(f"utils/hostruntime/hrxruntime/{name}.py" for name in
               ("__init__", "_bindings", "context", "discovery", "tensor")))
    for name in files:
        copy(SITE / "aie" / name, worker / "aie" / name)
    for directory in ("aie", "aie/helpers", "aie/utils", "aie/utils/hostruntime"):
        (worker / directory / "__init__.py").write_text("")
    for name in ("constants", "gguf_reader", "lazy", "quants"):
        copy(fork / f"gguf-py/gguf/{name}.py", worker / f"gguf/{name}.py")
    (worker / "gguf/__init__.py").write_text(
        "from .constants import GGMLQuantizationType\nfrom .gguf_reader import GGUFReader\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("fork", type=Path)
    args = parser.parse_args()
    share = args.release / "share/olala"
    worker = share / "resident"
    worker.mkdir()
    stage_worker(worker)
    stage_runtime(worker, args.fork)
    programs = share / "programs/resident"
    provenance = ROOT / "docs/portable-resident-aie-provenance.json"
    manifest = json.loads(provenance.read_text())
    for item in manifest["files"]:
        source = IMAGE / item["name"]
        if sha256(source.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"altered resident image or transaction: {source.name}")
        copy(source, programs / source.name)
    copy(IMAGE / "manifest.json", programs / "manifest.json")
    copy(provenance, share / "resident-aie-provenance.json")


if __name__ == "__main__":
    main()
