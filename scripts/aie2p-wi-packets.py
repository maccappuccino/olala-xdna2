#!/usr/bin/env python3
"""Count issued VLIW packets in the linked Wi K256 core probe."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CORE_ELF = ROOT / ".work/aie2p-counter-wi/elfs_main_core_7_2/elfs_main_core_7_2.elf"
OBJDUMP = ROOT / ".work/iron/lib/python3.14/site-packages/fastflow_sdk_compiler/peano/llvm-aie/bin/llvm-objdump"
KERNELS = (
    ("init", 0x8B0, 0xA30, 0x930, 0x9A0, 1, 156),
    ("update", 0xA30, 0xBF0, 0xB00, 0xB70, 4, 168),
    ("final", 0xBF0, 0xDB0, 0xCC0, 0xD30, 1, 168),
)


def classify(ops, worker):
    if re.search(r"\bvmac", ops):
        return "matrix"
    if all(re.fullmatch(r"nop\w*", op.strip()) for op in ops.split(";")):
        return "pure_nop"
    if worker:
        if re.search(r"\b(?:acq|rel)\b", ops):
            return "lock_instruction"
        if re.search(r"\bevent\b", ops):
            return "instrumentation_event"
        if re.search(r"(?:^|;\s*)j\w*\s|\bret\b", ops):
            return "control_flow"
        return "other"
    if re.search(r"\bvst\.srs", ops):
        return "srs"
    if re.search(r"\bv(?:ld[ab]|st)\s+bm", ops):
        return "accumulator_c32"
    if re.search(r"\bv(?:ld[ab]|st)|\b(?:lda|ldb|st)\b", ops):
        return "other_memory"
    return "other"


def analyze(text):
    packets = {int(addr, 16): ops.strip() for addr, ops in re.findall(
        r"^\s*([0-9a-f]+):\s+([a-z][^\n]*)$", text, flags=re.M)}
    assert "000008b0 <mamba_int8_band_init2>:" in text and "00000db0 <wi_probe_tick>:" in text
    assert "event" in packets[0xDBC] and "acq" in packets[0xA0]

    def count(start, end, worker=False, loop=None):
        classes = Counter()
        for addr, ops in packets.items():
            if start <= addr < end:
                executions = 7 if loop and loop[0] <= addr <= loop[1] else 1
                classes[classify(ops, worker)] += executions
        return classes

    def scaled(counts, scale):
        return Counter({name: value * scale for name, value in counts.items() if value})

    kernel = Counter()
    for _, start, end, loop_start, loop_end, calls, expected in KERNELS:
        main = count(start, end, loop=(loop_start, loop_end))
        assert main.total() == expected and main["matrix"] == 128, main
        kernel.update(scaled(main, calls * 16 * 30))

    # First fragment is entered directly at 0xa0. The final fragment's marker
    # executes in the tick return delay slots before 0x866 resumes the Worker.
    worker = scaled(count(0x90, 0x2F0, True) + scaled(count(0x2F0, 0x54E, True), 4)
                    + count(0x54E, 0x88C, True) + count(0xDB0, 0xDC0, True), 30)
    worker.subtract(count(0x90, 0xA0, True))
    worker.subtract(count(0x866, 0x88C, True))
    assert worker.total() == 20234 and kernel.total() == 478080 and kernel["matrix"] == 368640
    return dict(kernel=kernel, worker=worker, matrix=kernel["matrix"],
                nonmatrix=kernel.total() + worker.total() - kernel["matrix"],
                total=kernel.total() + worker.total())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elf", type=Path, default=CORE_ELF)
    parser.add_argument("--objdump", type=Path, default=OBJDUMP)
    args = parser.parse_args()
    dis = subprocess.run([args.objdump, "-dz", "--no-show-raw-insn", args.elf], check=True,
                         capture_output=True, text=True)
    budget = analyze(dis.stdout)
    print(json.dumps(dict(elf_sha256=sha256(args.elf.read_bytes()).hexdigest(), **budget), indent=2))
