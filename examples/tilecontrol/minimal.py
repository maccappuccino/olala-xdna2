#!/usr/bin/env python3
"""Build or run the one-counter AIE2P TileControl qualification."""
from argparse import ArgumentParser
from contextlib import ExitStack
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from tilecontrol_packet import decode_reply, read_request

COUNTER = 0x31520
GUARD = 0xBADCCAFE
SEQUENCE = (0, 7, 19, 257, 7)


def build(output):
    from aie.utils import config
    from aie.utils.compile.utils import cxx_core_compile_command

    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(cxx_core_compile_command(str(HERE / "events.cc"), "aie2p", str(output / "events.o"),
                                           compile_args=["-O3"]), cwd=output, check=True)
    with (output / "input.mlir").open("w") as ir:
        subprocess.run([sys.executable, "-B", str(HERE / "graph.py")], stdout=ir, cwd=output, check=True)
    subprocess.run([config.aiecc_path(), "--unified", f"--peano={config.peano_install_dir()}",
                    "--fold-ddr-addr-offset=false", "--get-xclbin", "--xclbin-name=final.xclbin",
                    "--get-npu-insts", "--npu-insts-name=insts.bin", "--output-dir", str(output),
                    "--tmpdir", str(output), "input.mlir"], cwd=output, check=True)


def run(output):
    from aie.utils.hostruntime.hrxruntime.context import HRXContext

    image, txn = ((output / name).read_bytes() for name in ("final.xclbin", "insts.bin"))
    ctx = HRXContext.get()
    with ExitStack() as stack:
        executable = ctx.create_executable(image, txn, "MLIR_AIE")
        stack.callback(ctx.release_executable, executable)
        ordinal = ctx.lookup_export(executable, "MLIR_AIE")
        bindings, views = [], []
        for _ in range(4):
            buffer, pointer = ctx.allocate_persistent(64)
            stack.callback(ctx.release_buffer, buffer)
            bindings.append((buffer, 0, 64))
            views.append((ctypes.c_uint32 * 16).from_address(pointer))
        for index, n in enumerate(SEQUENCE):
            pattern = (n, 0xA1E2CAFE, index, 0x75A12CB9)
            views[0][:4] = pattern
            views[1][:] = [GUARD] * 16
            views[2][:2] = read_request(COUNTER, 1, request_id=9, reply_id=10)
            views[3][:] = [GUARD] * 16
            for binding in bindings:
                ctx.flush_range(*binding)
            ctx.dispatch(executable, ordinal, bindings)
            ctx.synchronize()
            ctx.invalidate_range(*bindings[1])
            ctx.invalidate_range(*bindings[3])
            count, = decode_reply(views[3], 1, reply_id=10, canary=GUARD)
            if count != n or views[1][:4] != [n ^ 0x3C5A54F1, *pattern[1:]] or views[1][4:] != [GUARD] * 12:
                raise RuntimeError(f"count or application output mismatch on call {index}")
            print(json.dumps({"events": n, "count": count, "header": hex(views[3][0]),
                              "image_sha256": sha256(image).hexdigest()}), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (build if args.command == "build" else run)(args.output.resolve())
