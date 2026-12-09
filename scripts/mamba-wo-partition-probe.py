"""Determine whether two existing Olala four-column designs stay resident."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import aie.iron as iron
from aie.iron.device import NPU2Col4
from aie.utils.hostruntime.hrxruntime.context import HRXContext
import numpy as np

from mamba_wo_context import ContextObserver
from mamba_wo_pdi import create_executable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", nargs=2, type=Path)
    parser.add_argument("--single-context", action="store_true",
                        help="use one CREATE and reload standalone PDIs via REUSE")
    parser.add_argument("--same-chain", action="store_true",
                        help="record CREATE and REUSE in the same resident command chain")
    parser.add_argument("--create-load", action="store_true",
                        help="request the same context PDI in every LOAD_PDI export")
    parser.add_argument("--same-cu-load", action="store_true",
                        help="use independent executables with one shared xclbin/PDI/CU identity")
    args = parser.parse_args()
    images = []
    for project in args.projects:
        partition = json.loads((project / "partition_main.json").read_text())["aie_partition"]["partition"]
        if partition["column_width"] != 4:
            parser.error(f"{project} is not a four-column partition")
        # These existing Olala compact B/C kernels share this 3-BO geometry.
        mlir = (project / "aie.mlir").read_text()
        if not all(name in mlir for name in (
            "@compact_bc(", "memref<196608xbf16>", "memref<131072xbf16>",
            'memref<196608x!aiex.bfp<"v8bfp16ebs8">>',
        )):
            parser.error(f"{project} does not describe the required Olala compact B/C buffers")
        images.append(((project / "final.xclbin").read_bytes(), (project / "insts.bin").read_bytes(),
                       (project / "main.pdi").read_bytes()))
    if images[0][2] == images[1][2]:
        parser.error("the two project PDIs must be different")

    with ExitStack() as stack:
        stack.enter_context(iron.set_current_device(NPU2Col4()))
        observer = ContextObserver()
        stack.callback(observer.close)
        context = HRXContext.get()
        tensors = [iron.zeros((size,), dtype=np.uint8, device="npu")
                   for size in (196608 * 2, 196608 // 8 * 9, 131072 * 2)]
        bindings = [(tensor.buffer_object(), 0, tensor.nbytes_alloc()) for tensor in tensors]
        if args.same_cu_load:
            pdis = [pdi for _, _, pdi in images]
            executables = []
            for transaction, pdi in ((images[0][1], None), (images[0][1], 0), (images[1][1], 1)):
                handle = create_executable(context, images[0][0], pdis, [("MLIR_AIE", transaction, pdi)])
                stack.callback(context.release_executable, handle)
                executables.append((handle, context.lookup_export(handle, "MLIR_AIE")))
            command_order = (0, 1, 1, 2, 2, 1, 2, 1, 2)
        elif args.single_context or args.same_chain or args.create_load:
            pdis = [pdi for _, _, pdi in images]
            exports = [("setup", images[0][1], None), ("a", images[0][1], 0), ("b", images[1][1], 1)]
            handle = create_executable(context, images[0][0], pdis, exports, create_all=args.create_load)
            stack.callback(context.release_executable, handle)
            executables = [(handle, context.lookup_export(handle, name)) for name, _, _ in exports]
            command_order = (0, 1, 1, 2, 2, 1, 2, 1, 2)
        else:
            executables = []
            for image, transaction, _ in images:
                handle = context.create_executable(image, transaction, "MLIR_AIE")
                stack.callback(context.release_executable, handle)
                executables.append((handle, context.lookup_export(handle, "MLIR_AIE")))
            command_order = (0, 0, 1, 1, 0, 1, 0, 1)
        print(json.dumps({"pdis": [hashlib.sha256(pdi).hexdigest() for _, _, pdi in images],
                          "created": observer.read()}))
        commands = ([command_order[:3], command_order[3:]] if args.same_chain
                    else [(label,) for label in command_order])
        for labels in commands:
            started = perf_counter_ns()
            for label in labels:
                handle, ordinal = executables[label]
                context.dispatch(handle, ordinal, bindings)
            context.synchronize()
            completed = perf_counter_ns()
            print(json.dumps({"exports": labels, "dispatch_ns": completed - started, **observer.read()}), flush=True)


if __name__ == "__main__":
    main()
