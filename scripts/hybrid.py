"""Run the patched CPU engine with one Olala projection on XDNA 2."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys

import aie.utils
import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, dequantize
from iron.operators import GEMV
from ml_dtypes import bfloat16

from hrx_projection import Projection


@contextmanager
def iron_projection(weights, columns):
    tiling = {} if columns is None else {"num_aie_columns": columns}
    op = GEMV(M=1536, K=384, **tiling)
    op.compile()
    tensor_class = aie.utils.DEFAULT_TENSOR_CLASS
    device_weights = tensor_class(weights)
    device_activation = tensor_class((384,), dtype=bfloat16)
    device_output = tensor_class(op.C.host_shape, dtype=op.C.host_dtype)

    def project(activation):
        device_activation.data[:] = activation
        op(device_weights, device_activation, device_output)
        return device_output.numpy().astype(np.float32)

    yield project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--columns", type=int, choices=(2, 4, 8))
    parser.add_argument("--persistent-hrx", action="store_true")
    parser.add_argument("--prefill-only", action="store_true")
    parser.add_argument("--verify-projection", action="store_true",
                        help="compare each NPU result with NumPy FP32; exclude this run from timing")
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("engine_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    reader = GGUFReader(args.model)
    name = "blk.0.ffn_latent_up.weight"
    tensor = next((tensor for tensor in reader.tensors if tensor.name == name), None)
    if tensor is None or tensor.tensor_type != GGMLQuantizationType.BF16:
        parser.error(f"model must provide {name} in BF16")
    weights = np.ascontiguousarray(dequantize(tensor.data, tensor.tensor_type), dtype=bfloat16)
    if weights.shape != (1536, 384):
        parser.error(f"unexpected projection shape {weights.shape}")
    reference_weights = weights.astype(np.float32).T if args.verify_projection else None
    max_error = 0.0

    create_projection = Projection if args.persistent_hrx else iron_projection
    supervisor, worker = socket.socketpair()
    completed = Counter()
    with supervisor, worker, ExitStack() as resources:
        if args.prefill_only:
            operators = {
                tokens: resources.enter_context(Projection(weights, args.columns, tokens))
                for tokens in (128, 512)
            }
        else:
            operators = {1: resources.enter_context(create_projection(weights, args.columns))}
        env = os.environ | {
            "OLALA_NO_FUSED_MOE": "1",
            "OLALA_XDNA2_PROJECTION_V2_FD": str(worker.fileno()),
        }
        env.pop("OLALA_XDNA2_PREFILL_ONLY", None)
        if args.prefill_only:
            env["OLALA_XDNA2_PREFILL_ONLY"] = "1"
        with subprocess.Popen(
            [args.engine, *args.engine_args, "-m", args.model, "-ngl", "0"],
            env=env,
            pass_fds=(worker.fileno(),),
        ) as process:
            worker.close()
            try:
                with supervisor.makefile("rb") as requests:
                    while header := requests.read(4):
                        tokens, = struct.unpack("=I", header)
                        if tokens not in operators:
                            raise ValueError(f"unsupported projection batch: {tokens}")
                        payload = requests.read(tokens * 384 * 4)
                        if len(payload) != tokens * 384 * 4:
                            raise EOFError("incomplete projection request")
                        activation = np.frombuffer(payload, dtype=np.float32)
                        if tokens != 1:
                            activation = activation.reshape(tokens, 384)
                        result = operators[tokens](activation)
                        if reference_weights is not None:
                            expected = activation @ reference_weights
                            scale = max(float(np.linalg.norm(expected)), 1e-12)
                            error = float(np.linalg.norm(result - expected)) / scale
                            if not error < 0.01:
                                raise ValueError(f"relative projection error {error:.6g} for {tokens} tokens")
                            max_error = max(max_error, error)
                        supervisor.sendall(result.tobytes())
                        completed[tokens] += 1
            except BaseException:
                process.terminate()
                raise
            status = process.wait()
    print(f"XDNA 2 completed Olala projection dispatches: {sum(completed.values())}; "
          f"by batch: {dict(sorted(completed.items()))}", file=sys.stderr)
    if args.verify_projection:
        print(f"Maximum relative L2 projection error: {max_error:.6g}", file=sys.stderr)
    if status or not completed:
        raise SystemExit(status if status > 0 else 1)


if __name__ == "__main__":
    main()
