"""Reuse an IRON GEMV executable and immutable weights across dispatches."""

import numpy as np
from aie.utils.hostruntime.hrxruntime.context import HRXContext
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
from iron.common import Precision
from iron.operators import GEMM, GEMV
from ml_dtypes import bfloat16


class Projection:
    def __init__(self, weights, columns=None, tokens=1):
        rows, input_size = weights.shape
        tiling = {} if columns is None else {"num_aie_columns": columns}
        if tokens == 1:
            op = GEMV(M=rows, K=input_size, **tiling)
            activation_shape = (input_size,)
        else:
            op = GEMM(M=tokens, K=input_size, N=rows, b_col_maj=True,
                      precision=Precision.HIGHEST, **tiling)
            activation_shape = (tokens, input_size)
        artifacts = op.compile()
        if artifacts.full_elf or artifacts.insts is None or len(artifacts.designs) != 1:
            raise RuntimeError("expected a single IRON xclbin and a fixed instruction stream")
        self.columns = op.resolved().num_aie_columns
        self.context = HRXContext.get()
        self.weights = HRXTensor(weights)
        self.activation = HRXTensor(activation_shape, dtype=bfloat16)
        self.output = HRXTensor(op.C.host_shape, dtype=op.C.host_dtype)
        args = (self.weights, self.activation) if tokens == 1 else (self.activation, self.weights)
        self.bindings = [
            (tensor.buffer_object(), 0, tensor.nbytes_alloc())
            for tensor in (*args, self.output)
        ]
        self.activation_binding = self.bindings[1 if tokens == 1 else 0]
        self.exe = self.context.create_executable(
            artifacts.image.read_bytes(), artifacts.insts.read_bytes(), "MLIR_AIE"
        )
        try:
            self.ordinal = self.context.lookup_export(self.exe, "MLIR_AIE")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.context.release_executable(self.exe)

    def __call__(self, activation):
        np.copyto(self.activation.data, activation, casting="unsafe")
        self.context.flush_range(*self.activation_binding)
        self.context.dispatch(self.exe, self.ordinal, self.bindings)
        self.context.synchronize()
        self.context.invalidate_range(*self.bindings[2])
        return self.output.data.astype(np.float32)
