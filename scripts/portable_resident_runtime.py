"""Use the SDK's historical HRX host tensors and packers without its compiler."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
from ml_dtypes import bfloat16

from aie.utils.hostruntime.hrxruntime import HRXContext
from aie.utils.hostruntime.hrxruntime import _bindings as hrx_bindings
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
from resident_packing import pack_b
from gguf import GGMLQuantizationType


def unused_compiler(*args, **kwargs):
    raise RuntimeError("the portable worker accepts only the resident image")


def zeros(shape, dtype, device):
    # A concrete array uses the SDK's runtime allocation path directly.
    return HRXTensor(np.zeros(shape, dtype=dtype), device=device)


def set_current_device(_):
    return nullcontext()


def NPU2():
    return None


iron = SimpleNamespace(zeros=zeros, tensor=HRXTensor, set_current_device=set_current_device)
NPUKernel = unused_compiler


def pack_layer(entries, layer, output):
    """Use the archived Wi and Wo layouts of the 8/24 image."""
    def rows(name, count, width):
        tensor = entries[f"blk.{layer}.{name}.weight"]
        if tensor.tensor_type != GGMLQuantizationType.BF16 or tuple(tensor.shape) != (width, count):
            raise ValueError(f"unexpected BF16 weight shape for {tensor.name}")
        return tensor.data.view(bfloat16).reshape(count, width)

    if output:
        combined = rows("attn_output", 1536, 3072)
    else:
        combined = np.zeros((7680, 1536), dtype=bfloat16)
        combined[:6288] = rows("ssm_in", 6288, 1536)
        combined[6288:7344] = rows("ssm_in_dyn", 1056, 1536)
    return pack_b(combined.T, k_tile=512, n_tile=64, s=8, t=8, ct_k=128, bfp16=True)
