"""Compare simple weight formats on six official BF16 Olala Mamba tensors."""

import argparse
from pathlib import Path
import numpy as np
from gguf import GGUFReader
from ml_dtypes import bfloat16
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
model = parser.parse_args().model
r = GGUFReader(model)
rng = np.random.default_rng(42)
x = rng.standard_normal((32, 1536), dtype=np.float32).astype(bfloat16).astype(np.float32)
names = {f"blk.{layer}.{suffix}.weight" for layer in (0, 15, 28)
         for suffix in ("ssm_in", "ssm_in_dyn")}
for t in r.tensors:
    if t.name not in names:
        continue
    w = t.data.view(bfloat16).reshape(-1, 1536).astype(np.float32)
    expected = x @ w.T
    scale = np.maximum(abs(w).max(axis=1, keepdims=True) / 127, 1e-20)
    weights8 = np.rint(w / scale).clip(-127, 127) * scale
    powers = np.exp2(np.ceil(np.log2(scale)))
    weights8pow = np.rint(w / powers).clip(-127, 127) * powers
    grp = w.reshape(len(w), -1, 128)
    mins = grp.min(axis=2, keepdims=True)
    s4 = np.maximum((grp.max(axis=2, keepdims=True) - mins) / 15, 1e-20)
    weights4 = (np.rint((grp - mins) / s4).clip(0, 15) * s4 + mins).reshape(w.shape)
    amax = np.max(abs(x), axis=1, keepdims=True)
    xa = np.rint(x / (amax / 127)) * (amax / 127)
    xpow = np.exp2(np.ceil(np.log2(amax / 127)))
    x2 = np.rint(x / xpow).clip(-127, 127) * xpow
    candidates = {
        "W8A16": (x, weights8),
        "W8A16-pow2": (x, weights8pow),
        "W4A16-G128": (x, weights4),
        "W8A8": (xa, weights8),
        "W8A8-pow2": (x2, weights8pow),
    }
    metrics = {}
    for name, (activations, weights) in candidates.items():
        got = activations @ weights.astype(bfloat16).astype(np.float32).T
        metrics[name] = round(float(np.linalg.norm(got - expected) / np.linalg.norm(expected)) * 100, 3)
    print(t.name, metrics, flush=True)
