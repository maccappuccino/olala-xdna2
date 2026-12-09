"""Replay captured Olala expert descents with real BF16 weights."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from gguf import GGUFReader, GGMLQuantizationType
from ml_dtypes import bfloat16
import numpy as np

def load_dump(path):
    with path.open("rb") as f:
        shape = np.fromfile(f, dtype="<i4", count=4)
        return np.fromfile(f, dtype="<f4").reshape(tuple(shape[::-1]))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--capture", required=True, type=Path)
parser.add_argument("--model", required=True, type=Path)
parser.add_argument("--library", required=True, type=Path)
parser.add_argument("--threads", type=int, default=1, choices=range(1, 7))
args = parser.parse_args()
reader = GGUFReader(args.model)
library = c.CDLL(str(args.library.resolve()))
pointer = np.ctypeslib.ndpointer(flags="C_CONTIGUOUS")
for function in (library.dense_down, library.paired_down, library.dense_tiled_down, library.sparse_down, library.sparse_pair_down):
    function.argtypes = [pointer, pointer, pointer, pointer, c.c_int, c.c_int, c.c_int]
    function.restype = None

threads = args.threads
executor = ThreadPoolExecutor(threads)
results = {}
for layer in (0, 17, 35):
    tensor = next(t for t in reader.tensors if t.name == f"blk.{layer}.ffn_down_exps.weight")
    assert tensor.tensor_type == GGMLQuantizationType.BF16
    weights = tensor.data.view(np.uint16)
    activations = load_dump(args.capture / f"moe_relu_{layer:02d}.bin").reshape(-1, 768)
    ids = load_dump(args.capture / f"moe_sel_{layer:02d}.bin").reshape(-1).astype(int)
    used, remapped = np.unique(ids, return_inverse=True)
    ids = remapped.astype(np.int32)
    weights = np.ascontiguousarray(weights.reshape(256, -1, 768)[used])
    count, output, width = weights.shape
    assert (output, width) == (384, 768)
    start_pack = perf_counter_ns()
    packed = weights.reshape(count, output // 64, 64, width // 2, 2).transpose(0, 1, 3, 2, 4).copy()
    pack_ms = (perf_counter_ns() - start_pack) / 1e6
    order = np.argsort(ids, kind='stable')
    ids = ids[order]
    activation = activations[order].astype(bfloat16).view(np.uint16)
    ref = np.empty((len(ids), output), dtype=np.float32)
    actual = np.empty_like(ref)
    dense = np.empty_like(ref)
    tiled = np.empty_like(ref)
    sparse_pair = np.empty_like(ref)
    labels = [("dense", library.dense_down, weights, dense),
              ("paired", library.paired_down, weights, ref),
              ("tiled", library.dense_tiled_down, packed, tiled),
              ("sparse", library.sparse_down, packed, actual),
              ("sparse_pair", library.sparse_pair_down, packed, sparse_pair)]
    times = {key: [] for key, *_ in labels}
    cuts = np.linspace(0, len(ids), threads + 1, dtype=int)
    spans = [slice(a, b) for a, b in zip(cuts, cuts[1:])]
    for iteration in range(8):
        for label, fn, matrix, dst in labels if iteration % 2 == 0 else labels[::-1]:
            start = perf_counter_ns()
            if threads == 1:
                fn(matrix, activation, ids, dst, len(ids), width, output)
            else:
                jobs = [executor.submit(fn, matrix, activation[part], ids[part], dst[part],
                                        part.stop - part.start, width, output) for part in spans]
                for job in jobs:
                    job.result()
            if iteration >= 2:
                times[label].append((perf_counter_ns() - start) / 1e6)
    np.testing.assert_array_equal(dense, ref)
    np.testing.assert_array_equal(tiled, actual)
    np.testing.assert_array_equal(tiled, sparse_pair)
    results[layer] = {"threads": threads, "experts": count, "routes": len(ids), "shape": [output, width],
                      "pack_ms": pack_ms, "packed_bytes": packed.nbytes,
                      "l2": float(np.linalg.norm(actual - ref) / np.linalg.norm(ref)),
                      "dense_ms": median(times["dense"]), "paired_ms": median(times["paired"]), "tiled_ms": median(times["tiled"]), "sparse_ms": median(times["sparse"]),
                      "sparse_pair_ms": median(times["sparse_pair"])}
executor.shutdown()
print(json.dumps(results, indent=2))
