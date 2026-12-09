"""Check and compare native BF16 and paired EBS8 A production on an Olala capture."""

import argparse
import ctypes
import json
from pathlib import Path
from runpy import run_path
from statistics import median
from time import perf_counter_ns

from ml_dtypes import bfloat16
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--rows", type=int, choices=(128, 256, 512), default=512)
    parser.add_argument("--joins", type=int, default=2)
    parser.add_argument("--half", type=int, default=2)
    parser.add_argument("--chunk", type=int, default=1)
    parser.add_argument("--k-tile", type=int, default=512)
    parser.add_argument("--ct-k", type=int, default=128)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    rows, width = args.rows, 1536
    slab = args.joins * args.half * args.chunk * 64
    if (min(args.joins, args.half, args.chunk, args.k_tile, args.ct_k, args.samples) <= 0
            or rows % slab or width % args.k_tile or args.k_tile % args.ct_k or args.ct_k % 8):
        parser.error("invalid panel geometry or sample count")

    with args.capture.open("rb") as stream:
        shape = tuple(np.fromfile(stream, dtype="<i4", count=4))
        payload = np.fromfile(stream, dtype="<f4")
    if len(shape) != 4 or shape[0] != width or shape[1] < rows or shape[2:] != (1, 1) or payload.size != shape[0] * shape[1]:
        raise ValueError(f"{args.capture}: invalid shape or payload")
    source = payload.reshape(-1, width)[:rows]
    if not np.isfinite(source).all():
        raise ValueError(f"{args.capture}: the native producer requires finite activations")
    size = ctypes.c_size_t
    library = ctypes.CDLL(str(args.library.resolve()))
    pack = library.olala_pack_a
    pack.argtypes = [ctypes.c_void_p, ctypes.c_void_p, *([size] * 6), ctypes.c_int, ctypes.c_int]
    pack.restype = ctypes.c_int
    geometry = (rows, args.joins, args.half, args.chunk, args.k_tile, args.ct_k)

    def invoke(origin, destination, fp32, ebs8):
        result = pack(origin.ctypes.data, destination.ctypes.data, *geometry, fp32, ebs8)
        if result:
            raise RuntimeError(f"native producer failed with status {result}")

    oracle = run_path(str(Path(__file__).with_name("pack-bfp16-a.py")))

    def verify(data):
        bf16 = data.astype(bfloat16)
        units = rows // slab
        values = bf16.reshape(args.joins, units, args.chunk, args.half, 8, 8, width // args.k_tile,
                              args.k_tile // args.ct_k, args.ct_k // 8, 8)
        ordered = np.ascontiguousarray(values.transpose(0, 3, 1, 6, 7, 2, 4, 8, 5, 9))
        expected_bf16 = ordered.view(np.uint16).ravel()
        compact = oracle["pack_ebs8"](ordered)
        tiles = compact.reshape(*compact.shape[:5], args.chunk * 8, args.ct_k // 8, 8, 9)
        expected_ebs8 = oracle["interleave_tile_pairs"](tiles).ravel()

        variants = {}
        for label, src, fp32 in (("fp32", data, True), ("bf16", bf16, False)):
            for fmt, expected, ebs8 in (("ordered_bf16", expected_bf16, False), ("paired_ebs8", expected_ebs8, True)):
                dst = np.empty_like(expected)
                invoke(src, dst, fp32, ebs8)
                np.testing.assert_array_equal(dst, expected)
                variants[f"{label}_to_{fmt}"] = (src, dst, src.ctypes.data, dst.ctypes.data, fp32, ebs8)
        return variants

    variants = verify(source)
    # Cover signed subnormals, mixed exponents, ties and positive exponent carry.
    subnormal = np.arange(128, dtype=np.uint16)
    edges = np.concatenate((subnormal, subnormal | 0x8000, np.array(
        [0x0080, 0x0081, 0x00ff, 0x3f01, 0x3f03, 0x3fff, 0xbfff, 0x4000,
         0x3f00, 0x3f00, 0x3f00, 0x3f00, 0x3f00, 0x3f00, 0x3f00, 0x3fff], dtype=np.uint16)))
    edge_data = np.resize(edges, source.size).view(bfloat16).astype(np.float32).reshape(source.shape)
    verify(edge_data)

    summary = {"geometry": geometry, "exact_for_capture_and_edges": True, "times_us": {}}
    if not args.verify_only:
        times = {key: [] for key in variants}
        for _, _, src, dst, fp32, ebs8 in variants.values():
            if pack(src, dst, *geometry, fp32, ebs8):
                raise RuntimeError("native producer warmup failed")
        # Counterbalance traversal order while keeping the same caller and destination allocation.
        for sample in range(args.samples):
            keys = tuple(variants)
            for key in keys if sample % 2 == 0 else reversed(keys):
                _, _, src, dst, fp32, ebs8 = variants[key]
                start = perf_counter_ns()
                status = pack(src, dst, *geometry, fp32, ebs8)
                times[key].append((perf_counter_ns() - start) / 1000)
                if status:
                    raise RuntimeError(f"native producer failed with status {status}")
        summary["times_us"] = {key: {"median": median(value), "p95": float(np.percentile(value, 95))}
                               for key, value in times.items()}

    print(json.dumps(summary))


if __name__ == "__main__":
    main()
