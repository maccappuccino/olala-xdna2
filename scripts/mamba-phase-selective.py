"""Compare Olala phase-sensitive columns at native GGML and FastFlowLM precision."""

import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from gguf import GGMLQuantizationType, GGUFReader
from ml_dtypes import bfloat16
import numpy as np


WINDOW, INPUT, HEADS, HEAD_STRIDE = 128, 1536, 48, 131
STATIC, DYNAMIC, ANGLES, PADDED = 6288, 1056, 32, 7680
ANGLE_START = STATIC + DYNAMIC - ANGLES
DT_COLUMNS = HEAD_STRIDE * np.arange(HEADS) + 128
ANGLE_COLUMNS = np.arange(ANGLE_START, ANGLE_START + ANGLES)
COLUMNS = {"angles32": ANGLE_COLUMNS, "dt48": DT_COLUMNS,
           "both80": np.concatenate((ANGLE_COLUMNS, DT_COLUMNS))}


class Projection:
    def __init__(self, path, weights, cpus):
        self.lib = ctypes.CDLL(str(path.resolve()))
        self.lib.olala_phase_projection_create.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.olala_phase_projection_create.restype = ctypes.c_void_p
        self.lib.olala_phase_projection_run.argtypes = [ctypes.c_void_p] * 3
        self.lib.olala_phase_projection_run.restype = ctypes.c_int
        self.lib.olala_phase_projection_destroy.argtypes = [ctypes.c_void_p]
        self.lib.olala_phase_projection_destroy.restype = None
        self.weights = np.ascontiguousarray(weights)
        self.result = np.empty((WINDOW, len(weights)), dtype=np.float32)
        self.result_address = self.result.ctypes.data
        ids = (ctypes.c_int * len(cpus))(*cpus)
        self.handle = self.lib.olala_phase_projection_create(self.weights.ctypes.data, len(weights), len(cpus), ids)
        if not self.handle:
            raise RuntimeError("could not create the selective projection graph")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lib.olala_phase_projection_destroy(self.handle)

    def run(self, source_address):
        status = self.lib.olala_phase_projection_run(self.handle, source_address, self.result_address)
        if status:
            raise RuntimeError(f"GGML projection status {status}")


def load_capture(directory, layer, windows):
    path = directory / f"block_{layer:02}_in.bin"
    with path.open("rb") as stream:
        width, rows, one, one2 = np.fromfile(stream, dtype="<i4", count=4)
        if (width, one, one2) != (INPUT, 1, 1) or rows < windows * WINDOW:
            raise ValueError(f"{path} does not contain {windows} contiguous M128 windows")
        result = np.fromfile(stream, dtype="<f4", count=windows * WINDOW * INPUT).reshape(windows, WINDOW, INPUT)
    if layer == 0 and (directory / "m_00_00_in.bin").exists():
        np.testing.assert_array_equal(result.view(np.uint32), np.fromfile(
            directory / "m_00_00_in.bin", dtype="<u4", offset=16, count=result.size).reshape(result.shape))
    return path, result


def weights_from_gguf(entries, layer):
    weights = []
    for suffix, rows in (("ssm_in", STATIC), ("ssm_in_dyn", DYNAMIC)):
        entry = entries[f"blk.{layer}.{suffix}.weight"]
        if entry.tensor_type != GGMLQuantizationType.BF16 or tuple(entry.shape) != (INPUT, rows):
            raise ValueError(f"unexpected BF16 projection weights: {entry.name}")
        weights.append(entry.data.view(np.uint16).reshape(rows, INPUT))
    bias = entries[f"blk.{layer}.ssm_dt_bias"]
    data = bias.data.view(bfloat16) if bias.tensor_type == GGMLQuantizationType.BF16 else bias.data
    return weights, data.reshape(HEADS).astype(np.float32)


def acquisition(args, layer, activations, capture_sha):
    path = args.projections / f"layer-{layer}-m128x{args.windows}-{capture_sha[:16]}.npz"
    if not args.acquire:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["capture_sha256"]) != capture_sha or int(archive["layer"]) != layer:
                raise ValueError(f"projection capture provenance mismatch: {path}")
            return archive["bf16_words"].view(bfloat16).astype(np.float32).reshape(-1, PADDED)
    import aie.iron as iron
    from aie.iron.device import NPU2
    from aie.utils.npukernel import NPUKernel

    bundle = args.bundle
    with iron.set_current_device(NPU2()):
        kernel = NPUKernel(bundle / "mamba-flm-128.xclbin", bundle / "mamba-flm-128.txn", num_host_bos=3)
        weight_path = bundle / f"layer-{layer}.bfp16"
        weights = iron.tensor(np.fromfile(weight_path, dtype=np.uint8), device="npu")
        target = iron.zeros((WINDOW * PADDED,), dtype=bfloat16, device="npu")
        captured = []
        for window in activations:
            source = iron.tensor(window.reshape(-1).astype(bfloat16), device="npu")
            kernel(source, weights, target)
            target._sync_from_device()
            captured.append(target.data.reshape(WINDOW, PADDED).view(np.uint16).copy())
    words = np.stack(captured)
    args.projections.mkdir(parents=True, exist_ok=True)
    np.savez(path, bf16_words=words, layer=layer, capture_sha256=capture_sha,
             packed_weights_sha256=sha256(weight_path.read_bytes()).hexdigest())
    return words.view(bfloat16).astype(np.float32).reshape(-1, PADDED)


def project(library, weights, activations, cpus):
    with Projection(library, weights, cpus) as projection:
        outputs = []
        for window in activations:
            projection.run(window.ctypes.data)
            outputs.append(projection.result.copy())
    return np.concatenate(outputs)


def rotary(angles, dt, bias):
    # Use FP64 accumulation to isolate projection differences from recurrent roundoff.
    positive = np.logaddexp(0.0, dt.astype(np.float64) + bias)
    angular = np.tanh(angles.astype(np.float64)) * np.pi
    phase = np.cumsum(positive[:, :, None] * angular[:, None, :], axis=0)
    return np.exp(1j * phase)


def phase_metrics(reference, candidate, offset):
    sample = candidate[offset]
    expected = reference[offset]
    difference = sample - expected
    circular = np.abs(np.angle(sample * np.conj(expected)))
    head, angle = np.unravel_index(circular.argmax(), circular.shape)
    return {"phase_rad_p95": float(np.percentile(circular, 95)), "phase_rad_max": float(circular.max()),
            "worst_head": int(head), "worst_angle_projection_column": ANGLE_START + int(angle),
            "complex_component_linf": float(max(np.max(np.abs(difference.real)), np.max(np.abs(difference.imag))))}


def projection_metrics(reference, candidate):
    difference = candidate.astype(np.float64) - reference
    return {"l2_relative": float(np.linalg.norm(difference) / np.linalg.norm(reference)),
            "linf": float(np.abs(difference).max())}


def analyze(args, entries, layer):
    path, activations = load_capture(args.capture, layer, args.windows)
    capture_sha = sha256(path.read_bytes()).hexdigest()
    npu = acquisition(args, layer, activations, capture_sha)
    (static, dynamic), bias = weights_from_gguf(entries, layer)
    reference_static = project(args.library, static, activations, args.cpus)
    reference_dynamic = project(args.library, dynamic, activations, args.cpus)
    weight_map = {"angles32": dynamic[-ANGLES:], "dt48": static[DT_COLUMNS]}
    weight_map["both80"] = np.concatenate(tuple(weight_map.values()))
    reference_angles, reference_dt = reference_dynamic[:, -ANGLES:], reference_static[:, DT_COLUMNS]
    npu_angles, npu_dt = npu[:, ANGLE_COLUMNS], npu[:, DT_COLUMNS]
    reference = rotary(reference_angles, reference_dt, bias)
    results = {"npu": rotary(npu_angles, npu_dt, bias)}
    checks = {}
    for name in COLUMNS:
        compact = project(args.library, weight_map[name], activations, args.cpus)
        if name == "angles32":
            angles, dt, matching = compact, npu_dt, reference_angles
        elif name == "dt48":
            angles, dt, matching = npu_angles, compact, reference_dt
        else:
            angles, dt = compact[:, :ANGLES], compact[:, ANGLES:]
            matching = np.concatenate((reference_angles, reference_dt), axis=1)
            results["both80_bf16_requantized"] = rotary(angles.astype(bfloat16).astype(np.float32),
                                                        dt.astype(bfloat16).astype(np.float32), bias)
        checks[name] = projection_metrics(matching, compact)
        results[name] = rotary(angles, dt, bias)
    return {"layer": layer, "capture_sha256": capture_sha,
            "projection_npu_vs_native": {"angles": projection_metrics(reference_angles, npu_angles),
                                         "dt": projection_metrics(reference_dt, npu_dt)},
            "compact_vs_full_native": checks,
            "prefixes": {name: [phase_metrics(reference, phase, (w + 1) * WINDOW - 1)
                                for w in range(args.windows)] for name, phase in results.items()}}, activations, weight_map


def benchmark(args, activations, weight_map):
    blocks = {name: [] for name in weight_map}
    addresses = [window.ctypes.data for window in activations]
    labels = tuple(weight_map)
    for name in (*labels, *reversed(labels)):
        with Projection(args.library, weight_map[name], args.cpus) as projection:
            for i in range(3):
                projection.run(addresses[i % len(addresses)])
            values = []
            for i in range(args.samples):
                address = addresses[i % len(addresses)]
                start = perf_counter_ns()
                projection.run(address)
                values.append((perf_counter_ns() - start) / 1000.)
        blocks[name].append(values)
    return {name: {"median_us": median(blocks[name][0] + blocks[name][1]), "blocks_us": blocks[name],
                   "weight_bytes": weights.nbytes, "output_bytes": WINDOW * len(weights) * 4}
            for name, weights in weight_map.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("capture", "model", "library", "projections"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--acquire", action="store_true", help="capture real NPU projections under the hardware lock")
    parser.add_argument("--samples", type=int, default=0, help="time the native corrections under the hardware lock")
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 17, 35])
    parser.add_argument("--cpus", type=int, nargs="+", default=[0, 2, 4, 1])
    parser.add_argument("--windows", type=int, default=3, choices=(2, 3, 4))
    args = parser.parse_args()
    if (args.acquire and args.bundle is None) or args.samples < 0 or len(set(args.cpus)) != len(args.cpus):
        parser.error("--acquire needs --bundle, the sample count must be nonnegative and CPUs distinct")
    reader = GGUFReader(args.model)
    entries = {entry.name: entry for entry in reader.tensors}
    results = []
    for layer in args.layers:
        report, activations, weight_map = analyze(args, entries, layer)
        if args.samples and layer == args.layers[0]:
            report["native_correction_m128"] = benchmark(args, activations, weight_map)
        results.append(report)
    print(json.dumps({"windows": args.windows, "cpus": args.cpus, "layers": results}, indent=2))


if __name__ == "__main__":
    main()
