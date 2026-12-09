"""Verify a native AIE2P projection against packed INT8 and original BF16 weights."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
from gguf import GGUFReader, dequantize
from iron.operators import GEMV
from ml_dtypes import bfloat16
import numpy as np


KERNEL = Path(__file__).resolve().parents[1] / "src/quantized_expert_tile.cc"


@iron.jit
def expert(a: In, w: In, y: Out, *, inputs: CompileTime[int], outputs: CompileTime[int],
           columns: CompileTime[int]):
    weight_size = inputs * 8 + inputs // 32 * 16
    activation_type = np.ndarray[(inputs * 8,), np.dtype[np.int8]]
    weight_type = np.ndarray[(weight_size,), np.dtype[np.int8]]
    output_type = np.ndarray[(8,), np.dtype[np.float32]]
    if outputs % (8 * columns):
        raise ValueError("the output tiles must divide evenly between columns")
    tiles = outputs // 8
    per_column = tiles // columns
    activation = [ObjectFifo(activation_type, name=f"activation_{col}", depth=1) for col in range(columns)]
    weights = [ObjectFifo(weight_type, name=f"weights_{col}", depth=2) for col in range(columns)]
    output = [ObjectFifo(output_type, name=f"output_{col}", depth=2) for col in range(columns)]
    kernel = ExternalFunction("quantized_expert_tile", source_file=str(KERNEL),
                              arg_types=[activation_type, weight_type, output_type],
                              compile_flags=["-O3", f"-DINPUTS={inputs}"])

    def core(a, w, y, project):
        x = a.acquire(1)
        for _ in range_(per_column):
            project(x, w.acquire(1), y.acquire(1))
            w.release(1)
            y.release(1)
        a.release(1)

    workers = [Worker(core, fn_args=[a.cons(), w.cons(), y.prod(), kernel], tile=Tile(col, 2))
               for col, (a, w, y) in enumerate(zip(activation, weights, output))]

    def taps(width):
        return [TensorAccessPattern((tiles, width), col * per_column * width,
                                    [1, 1, per_column, width], [0, 0, width, 1])
                for col in range(columns)]

    weight_taps, output_taps = taps(weight_size), taps(8)

    def transfer(a, w, y, *handles):
        for col in range(columns):
            handles[col].fill(a)
            handles[columns + col].fill(w, weight_taps[col])
        for col in range(columns):
            handles[2 * columns + col].drain(y, output_taps[col], wait=True)

    all_weights = np.ndarray[(outputs // 8 * weight_size,), np.dtype[np.int8]]
    all_outputs = np.ndarray[(outputs,), np.dtype[np.float32]]
    runtime = Runtime(transfer, [activation_type, all_weights, all_outputs]
                      + [fifo.prod(tile=Tile(col, 0)) for col, fifo in enumerate(activation)]
                      + [fifo.prod(tile=Tile(col, 0)) for col, fifo in enumerate(weights)]
                      + [fifo.cons(tile=Tile(col, 0)) for col, fifo in enumerate(output)])
    return Program(NPU2(), runtime, workers=workers).resolve_program()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--columns", type=int, action="append")
    args = parser.parse_args()
    devices = [device for device in json.loads(args.probe.read_text())["data"]["devices"]
               if device.get("usable") and device.get("target_family") == "npu2"]
    if len(devices) != 1:
        parser.error("the experiment requires one usable NPU2 in the FastFlow probe")
    device, = devices
    metadata = device["ioctl"]["aie_metadata"]
    ceiling = metadata["columns"]
    if not ceiling or metadata["rows"] < 3:
        parser.error("the reported AIE geometry cannot place this graph")
    sweep = args.columns if args.columns is not None else [1 << i for i in range(ceiling.bit_length())]
    if any(not 1 <= columns <= ceiling for columns in sweep):
        parser.error("a column count exceeds the device geometry")
    manifest = json.loads(args.manifest.read_text())
    source = {tensor.name: tensor for tensor in GGUFReader(args.model).tensors}
    rng = np.random.default_rng(42)
    report = {"device": {key: device[key] for key in ("device", "revision", "fw_version")},
              "geometry": metadata, "projections": {}}
    with iron.set_current_device(NPU2()):
        for entry in manifest["tensors"]:
            inputs, outputs = entry["inputs"], entry["outputs"]
            packed = np.memmap(args.manifest.parent / entry["file"], mode="r", dtype=np.int8,
                               shape=(entry["experts"], outputs // 8, entry["tile_bytes"]))
            x = rng.standard_normal(inputs, dtype=np.float32)
            scale = np.max(np.abs(x)) / 127
            q = np.rint(x / scale).clip(-127, 127).astype(np.int8)
            a = np.zeros((inputs // 8, 8, 8), dtype=np.int8)
            a[:, 0, :] = q.reshape(-1, 8)
            activation = iron.tensor(a.ravel(), device="npu")
            output = iron.zeros((outputs,), dtype=np.float32, device="npu")
            candidates = [columns for columns in sweep if outputs % (8 * columns) == 0]
            if not candidates:
                raise ValueError(f"{entry['name']}: no candidate divides the output tiles")
            results = {columns: [] for columns in candidates}
            for index in (0, 17, 255):
                tiles = packed[index]
                codes = tiles[:, :entry["scale_offset"]].reshape(-1, inputs // 32, 32, 8)
                scales = tiles[:, entry["scale_offset"]:].copy().view("<f2").reshape(-1, inputs // 32, 8)
                partials = np.einsum("tgkc,gk->tgc", codes.astype(np.int32), q.reshape(-1, 32).astype(np.int32))
                reference = np.sum(partials * scales.astype(np.float32), axis=1).ravel() * scale
                weights = iron.tensor(tiles.copy().ravel(), device="npu")
                baseline = dequantize(source[entry["name"]].data[index], source[entry["name"]].tensor_type) @ x
                for columns in candidates:
                    expert(activation, weights, output, inputs=inputs, outputs=outputs, columns=columns)
                    actual = output.numpy() * scale
                    np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=1e-5)
                    results[columns].append(float(np.linalg.norm(actual - baseline) / np.linalg.norm(baseline)))
            bf16 = GEMV(M=outputs, K=inputs)
            bf16_weights = HRXTensor(np.ascontiguousarray(
                dequantize(source[entry["name"]].data[index], source[entry["name"]].tensor_type),
                dtype=bfloat16,
            ))
            bf16_input = HRXTensor(np.ascontiguousarray(x.reshape(bf16.B.host_shape), dtype=bfloat16))
            bf16_output = HRXTensor(bf16.C.host_shape, dtype=bf16.C.host_dtype)
            bf16(bf16_weights, bf16_input, bf16_output)
            bf16_values = bf16_output.numpy().astype(np.float32).reshape(-1)
            bf16_error = float(np.linalg.norm(bf16_values - baseline) / np.linalg.norm(baseline))

            def measure(dispatch):
                samples = []
                dispatch()
                for _ in range(25):
                    begin = perf_counter_ns()
                    dispatch()
                    samples.append((perf_counter_ns() - begin) / 1000)
                return median(samples)

            timings = {}
            for columns in candidates:
                timings[columns] = measure(lambda: expert(activation, weights, output,
                                                         inputs=inputs, outputs=outputs, columns=columns))
            report["projections"][entry["name"]] = {
                "selected_columns": min(timings, key=timings.get),
                "int8_median_us_by_columns": timings,
                "bf16_median_us": measure(lambda: bf16(bf16_weights, bf16_input, bf16_output)),
                "int8_max_relative_l2_to_fp32": max(max(errors) for errors in results.values()),
                "bf16_relative_l2_to_fp32": bf16_error,
                "int8_weight_bytes": entry["expert_bytes"],
                "bf16_weight_bytes": inputs * outputs * 2,
            }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
