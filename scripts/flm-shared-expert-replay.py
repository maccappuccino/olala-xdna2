"""Replay Olala's M128 dense shared expert with a BFP16 ReLU² epilogue."""

import argparse
from contextlib import contextmanager, ExitStack
import ctypes
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import shutil
from statistics import median, quantiles
from time import perf_counter_ns
from unittest.mock import patch

import aie.iron as iron
from aie.iron.device import NPU2
from aie.iron.kernels import fused
from aie.utils.hostruntime.hrxruntime import _bindings as hrx
from aie.utils.hostruntime.hrxruntime.context import HRXContext
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
from gguf import GGMLQuantizationType, GGUFReader
from iron.common import Precision
from iron.operators.flm import ProjectionGEMM
from iron.operators.flm.gemm import op
from iron.operators.flm.gemm.design import Epilogue
from ml_dtypes import bfloat16
import numpy as np


TOKENS, WIDTH = 128, 1536
SHAPE = (TOKENS, WIDTH)
LAYERS = (0, 17, 35)


@contextmanager
def relu2_epilogue(directory):
    source = fused._kernel_source("fused/fused_mm_tile.cc")
    header = source.with_name("mm_fused.h").read_text()
    original = "      f = gelu_vec<V>(f);"
    replacement = """      {
        aie::accum<accfloat, V> a;
        a.from_vector(f);
        const auto x = aie::max(a.template to_vector<bfloat16>(), aie::zeros<bfloat16, V>());
        return aie::mul(x, x).template to_vector<bfloat16>();
      }"""
    if header.count(original) != 1:
        raise RuntimeError("Unexpected SDK epilogue")
    header = header.replace(original, replacement)
    for include in ("../aie_kernel_utils.h", "../common/activations.h", "../common/zero.h",
                    "mm_fused_mmul.h"):
        header = header.replace(f'"{include}"', f'"{(source.parent / include).resolve()}"')
    digest = sha256(header.encode()).hexdigest()
    directory.mkdir(exist_ok=True)
    (directory / "mm_fused.h").write_text(header)
    override = directory / source.name
    override.write_text(source.read_text() + f"\n// Olala ReLU2 epilogue {digest}\n")
    design_key = ProjectionGEMM.design_key
    config_name = ProjectionGEMM.config_name.fget

    def variant_key(instance):
        operator, parameters = design_key(instance)
        return operator, parameters + (("olala_relu2", digest),)

    with (
        patch.object(fused, "_kernel_source", return_value=override),
        patch.object(op, "_FRAMES", {}),
        patch.object(ProjectionGEMM, "design_key", variant_key),
        patch.object(ProjectionGEMM, "config_name",
                     property(lambda instance: f"{config_name(instance)}_relu2_{digest[:12]}")),
    ):
        yield


def read_input(capture, layer):
    path = capture / f"post_mixer_{layer:02d}.bin"
    with path.open("rb") as stream:
        shape = tuple(np.fromfile(stream, dtype="<i4", count=4))
        if shape != (WIDTH, TOKENS, 1, 1):
            raise ValueError(f"{path}: unexpected GGML dimensions {shape}")
        return np.fromfile(stream, dtype="<f4").reshape(SHAPE)


def read_weights(tensors, layer):
    matrices = []
    for direction in ("up", "down"):
        tensor = tensors[f"blk.{layer}.ffn_{direction}_shexp.weight"]
        if tensor.tensor_type != GGMLQuantizationType.BF16 or tuple(tensor.shape) != (WIDTH, WIDTH):
            raise ValueError(f"{tensor.name}: unexpected shared expert weight")
        matrices.append(tensor.data.view(bfloat16).reshape(WIDTH, WIDTH))
    return matrices


def export_bundle(directory, up, down, mamba, tensors):
    directory.mkdir()
    for name, operator in (("shared-up", up), ("shared-down", down), ("mamba-flm", mamba)):
        artifacts = operator.compile()
        shutil.copyfile(artifacts.image, directory / f"{name}-128.xclbin")
        shutil.copyfile(artifacts.insts, directory / f"{name}-128.txn")
    for layer in range(36):
        for direction, weights in zip(("up", "down"), read_weights(tensors, layer)):
            up.pack_b(weights.T).tofile(directory / f"layer-{layer}-{direction}.bfp16")


def replay(ctx, up, down, mamba, activation, weights, routing, previous, reference_bundle, trials):
    with ExitStack() as stack:
        def load(operator):
            artifacts = operator.compile()
            image = artifacts.image.read_bytes()
            txn = artifacts.insts.read_bytes()
            handle = ctx.create_executable(image, txn, "MLIR_AIE")
            stack.callback(ctx.release_executable, handle)
            return image, txn, handle, ctx.lookup_export(handle, "MLIR_AIE")

        up_image, up_txn, up_handle, up_ordinal = load(up)
        down_image, down_txn, down_handle, down_ordinal = load(down)
        if up_image != down_image or up_txn == down_txn:
            raise RuntimeError("Expected distinct transactions on one image")

        x = HRXTensor(activation.astype(bfloat16))
        hidden = HRXTensor(SHAPE, dtype=bfloat16)
        result = HRXTensor(SHAPE, dtype=bfloat16)
        w_up, w_down = (HRXTensor(up.pack_b(w.T)) for w in weights)

        def bind(*tensors):
            return [(t.buffer_object(), 0, t.nbytes_alloc()) for t in tensors]

        commands = [(up_handle, up_ordinal, bind(x, w_up, hidden)),
                    (down_handle, down_ordinal, bind(hidden, w_down, result))]
        input_image, _, input_handle, input_ordinal = load(mamba)
        if input_image != up_image:
            raise RuntimeError("The mixer input and shared expert must share one image")
        input_a, input_weights = previous
        mixer_x = HRXTensor(input_a)
        mixer_w = HRXTensor(mamba.pack_b(input_weights.T))
        mixer_out = HRXTensor(mamba.C.host_shape, dtype=bfloat16)
        mixer_bindings = bind(mixer_x, mixer_w, mixer_out)

        def precede_with_mixer():
            ctx.dispatch(input_handle, input_ordinal, mixer_bindings)
            ctx.synchronize()

        if reference_bundle:
            original = reference_bundle / "mamba-flm-128"
            original_input = ctx.create_executable(original.with_suffix(".xclbin").read_bytes(),
                                                   original.with_suffix(".txn").read_bytes(), "MLIR_AIE")
            stack.callback(ctx.release_executable, original_input)
            ctx.dispatch(original_input, ctx.lookup_export(original_input, "MLIR_AIE"), mixer_bindings)
            ctx.synchronize()
            mixer_out._sync_from_device()
            original_output = mixer_out.data.copy()
            precede_with_mixer()
            mixer_out._sync_from_device()
            np.testing.assert_array_equal(mixer_out.data, original_output)

        def execute(mode):
            if mode == "chained":
                ctx.dispatch_chain(commands)
                ctx.synchronize()
            else:
                for command in commands:
                    ctx.dispatch(*command)
                    ctx.synchronize()
            result._sync_from_device()

        for _ in range(3):
            execute("split")
        ref_device = result.data.copy()
        fp32_up, fp32_down = (w.astype(np.float32).T for w in weights)
        ref_cpu = np.maximum(activation @ fp32_up, 0) ** 2 @ fp32_down
        observed = ref_device.astype(np.float32)
        error = np.linalg.norm(observed - ref_cpu) / np.linalg.norm(ref_cpu)
        if not np.isfinite(error) or error >= 0.04:
            raise RuntimeError(f"shared expert relative L2 is {error:.6f}")
        samples = {mode: [] for mode in ("split", "chained")}
        for i in range(trials):
            for mode in (("split", "chained") if i % 2 == 0 else ("chained", "split")):
                start = perf_counter_ns()
                execute(mode)
                samples[mode].append((perf_counter_ns() - start) / 1000)
                np.testing.assert_array_equal(result.data, ref_device)
        overlap = measure_overlap(ctx, commands, result, ref_device, activation, routing,
                                  precede_with_mixer, trials)
        return {"relative_l2_vs_fp32": float(error), "image_sha256": sha256(up_image).hexdigest(),
                "mamba_matches_reference_bitwise": bool(reference_bundle),
                "dispatch_microseconds": {
                    mode: {"median": median(values), "p95": quantiles(values, n=20)[18]}
                    for mode, values in samples.items()}, "with_cpu_routing_frontend": overlap}


def measure_overlap(ctx, commands, result, expected, activation, routing, precede, trials):
    router, latent = routing
    logits = np.empty((TOKENS, router.shape[-1]), dtype=np.float32)
    latent_result = np.empty((TOKENS, latent.shape[-1]), dtype=np.float32)
    def run_cpu():
        np.matmul(activation, router, out=logits)
        np.matmul(activation, latent, out=latent_result)

    run_cpu()
    expected_logits, expected_latent = logits.copy(), latent_result.copy()
    library = hrx.lib._cdll
    flush, wait, query = (getattr(library, f"hrx_stream_{name}") for name in ("flush", "wait", "query"))
    for function in (flush, wait):
        function.argtypes = [ctypes.c_void_p]
        function.restype = ctypes.c_void_p
    query.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_bool)]
    query.restype = ctypes.c_void_p
    completed = ctypes.c_bool()
    submit_times, wait_times = [], []
    completed_after_submit = 0
    samples = {"serial": [], "overlap": []}
    for i in range(trials):
        for mode in (("serial", "overlap") if i % 2 == 0 else ("overlap", "serial")):
            precede()
            start = perf_counter_ns()
            ctx.dispatch_chain(commands)
            if mode == "serial":
                ctx.synchronize()
                run_cpu()
            else:
                submit_start = perf_counter_ns()
                hrx._check(flush(ctx.stream), "submit the shared expert chain")
                submit_times.append((perf_counter_ns() - submit_start) / 1000)
                hrx._check(query(ctx.stream, ctypes.byref(completed)), "query the shared expert chain")
                completed_after_submit += completed.value
                run_cpu()
                wait_start = perf_counter_ns()
                hrx._check(wait(ctx.stream), "join the shared expert chain")
                wait_times.append((perf_counter_ns() - wait_start) / 1000)
            result._sync_from_device()
            samples[mode].append((perf_counter_ns() - start) / 1000)
            np.testing.assert_array_equal(result.data, expected)
            np.testing.assert_array_equal(logits, expected_logits)
            np.testing.assert_array_equal(latent_result, expected_latent)
    return {"median_submit_us": median(submit_times), "median_join_us": median(wait_times),
            "completed_after_submit": completed_after_submit, "trials": trials,
            "preceded_by_same_image_mamba_projection": True,
            **{mode: {"median_us": median(values), "p95_us": quantiles(values, n=20)[18]}
               for mode, values in samples.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("capture", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compile-only", action="store_true")
    mode.add_argument("--export-bundle", type=Path)
    parser.add_argument("--reference-bundle", type=Path)
    args = parser.parse_args()
    short_layout = run_path(str(Path(__file__).with_name("flm-short-shape.py")))["short_projection_layout"]
    with iron.set_current_device(NPU2()), short_layout(4), relu2_epilogue(args.capture / "kernel"):
        operands = dict(M=TOKENS, K=WIDTH, N=WIDTH, precision=Precision.MEDIUM, bfp16_b=True, ct_k=128)
        up = ProjectionGEMM(**operands, epilogue=Epilogue.GELU)
        down = ProjectionGEMM(**operands)
        mamba = ProjectionGEMM(**(operands | {"N": 7680}))
        if args.compile_only:
            for operator in (up, down, mamba):
                artifacts = operator.compile()
                print(operator.epilogue, artifacts.image, artifacts.insts, flush=True)
            return

        tensors = {tensor.name: tensor for tensor in GGUFReader(args.model).tensors}
        if args.export_bundle:
            export_bundle(args.export_bundle, up, down, mamba, tensors)
            return
        mixer_weights = np.zeros((7680, WIDTH), dtype=bfloat16)
        for field, start, end in (("ssm_in", 0, 6288), ("ssm_in_dyn", 6288, 7344)):
            data = tensors[f"blk.0.{field}.weight"]
            if data.tensor_type != GGMLQuantizationType.BF16 or tuple(data.shape) != (WIDTH, end - start):
                raise ValueError(f"{data.name}: unexpected mixer weight")
            mixer_weights[start:end] = data.data.view(bfloat16).reshape(end - start, WIDTH)
        mixer_input = np.fromfile(args.capture / "block_00_in.bin", dtype="<f4", offset=16)
        previous = (mixer_input.reshape(SHAPE).astype(bfloat16), mixer_weights)
        for layer in LAYERS:
            weights = read_weights(tensors, layer)
            routing = []
            for name in ("ffn_gate_inp", "ffn_latent_down"):
                tensor = tensors[f"blk.{layer}.{name}.weight"]
                data = tensor.data
                if tensor.tensor_type == GGMLQuantizationType.BF16:
                    data = data.view(bfloat16)
                elif tensor.tensor_type != GGMLQuantizationType.F32:
                    raise ValueError(f"{tensor.name}: unexpected router weight")
                routing.append(data.reshape(-1, WIDTH).astype(np.float32).T)
            result = replay(HRXContext.get(), up, down, mamba, read_input(args.capture, layer),
                            weights, routing, previous, args.reference_bundle, trials=32)
            print(json.dumps({"layer": layer, **result}), flush=True)


if __name__ == "__main__":
    main()
