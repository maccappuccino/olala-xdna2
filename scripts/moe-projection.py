"""Measure six routed expert GEMVs using real Olala Q8_0 and Q6_K weights."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import statistics
import time

import numpy as np
from aie.utils.hostruntime.hrxruntime.context import HRXContext
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
from gguf import GGUFReader, dequantize
from iron.operators import ElementwiseMul, GEMV, ReLU
from ml_dtypes import bfloat16


def quantized_projection(weights, activation, bits):
    """Reference for grouped signed weights and one INT8 scale per activation."""
    group = 32
    blocks = weights.reshape(*weights.shape[:-1], -1, group)
    limit = (1 << (bits - 1)) - 1
    weight_scale = (np.max(np.abs(blocks), axis=-1) / limit).astype(np.float16)
    activation_scale = np.max(np.abs(activation), axis=-1) / 127
    weight_divisor = np.where(weight_scale == 0, 1, weight_scale).astype(np.float32)
    activation_divisor = np.where(activation_scale == 0, 1, activation_scale)
    q_weight = np.clip(np.rint(blocks / weight_divisor[..., None]), -limit, limit).astype(np.int32)
    q_activation = np.rint(activation / activation_divisor[:, None]).astype(np.int32)
    partial = np.einsum("erkg,ekg->erk", q_weight, q_activation.reshape(len(activation), -1, group))
    result = np.sum(partial.astype(np.float32) * weight_scale, axis=-1) * activation_scale[:, None]
    return result, blocks.size * bits // 8 + weight_scale.nbytes


def quantization_report(weights, seed, vectors=8):
    up, down = weights
    rng = np.random.default_rng(seed)
    errors = {bits: [] for bits in (8, 4)}
    sizes = {}
    for _ in range(vectors):
        x = rng.standard_normal((up.shape[0], up.shape[2]), dtype=np.float32)
        expected = (down @ np.maximum((up @ x[..., None])[..., 0], 0)[..., None] ** 2)[..., 0]
        for bits in errors:
            hidden, up_bytes = quantized_projection(up, x, bits)
            output, down_bytes = quantized_projection(down, np.maximum(hidden, 0) ** 2, bits)
            errors[bits].append(float(np.linalg.norm(output - expected) / np.linalg.norm(expected)))
            sizes[bits] = up_bytes + down_bytes
    return {f"int{bits}": {"median_relative_l2": statistics.median(values),
                          "max_relative_l2": max(values), "packed_weight_and_scale_bytes": sizes[bits]}
            for bits, values in errors.items()}


@contextmanager
def expert_chain(operators, weights, activation, *, split=False, fused_relu2=None):
    up, down = operators
    up_weights, down_weights = weights
    hidden_shape = up.C.host_shape
    elements = int(np.prod(hidden_shape))
    hidden = HRXTensor(hidden_shape, dtype=bfloat16)
    squared = HRXTensor(hidden_shape, dtype=bfloat16)
    output = HRXTensor(down.C.host_shape, dtype=down.C.host_dtype)
    context = HRXContext.get()
    if fused_relu2 is None:
        clipped = HRXTensor(hidden_shape, dtype=bfloat16)
        activation_steps = [(ReLU(size=elements), (hidden, clipped)),
                            (ElementwiseMul(size=elements), (clipped, clipped, squared))]
    else:
        activation_steps = [(None, (hidden, squared))]
    steps = [(up, (up_weights, activation, hidden)),
             *activation_steps, (down, (down_weights, squared, output))]
    with ExitStack() as stack:
        commands = []
        for op, tensors in steps:
            if op is None:
                image, instructions = fused_relu2(elements)
            else:
                artifacts = op.compile()
                if artifacts.full_elf or artifacts.insts is None:
                    raise RuntimeError("expected a static IRON instruction stream")
                image, instructions = artifacts.image, artifacts.insts
            executable = context.create_executable(
                Path(image).read_bytes(), Path(instructions).read_bytes(), "MLIR_AIE"
            )
            stack.callback(context.release_executable, executable)
            ordinal = context.lookup_export(executable, "MLIR_AIE")
            bindings = [(tensor.buffer_object(), 0, tensor.nbytes_alloc()) for tensor in tensors]
            commands.append((executable, ordinal, bindings))

        def record(start=0, stop=None):
            context.dispatch_chain(commands[start:stop])

        def collect():
            context.synchronize()
            return output.numpy().astype(np.float32)

        def run():
            record()
            return collect()

        yield (record, collect) if split else run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--chain", action="store_true")
    mode.add_argument("--quantization-only", action="store_true")
    args = parser.parse_args()
    reader = GGUFReader(args.model)
    prefixes = ("blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight")
    tensors = {tensor.name: tensor for tensor in reader.tensors if tensor.name in prefixes}
    # Fixed experts make this a test of a resident working set.
    experts = [0, 17, 61, 103, 179, 255]
    if args.quantization_only:
        weights = [dequantize(tensors[name].data[experts], tensors[name].tensor_type) for name in prefixes]
        print(json.dumps({"experts": experts, "activation_batches": 8,
                          "activation": "synthetic standard normal",
                          **quantization_report(weights, seed=42)}, indent=2))
        return
    weights = [
        np.ascontiguousarray(dequantize(tensors[name].data[experts], tensors[name].tensor_type),
                             dtype=bfloat16)
        for name in prefixes
    ]
    up, down = weights
    _, hidden, latent = up.shape
    if down.shape != (len(experts), latent, hidden):
        raise ValueError(f"incompatible routed expert shapes: {up.shape} and {down.shape}")

    operators = [GEMV(M=w.shape[1], K=w.shape[2], num_batches=len(experts)) for w in weights]
    for op in operators:
        op.compile()
    weights_npu = [HRXTensor(w) for w in weights]
    inputs_npu = [HRXTensor(op.B.host_shape, dtype=op.B.host_dtype) for op in operators]
    outputs_npu = [HRXTensor(op.C.host_shape, dtype=op.C.host_dtype) for op in operators]
    activation = np.random.default_rng(42).standard_normal((len(experts), latent)).astype(bfloat16)
    up_cpu, down_cpu = (w.astype(np.float32) for w in weights)

    def npu():
        inputs_npu[0].data[:] = activation
        operators[0](weights_npu[0], inputs_npu[0], outputs_npu[0])
        hidden_values = outputs_npu[0].numpy().astype(np.float32)
        inputs_npu[1].data[:] = np.maximum(hidden_values, 0) ** 2
        operators[1](weights_npu[1], inputs_npu[1], outputs_npu[1])
        return outputs_npu[1].numpy().astype(np.float32)

    def cpu():
        hidden_values = (up_cpu @ activation.astype(np.float32)[..., None])[..., 0].astype(bfloat16)
        activated = (np.maximum(hidden_values.astype(np.float32), 0) ** 2).astype(bfloat16)
        return (down_cpu @ activated.astype(np.float32)[..., None])[..., 0]

    expected = cpu()
    error = float(np.linalg.norm(npu() - expected) / np.linalg.norm(expected))
    timings = {}
    with ExitStack() as stack:
        runs = [("npu_with_host_relu", npu), ("numpy_f32", cpu)]
        if args.chain:
            input_tensor = HRXTensor(activation)
            chain = stack.enter_context(expert_chain(operators, weights_npu, input_tensor))
            chain_error = float(np.linalg.norm(chain() - expected) / np.linalg.norm(expected))
            timings["npu_chain_relative_l2"] = chain_error
            if not chain_error < 0.02:
                raise SystemExit("routed expert chain exceeded 2% relative L2")
            runs.append(("npu_chain", chain))
        for name, run in runs:
            samples = []
            for _ in range(25):
                start = time.perf_counter_ns()
                run()
                samples.append((time.perf_counter_ns() - start) / 1000)
            timings[f"{name}_median_us"] = statistics.median(samples)
    print(json.dumps({
        "experts": experts,
        "relative_l2": error,
        "resident_weight_bytes": sum(w.nbytes for w in weights),
        **timings,
    }, indent=2))
    if not error < 0.02:
        raise SystemExit("routed expert test exceeded 2% relative L2")


if __name__ == "__main__":
    main()
