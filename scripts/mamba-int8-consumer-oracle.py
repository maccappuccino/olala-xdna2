"""Numerical comparison of fixed-width Wi output at the real Olala consumers."""

import argparse
import json
from pathlib import Path
from runpy import run_path

from gguf import GGMLQuantizationType, GGUFReader
from ml_dtypes import bfloat16
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--olala-weights", type=Path, required=True)
    parser.add_argument("--olala-capture", type=Path, required=True)
    args = parser.parse_args()
    scripts = Path(__file__).parent
    load = run_path(str(scripts / "mamba-int8-projection.py"))["load_olala_operands"]
    a, b, sa, sb, _ = load(args, 512, 1536, 7680, 8)
    # FP64 represents every term and the full signed INT8 dot exactly.
    acc = a.astype(np.float64) @ b.astype(np.float64)
    reader = GGUFReader(args.model)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    epsilon = next(field.contents() for key, field in reader.fields.items()
                   if key.endswith("attention.layer_norm_rms_epsilon"))

    def tensor(name, shape):
        source = tensors[f"blk.0.{name}"]
        dtype = bfloat16 if source.tensor_type == GGMLQuantizationType.BF16 else np.float32
        if source.tensor_type not in (GGMLQuantizationType.BF16, GGMLQuantizationType.F32):
            raise ValueError(f"{name}: expected BF16 or F32")
        return source.data.view(dtype).reshape(shape).astype(np.float32)

    learned = {part: (tensor(f"ssm_{part}_norm.weight", (128,)), tensor(f"ssm_{part}_bias", (48, 4, 128)))
               for part in ("b", "c")}
    mimo_x = tensor("ssm_mimo_x", (48, 4, 64))
    mimo_z = tensor("ssm_mimo_z", (48, 4, 64))
    dt_bias = tensor("ssm_dt_bias", (48,))
    activation = np.fromfile(args.olala_capture, dtype="<f4", offset=16).reshape(512, 1536)
    original = np.concatenate(tuple(activation @ tensor(name, (n, 1536)).T for name, n in (
        ("ssm_in.weight", 6288), ("ssm_in_dyn.weight", 1056))), axis=1)

    def round_bf16(sums):
        return ((sums.astype(np.float32) * sb) * sa[:, None]).astype(bfloat16).astype(np.float32)

    def evaluate(x):
        static = x[:, :6288].reshape(512, 48, 131)
        z = static[:, :, None, :64] * mimo_z[None]
        z /= 1 + np.exp(-z)
        v = static[:, :, None, 64:128] * mimo_x[None]
        dt = np.logaddexp(0., static[:, :, 128] + dt_bias)
        alpha = np.exp(-np.maximum(np.logaddexp(0., static[:, :, 129]), 1e-4) * dt)
        trap = 1. / (1. + np.exp(-static[:, :, 130]))
        for key, value in (("SiLU_MIMO_Z", z), ("MIMO_V", v), ("alpha", alpha), ("trap", trap)):
            yield key, value
        for part, offset in (("b", 6288), ("c", 6800)):
            raw = x[:, offset:offset + 512].reshape(512, 4, 128)
            norm, bias = learned[part]
            normalized = raw * norm / np.sqrt(np.mean(raw**2, axis=-1, keepdims=True) + epsilon)
            yield f"{part.upper()}_RMS", normalized
            yield f"{part.upper()}_RMS_bias", normalized[:, None, :, :] + bias[None, :, :, :]

    def relative(candidate, reference):
        return {key: 100. * float(np.linalg.norm(current - expected) / np.linalg.norm(expected))
                for (key, current), (_, expected) in zip(evaluate(candidate), evaluate(reference), strict=True)}

    base = round_bf16(acc)
    # Match the experimental mixer policy for these 80 output coordinates.
    protected = np.r_[131 * np.arange(48) + 128, 7312:7344]
    corrected = base.copy()
    corrected[:, protected] = original[:, protected]

    rows = []
    for bits, shift in ((16, 8), (8, 13), (8, 14), (8, 15)):
        codes = np.rint(acc / (1 << shift))
        low, high = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        clipped = np.count_nonzero(((codes < low) | (codes > high))[:, :7344])
        reconstructed = round_bf16(codes.clip(low, high) * (1 << shift))
        reconstructed[:, protected] = original[:, protected]
        rows.append({"output_bits": bits, "shift": shift, "saturated_useful": int(clipped),
                     "l2_percent_vs_same_w8_bf16": relative(reconstructed, corrected)})
    print(json.dumps({"epsilon": float(epsilon), "protected_channels": len(protected),
                      "w8_bf16_l2_percent_vs_fp32_at_consumers": relative(corrected, original),
                      "output_quantization": rows}))


if __name__ == "__main__":
    main()
