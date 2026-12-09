"""Numerical oracle for a locally requantized Olala shared expert."""

import argparse
import json
from pathlib import Path

from gguf import GGMLQuantizationType, GGUFReader
from ml_dtypes import bfloat16
import numpy as np


WIDTH = 1536


def signed_quantize(values, axis):
    scale = np.max(np.abs(values), axis=axis, keepdims=True) / 127
    scale[scale == 0] = 1
    return np.rint(values / scale).clip(-127, 127).astype(np.int8), scale


def relative(candidate, reference):
    return float(np.linalg.norm(candidate - reference) / np.linalg.norm(reference))


def evaluate(capture, layer, tensors):
    with (capture / f"post_mixer_{layer:02d}.bin").open("rb") as stream:
        width, tokens, one, two = np.fromfile(stream, dtype="<i4", count=4)
        activation = np.fromfile(stream, dtype="<f4")
    if (width, one, two) != (WIDTH, 1, 1) or activation.size != WIDTH * tokens:
        raise ValueError(f"unexpected Olala shared expert capture at layer {layer}")
    activation = activation.reshape(tokens, WIDTH)

    def weight(direction):
        tensor = tensors[f"blk.{layer}.ffn_{direction}_shexp.weight"]
        if tensor.tensor_type != GGMLQuantizationType.BF16 or tuple(tensor.shape) != (WIDTH, WIDTH):
            raise ValueError(f"unexpected Olala weight {tensor.name}")
        return tensor.data.view(bfloat16).reshape(WIDTH, WIDTH).T.astype(np.float32)

    up, down = weight("up"), weight("down")
    fp32 = np.maximum(activation @ up, 0) ** 2 @ down
    q_a, sa = signed_quantize(activation, 1)
    q_up, su = signed_quantize(up, 0)
    # FP64 is exact for this integer contraction. ReLU² operates on the
    # positive accumulator, with the two factors applied outside it.
    h = np.maximum(q_a.astype(np.float64) @ q_up.astype(np.float64), 0) ** 2
    folded_down = su.reshape(WIDTH, 1) ** 2 * down
    up_only = (h @ folded_down) * sa**2
    variants = []
    for group in (WIDTH, 128):
        for maximum in (127, 255):
            y = np.zeros_like(up_only)
            saturation = 0
            for start in range(0, WIDTH, group):
                inner = slice(start, start + group)
                block = h[:, inner]
                h_scale = np.max(block, axis=1, keepdims=True) / maximum
                h_scale[h_scale == 0] = 1
                raw = np.rint(block / h_scale)
                saturation += int(np.count_nonzero((raw < 0) | (raw > maximum)))
                hidden = raw.clip(0, maximum)
                w, w_scale = signed_quantize(folded_down[inner], 0)
                # The 255-code case can use signed MMUL after centering
                # each q in [-128,127] and adding the offline weight sum.
                if maximum == 255:
                    codes = (hidden - 128).astype(np.int8).astype(np.float64)
                    accum = codes @ w.astype(np.float64) + 128 * w.sum(axis=0, dtype=np.int32)
                else:
                    accum = hidden.astype(np.int8).astype(np.float64) @ w.astype(np.float64)
                y += accum * (h_scale * w_scale)
            y *= sa**2
            variants.append({"k_group": group, "hidden_max_code": maximum, "saturated": saturation,
                             "relative_l2_fp32": relative(y, fp32),
                             "relative_l2_w8_up_only": relative(y, up_only)})
    weighted_h = h * su**2 * sa**2
    w, w_scale = signed_quantize(down, 0)
    adaptive = []
    for group in (WIDTH, 128):
        y = np.zeros_like(up_only)
        saturated = 0
        for start in range(0, WIDTH, group):
            inner = slice(start, start + group)
            block = weighted_h[:, inner]
            scale = np.max(block, axis=1, keepdims=True) / 127
            scale[scale == 0] = 1
            power = np.exp2(np.ceil(np.log2(scale)))
            raw = np.rint(block / power)
            saturated += int(np.count_nonzero((raw < 0) | (raw > 127)))
            codes = raw.clip(0, 127).astype(np.int8)
            y += (codes.astype(np.float64) @ w[inner].astype(np.float64)) * power
        adaptive.append({"k_group": group, "saturated": saturated, "relative_l2_fp32": relative(y * w_scale, fp32)})
    return {"layer": layer, "tokens": int(tokens), "relative_l2_w8_up_vs_fp32": relative(up_only, fp32),
            "folded_down_group_weights": variants, "original_down_channel_weights_power_of_two": adaptive}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    args = parser.parse_args()
    tensors = {tensor.name: tensor for tensor in GGUFReader(args.model).tensors}
    print(json.dumps([evaluate(args.capture, layer, tensors) for layer in (0, 17, 35)]))


if __name__ == "__main__":
    main()
