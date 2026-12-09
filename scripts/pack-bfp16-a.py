"""Pack activation panels in AIE2P EBS8 order with the core's RNE carry."""

import numpy as np


def pack_ebs8(ordered):
    """Encode consecutive K8 values from an already ordered activation tensor."""
    values = np.ascontiguousarray(ordered, dtype=np.float32)
    if not values.ndim or values.shape[-1] % 8:
        raise ValueError("the last activation axis must contain whole K8 blocks")
    if not np.isfinite(values).all():
        raise ValueError("EBS8 activation panels must be finite")

    # Vectorized form of FastFlowLM's bfp16_block8 in Gemma3/dequant_mm_bfp16_glu,
    # host/host.cpp at f2122e352775a3f995d644dcac3e6fc028586bcf.
    # Unlike the SDK's weight encoder, the core raises the shared exponent
    # when a positive mantissa rounds to 128, then rounds the whole block again.
    blocks = values.reshape(*values.shape[:-1], values.shape[-1] // 8, 8)
    exponents = ((blocks.view(np.uint32) >> 23) & 255).max(axis=-1).astype(np.int32)
    steps = np.ldexp(1.0, exponents - 133)
    mantissas = np.rint(blocks.astype(np.float64) / steps[..., None])
    carry = np.any(mantissas > 127, axis=-1)
    if np.any(carry):
        exponents[carry] += 1
        steps[carry] *= 2
        mantissas[carry] = np.rint(blocks[carry].astype(np.float64) / steps[carry, None])
    if np.any(exponents > 254):
        raise ValueError("the EBS8 carry exceeds the finite activation exponent range")

    packed = np.empty((*blocks.shape[:-1], 9), dtype=np.uint8)
    packed[..., 0] = exponents
    packed[..., 1:] = mantissas.astype(np.int8).view(np.uint8)
    return packed.reshape(*values.shape[:-1], values.shape[-1] * 9 // 8)


def interleave_tile_pairs(blocks):
    """Turn (..., tile, K8, lane, byte) into (..., pair, K8, side, lane, byte)."""
    tiles, k_blocks, lanes, width = blocks.shape[-4:]
    if tiles % 2 or (lanes, width) != (8, 9):
        raise ValueError("expected pairs of 8x8 EBS8 tiles")
    paired = blocks.reshape(*blocks.shape[:-4], tiles // 2, 2, k_blocks, lanes, width)
    return np.ascontiguousarray(paired.swapaxes(-4, -3)).reshape(blocks.shape)
