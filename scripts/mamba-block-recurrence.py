"""Validate the matrix formulation of Olala's rank-four recurrent update on CPU."""

import argparse
import json

import numpy as np


def sequential(state, key, value, query, alpha, beta, gamma):
    readout = []
    for t, q in enumerate(query):
        state = (alpha[t] * state
                 + beta[t] * (value[t].T @ key[t])
                 + gamma[t] * (value[t + 1].T @ key[t + 1]))
        readout.append(q @ state.T)
    return state, np.stack(readout)


def causal_weights(alpha, beta, gamma):
    """Merge each token's current and next-step contributions without division."""
    steps = len(alpha)
    initial = np.cumprod(alpha)
    weights = np.zeros((steps, steps + 1), dtype=alpha.dtype)
    for t in range(steps):
        tail = alpha.dtype.type(1)
        for j in range(t, -1, -1):
            weights[t, j + 1] += gamma[j] * tail
            weights[t, j] += beta[j] * tail
            tail *= alpha[j]
    return initial, weights


def block(state, key, value, query, alpha, beta, gamma, mmul=np.matmul):
    steps, rank, width = query.shape
    initial, weights = causal_weights(alpha, beta, gamma)
    flat_key = key.reshape(-1, width)
    flat_value = value.reshape(-1, value.shape[-1])
    flat_query = query.reshape(-1, width)
    correlations = mmul(flat_query, flat_key.T)
    correlations = correlations.reshape(steps, rank, steps + 1, rank)
    correlations *= weights[:, None, :, None]
    readout = mmul(correlations.reshape(steps * rank, -1), flat_value)
    readout += mmul(flat_query, state.T) * initial.repeat(rank)[:, None]
    final_state = (initial[-1] * state
                   + mmul((flat_value * weights[-1].repeat(rank)[:, None]).T, flat_key))
    return final_state, readout.reshape(steps, rank, -1)


def bf16_mmul(left, right):
    from ml_dtypes import bfloat16

    return left.astype(bfloat16).astype(np.float32) @ right.astype(bfloat16).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16-proxy", action="store_true", help="round matmul operands, retain FP32 state")
    args = parser.parse_args()
    mmul = bf16_mmul if args.bf16_proxy else np.matmul
    heads, keys, values, rank, tokens = 48, 128, 64, 4, 512
    for block_size in ((8, 16) if args.bf16_proxy else (8, 16, 32, 64)):
        rng = np.random.default_rng(42)
        readout_error = 0.0
        state_error = 0.0
        readout_square_error = 0.0
        readout_square_total = 0.0
        for head in range(heads):
            state = rng.standard_normal((values, keys), dtype=np.float32) * 0.1
            key = rng.standard_normal((tokens + 1, rank, keys), dtype=np.float32) * 0.1
            value = rng.standard_normal((tokens + 1, rank, values), dtype=np.float32) * 0.1
            query = rng.standard_normal((tokens, rank, keys), dtype=np.float32) * 0.1
            alpha = rng.uniform(.7, 1, tokens).astype(np.float32)
            alpha[head::97] = 0
            alpha[1::61] = 1
            beta, gamma = rng.uniform(0, .5, (2, tokens)).astype(np.float32)
            expected_state, expected_readout = sequential(state, key, value, query, alpha, beta, gamma)
            output = []
            for start in range(0, tokens, block_size):
                end = start + block_size
                state, readout = block(state, key[start:end + 1], value[start:end + 1],
                                       query[start:end], alpha[start:end], beta[start:end], gamma[start:end], mmul)
                output.append(readout)
            actual_readout = np.concatenate(output)
            if not args.bf16_proxy:
                np.testing.assert_allclose(state, expected_state, rtol=2e-5, atol=2e-6)
                np.testing.assert_allclose(actual_readout, expected_readout, rtol=2e-5, atol=2e-6)
            readout_square_error += float(np.sum(np.square(actual_readout - expected_readout), dtype=np.float64))
            readout_square_total += float(np.sum(np.square(expected_readout), dtype=np.float64))
            state_error = max(state_error, float(np.max(np.abs(state - expected_state))))
            readout_error = max(readout_error, float(np.max(np.abs(actual_readout - expected_readout))))
        print(json.dumps({"block": block_size, "heads": heads, "tokens": tokens,
                          "bf16_operand_proxy": args.bf16_proxy, "state_max_abs_error": state_error,
                          "readout_max_abs_error": readout_error,
                          "readout_relative_l2": (readout_square_error / readout_square_total) ** 0.5}))


if __name__ == "__main__":
    main()
