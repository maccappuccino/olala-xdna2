"""FP32 CPU oracle for one Olala Mamba layer and consecutive projection fragments.

This replays the equations of the fused Olala CPU recurrence using NumPy. Its
timings describe the replay only. The GGML kernel has different arithmetic and
parallelism, and the oracle excludes the output projection, residual and MoE.
"""

import ctypes
import os
from typing import NamedTuple

import numpy as np


HEADS, RANK, KEYS, VALUES = 48, 4, 128, 64
ANGLES = KEYS // 4
STATIC_WIDTH = HEADS * (2 * VALUES + 3)
USEFUL_WIDTH = STATIC_WIDTH + 2 * RANK * KEYS + ANGLES


class Carried(NamedTuple):
    state: np.ndarray
    key: np.ndarray
    value: np.ndarray
    phase: np.ndarray


def _initial():
    return Carried(
        np.zeros((HEADS, VALUES, KEYS), dtype=np.float32),
        np.zeros((HEADS, RANK, KEYS), dtype=np.float32),
        np.zeros((HEADS, RANK, VALUES), dtype=np.float32),
        np.zeros((HEADS, ANGLES), dtype=np.float32),
    )


def _rotate(panel, cosine, sine):
    low = panel[..., :ANGLES].copy()
    high = panel[..., 2 * ANGLES:3 * ANGLES].copy()
    panel[..., :ANGLES] = low * cosine - high * sine
    panel[..., 2 * ANGLES:3 * ANGLES] = low * sine + high * cosine


def load_coefficients(model, layer=0):
    from gguf import GGMLQuantizationType, GGUFReader
    from ml_dtypes import bfloat16

    reader = GGUFReader(model)
    tensors = {tensor.name: tensor for tensor in reader.tensors}

    def coefficient(name, shape):
        tensor = tensors[f"blk.{layer}.{name}"]
        data = tensor.data
        if tensor.tensor_type == GGMLQuantizationType.BF16:
            data = data.view(bfloat16)
        elif tensor.tensor_type not in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
            raise ValueError(f"{tensor.name}: unsupported oracle dtype {tensor.tensor_type}")
        return data.reshape(shape).astype(np.float32)

    field = reader.fields["olala.attention.layer_norm_rms_epsilon"]
    rms_epsilon = np.float32(field.parts[field.data[0]][0])
    bc_norm = np.stack([coefficient(f"ssm_{name}_norm.weight", (KEYS,)) for name in ("b", "c")])
    bc_bias = np.stack([coefficient(f"ssm_{name}_bias", (HEADS, RANK, KEYS)) for name in ("b", "c")])
    mimo_x, mimo_z, mimo_o = [coefficient(f"ssm_mimo_{name}", (HEADS, RANK, VALUES))
                              for name in ("x", "z", "o")]
    dt_bias = coefficient("ssm_dt_bias", (HEADS,))
    skip = coefficient("ssm_d", (HEADS,))[:, None, None]
    return rms_epsilon, bc_norm, bc_bias, mimo_x, mimo_z, mimo_o, dt_bias, skip


def load_recurrence(model, layer=0):
    """Load real model coefficients and return consume(projection, previous=None)."""
    from ml_dtypes import bfloat16

    rms_epsilon, bc_norm, bc_bias, mimo_x, mimo_z, mimo_o, dt_bias, skip = load_coefficients(model, layer)

    def consume(projection, previous=None):
        data = np.asarray(projection)
        if data.ndim != 2 or not len(data) or data.shape[1] not in (USEFUL_WIDTH, 7680):
            raise ValueError("expected nonempty projection fragments of width 7344 or 7680")
        if data.dtype == np.uint16:
            data = data.view(bfloat16)
        if data.dtype not in (np.dtype(bfloat16), np.dtype(np.float32)):
            raise ValueError("expected BF16 or FP32 projection data")
        data = data[:, :USEFUL_WIDTH].astype(np.float32, copy=False)
        private = data[:, :STATIC_WIDTH].reshape(len(data), HEADS, 2 * VALUES + 3)
        dynamic = data[:, STATIC_WIDTH:-ANGLES].reshape(len(data), 2, RANK, KEYS)
        norms = np.sqrt(np.mean(dynamic * dynamic, axis=-1, keepdims=True) + rms_epsilon)
        normalized = dynamic / norms * bc_norm[None, :, None, :]
        dt = np.logaddexp(np.float32(0), private[..., -3] + dt_bias)
        decay = -np.logaddexp(np.float32(0), private[..., -2])
        alpha = np.exp(np.minimum(decay, np.float32(-1e-4)) * dt)
        trap = np.exp(-np.logaddexp(np.float32(0), -private[..., -1]))
        beta, gamma = (1 - trap) * dt * alpha, trap * dt
        phase_delta = np.tanh(data[:, -ANGLES:]) * np.float32(np.pi)

        state, old_k, old_v, phase = _initial() if previous is None else previous
        readout = np.empty((len(data), HEADS, VALUES), dtype=np.float32)
        for t in range(len(data)):
            key, query = normalized[t, :, None, :, :] + bc_bias
            value = private[t, :, None, VALUES:2 * VALUES] * mimo_x
            gate = private[t, :, None, :VALUES] * mimo_z
            output_coeff = gate * np.exp(-np.logaddexp(np.float32(0), -gate)) * mimo_o

            phase = phase + phase_delta[t] * dt[t, :, None]
            phase = phase - np.float32(2 * np.pi) * np.rint(phase * np.float32(0.5 / np.pi))
            cosine, sine = np.cos(phase)[:, None], np.sin(phase)[:, None]
            _rotate(key, cosine, sine)
            _rotate(query, cosine, sine)

            prev_term = old_v.swapaxes(-1, -2) @ old_k
            next_term = value.swapaxes(-1, -2) @ key
            state = (alpha[t, :, None, None] * state
                     + beta[t, :, None, None] * prev_term
                     + gamma[t, :, None, None] * next_term)
            projected = query @ state.swapaxes(-1, -2)
            readout[t] = np.sum((projected + skip * value) * output_coeff, axis=1)
            old_k, old_v = key, value

        return readout, Carried(state, old_k, old_v, phase)

    return consume


class NativeRecurrence:
    """Use one GGML pool and reuse output, carry and projection staging buffers."""

    def __init__(self, library, model, layer, cpus):
        if len(set(cpus)) != len(cpus) or not set(cpus) <= os.sched_getaffinity(0):
            raise ValueError("the CPU list must contain distinct CPUs allowed by the process affinity")
        self.library = ctypes.CDLL(str(library.resolve()))
        pointer = ctypes.c_void_p
        self.library.causal_mamba_create.argtypes = [pointer] * 5 + [
            ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ]
        self.library.causal_mamba_create.restype = pointer
        self.library.causal_mamba_run.argtypes = [pointer] * 5
        self.library.causal_mamba_run.restype = ctypes.c_int
        self.library.causal_mamba_prepare.argtypes = [pointer, pointer, ctypes.c_int]
        self.library.causal_mamba_prepare.restype = None
        self.library.causal_mamba_destroy.argtypes = [pointer]
        self.library.causal_mamba_destroy.restype = None
        epsilon, norms, bias, mx, mz, mo, dt, skip = load_coefficients(model, layer)
        self.coefficients = (
            np.ascontiguousarray(bias.transpose(1, 0, 2, 3)),
            np.concatenate((mx, mz), axis=1), mo, norms, np.concatenate((dt, skip.ravel())),
        )
        self.cpus = cpus
        state_width = HEADS * (KEYS * VALUES + RANK * (KEYS + VALUES) + ANGLES)
        self.initial_state = np.zeros(state_width, dtype=np.float32)
        self.states = [np.empty_like(self.initial_state) for _ in range(2)]
        self.readouts = [np.empty((128, HEADS, VALUES), dtype=np.float32) for _ in range(2)]
        self.handle = self.library.causal_mamba_create(
            *(x.ctypes.data for x in self.coefficients), epsilon, len(cpus),
            (ctypes.c_int * len(cpus))(*cpus),
        )
        if not self.handle:
            raise RuntimeError("could not initialize the native GGML recurrence")

    def prepare(self, source, destination):
        self.library.causal_mamba_prepare(source.ctypes.data, destination.ctypes.data, source.size)

    def __call__(self, projection, previous=None):
        return self.run(self.library.causal_mamba_run, projection, previous)

    def direct(self, projection, previous=None):
        return self.run(self.library.causal_mamba_run_view, projection, previous)

    def run(self, kernel, projection, previous):
        fragment = int(previous is not None)
        incoming = self.initial_state if previous is None else previous[0]
        outgoing = self.states[fragment]
        readout = self.readouts[fragment]
        status = kernel(
            self.handle, projection.ctypes.data, incoming.ctypes.data, outgoing.ctypes.data, readout.ctypes.data,
        )
        if status:
            raise RuntimeError(f"GGML graph computation failed: {status}")
        return readout, (outgoing,)

    def enable_direct(self):
        self.library.causal_mamba_run_view.argtypes = [ctypes.c_void_p] * 5
        self.library.causal_mamba_run_view.restype = ctypes.c_int

    def close(self):
        self.library.causal_mamba_destroy(self.handle)
