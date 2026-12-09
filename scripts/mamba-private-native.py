"""Call the native M128 producer with preallocated, consumer-ordered buffers."""

import ctypes
from time import perf_counter_ns

import numpy as np


GROUP_PROFILE_COLUMNS = ("traps", "phase", "coeff_pack", "value_pack", "gate_pack")


class PrivateProducer:
    def __init__(self, library, tensor_f32, epsilon, heads, lanes, threads):
        if not 0 < lanes <= heads <= 48 or heads % lanes or threads < 1:
            raise ValueError("the head count must be divisible by the number of lanes and threads must be positive")
        self.library = ctypes.CDLL(str(library.resolve()))
        self.prepare = self.library.mamba_private_m128
        pointer = ctypes.c_void_p
        self.prepare.argtypes = [pointer] * 6 + [ctypes.c_float] + [ctypes.c_int] * 3 + [pointer] * 2
        self.prepare.restype = None
        self.weights = [
            np.ascontiguousarray(tensor_f32(f"blk.0.ssm_mimo_{name}", (48, 4, 64)))
            for name in ("x", "z", "o")
        ] + [
            np.ascontiguousarray(tensor_f32(name, (48,)))
            for name in ("blk.0.ssm_dt_bias", "blk.0.ssm_d")
        ]
        self.constants = [weight.ctypes.data for weight in self.weights]
        self.options = (float(epsilon), heads, lanes, threads)
        self.heads, self.lanes = heads, lanes

    def bind(self, source, sidecars, parameters):
        shapes = ((128, 7680), (self.heads // self.lanes, 16, self.lanes, 2, 3488),
                  (self.heads, 11520))
        for array, shape, dtype in zip((source, sidecars, parameters), shapes,
                                       (np.uint16, np.uint16, np.float32), strict=True):
            if array.shape != shape or array.dtype != dtype or not array.flags.c_contiguous:
                raise ValueError(f"expected a contiguous {dtype} M128 buffer with shape {shape}")
        if not (sidecars.flags.writeable and parameters.flags.writeable):
            raise ValueError("the private and parameter buffers must be writable")
        # The producer leaves ABI padding untouched on consecutive dispatches.
        sidecars[..., 1156:1184] = 0
        parameters[:, 1280:].reshape(self.heads, 16, 640)[..., 514:] = 0
        arguments = (source.ctypes.data, *self.constants, *self.options, sidecars.ctypes.data,
                     parameters.ctypes.data)

        def produce():
            self.prepare(*arguments)
            return source, sidecars, parameters

        return produce

    def bind_grouped(self, source, sidecars, parameters, previous_projection=None, profile=False, group_size=1,
                     simd_gates=False, simd_values=False, selective_projection=None, previous_value=None):
        """Bind disjoint BOs, each carrying one or more complete waves."""
        return GroupedProducer(self, source, sidecars, parameters, previous_projection, profile, group_size,
                               simd_gates, simd_values, selective_projection, previous_value)


class GroupedProducer:
    def __init__(self, owner, source, sidecars, parameters, previous_projection, profile, group_size, simd_gates,
                 simd_values, selective_projection, previous_value):
        waves = owner.heads // owner.lanes
        if not 1 <= group_size <= waves:
            raise ValueError("the group size must be a positive number of waves")
        groups = (waves + group_size - 1) // group_size
        if len(sidecars) != groups or len(parameters) != groups:
            raise ValueError(f"expected {groups} disjoint sidecar and parameter BOs")
        self._check_buffer(source, (128, 7680), np.uint16)
        if previous_projection is not None:
            self._check_buffer(previous_projection, (7680,), np.uint16)
        self._source, self._previous_projection = source, previous_projection
        self._angles = np.empty((128, 32), dtype=np.float32)
        self._owner = owner
        self._buffers = (tuple(sidecars), tuple(parameters))
        self._profile = profile
        self._selective = selective_projection
        self._previous_value = previous_value
        if previous_value is not None:
            self._check_buffer(previous_value, (48, 4, 64), np.uint16)
            if previous_projection is not None or not simd_values:
                raise ValueError("the incoming V cache is exclusive to the SIMD value path without a preceding projection")
        if selective_projection is not None:
            if selective_projection.ndim != 2 or selective_projection.shape[1] not in (32, 48, 80):
                raise ValueError("the selective projection contains 32 angles, 48 dt values, or both")
            self._check_buffer(selective_projection, (128, selective_projection.shape[1]), np.float32)
            if not simd_values:
                raise ValueError("the selective projection path uses the SIMD value and gate producer")
        self.profile_ns = np.zeros((groups, len(GROUP_PROFILE_COLUMNS)), dtype=np.uint64)
        self.shared_ns = 0
        pointer = ctypes.c_void_p
        self._shared = owner.library.mamba_private_shared_angles
        self._shared.argtypes = [pointer, pointer]
        self._shared.restype = None
        if simd_values and not simd_gates:
            raise ValueError("the SIMD value producer requires SIMD gates")
        if simd_gates:
            supported = getattr(owner.library, "mamba_private_avx512_supported", None)
            if supported is None or not supported():
                raise ValueError("the private producer needs an AVX-512 build and an AVX-512 host")
            symbol = "mamba_private_m128_group_avx512_values" if simd_values else "mamba_private_m128_group_avx512"
            if self._selective is not None:
                symbol = "mamba_private_m128_group_avx512_selective"
            if self._previous_value is not None:
                symbol = "mamba_private_m128_group_avx512_resume"
            self._group = getattr(owner.library, symbol, None)
            if self._group is None:
                raise ValueError(f"the private producer was built without {symbol}")
        else:
            self._group = owner.library.mamba_private_m128_group
        self._group.argtypes = [pointer] * 7 + [ctypes.c_int] * 4 + [pointer] * 3
        self._selective_arguments = ()
        if self._selective is not None:
            stride = self._selective.shape[1]
            self._selective_arguments = (self._selective.ctypes.data, stride)
            self._group.argtypes += [pointer, ctypes.c_int]
            if stride != 48:
                self._shared = owner.library.mamba_private_shared_angles_f32
                self._shared.argtypes = [pointer, ctypes.c_int, pointer]
                self._shared.restype = None
        resume_arguments = self._selective_arguments
        if self._previous_value is not None:
            if not resume_arguments:
                self._group.argtypes += [pointer, ctypes.c_int]
                resume_arguments = (None, 0)
            self._group.argtypes += [pointer]
            resume_arguments += (self._previous_value.ctypes.data,)
        self._group.restype = None
        self._group_args = []
        epsilon, _, lanes, threads = owner.options
        previous = None if previous_projection is None else previous_projection.ctypes.data
        for group, (packets, resident) in enumerate(zip(sidecars, parameters, strict=True)):
            first = group * group_size * lanes
            width = min(group_size, waves - group * group_size)
            count = width * lanes
            packet_shape = (16, lanes, 2, 3488)
            if group_size > 1:
                packet_shape = (width, *packet_shape)
            self._check_buffer(packets, packet_shape, np.uint16, writable=True)
            self._check_buffer(resident, (count, 11520), np.float32, writable=True)

            # Reuse the block metadata and skip weight already laid out in each
            # BO when publishing dynamic packets for later M128 windows.
            records = packets.reshape(width, 16, lanes, 2, 3488)
            metadata = records[..., 1152:1184].view(np.float32)
            metadata[..., 0] = np.arange(16, dtype=np.float32)[None, :, None, None]
            metadata[..., 1] = owner.weights[4][first:first + count].reshape(width, 1, lanes, 1)
            metadata[..., 2:] = 0
            coefficients = records[..., :640].view(np.float32).reshape(width, 16, lanes, 2, 8, 40)
            coefficients[..., 36:] = 0
            values = records[..., 1184:2464].reshape(width, 16, lanes, 2, 4, 5, 8, 8)
            values[..., 4, :, 4:] = 0
            phase = resident[:, 1280:].reshape(count, 16, 640)
            phase[..., 512] = epsilon
            phase[..., 513] = np.arange(16, dtype=np.float32)
            phase[..., 514:] = 0

            self._group_args.append((
                source.ctypes.data, previous, self._angles.ctypes.data, *owner.constants[:4],
                first, count, lanes, threads, packets.ctypes.data, resident.ctypes.data,
                self.profile_ns[group].ctypes.data if profile else None,
            ) + resume_arguments)

    @staticmethod
    def _check_buffer(array, shape, dtype, writable=False):
        if array.shape != shape or array.dtype != dtype or not array.flags.c_contiguous:
            raise ValueError(f"expected a contiguous {dtype} M128 buffer with shape {shape}")
        if writable and not array.flags.writeable:
            raise ValueError("the private and parameter buffers must be writable")

    def prepare_shared(self, source=None):
        start = perf_counter_ns() if self._profile else 0
        if self._selective is not None and self._selective.shape[1] != 48:
            self._shared(*self._selective_arguments, self._angles.ctypes.data)
        else:
            self._shared(self._source.ctypes.data if source is None else source, self._angles.ctypes.data)
        self.shared_ns = perf_counter_ns() - start if self._profile else 0

    def produce(self, group, source=None):
        args = self._group_args[group]
        self._group(*args if source is None else (source, *args[1:]))
