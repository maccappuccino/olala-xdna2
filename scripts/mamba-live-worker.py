"""Serve the experimental Olala mixer through a local GGML state mailbox."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes
import faulthandler
from functools import lru_cache
import json
import mmap
import os
from pathlib import Path
from runpy import run_path
import signal
import socket
import struct
from time import perf_counter_ns
from types import SimpleNamespace
import zlib

import aie.iron as iron
from aie.iron.device import NPU2
from aie.utils.hostruntime.hrxruntime.context import HRXContext
from aie.utils.hostruntime.hrxruntime import _bindings as hrx_bindings
from aie.utils.npukernel import NPUKernel
from gguf import GGMLQuantizationType, GGUFReader
from ml_dtypes import bfloat16
import numpy as np

from mamba_wo_context import ContextObserver
from mamba_wo_pdi import SharedContext
from mamba_resident_dispatch import ResidentContext


SCRIPTS = Path(__file__).resolve().parent
HEADS, RANK, WIDTH, VALUE = 48, 4, 128, 64
TOKENS, EMBEDDING, PROJECTION = 128, 1536, 7680
RECORDS, PACKET = 32, 256
ROW_ELEMENTS = TOKENS * EMBEDDING
STATE_ELEMENTS = HEADS * (VALUE * WIDTH + RANK * (WIDTH + VALUE) + WIDTH // 4)
MAGIC, UNKNOWN_POSITION = 0x4F4C4D33, 0xFFFFFFFF
BATCH_MAGIC, BATCH_TOKENS = 0x4F420000, 512
REQUEST, RESPONSE = struct.Struct("<IIII"), struct.Struct("<i")
POINTER = ctypes.c_void_p


def bind_symbol(library, name, arguments, result=None):
    function = getattr(library, name)
    function.argtypes = arguments
    function.restype = result
    return function


def tensor_pointer(tensor):
    return tensor.data.ctypes.data


def memory_binding(tensor):
    return tensor.buffer_object(), 0, tensor.nbytes_alloc()


class Native:
    def __init__(self, layer_library, state_library):
        layer = ctypes.CDLL(str(layer_library.resolve()))
        state = ctypes.CDLL(str(state_library.resolve()))
        self.bf16 = bind_symbol(layer, "olala_mamba_layer_bf16", [POINTER, POINTER, ctypes.c_int])
        self.f32 = bind_symbol(layer, "olala_mamba_layer_f32", [POINTER, POINTER, ctypes.c_int])
        self.pack = bind_symbol(layer, "olala_mamba_layer_pack_readout",
                                [POINTER, POINTER, ctypes.c_int, ctypes.c_int], ctypes.c_int)
        self.import_state = bind_symbol(state, "olala_mamba_live_import",
                                        [POINTER, ctypes.c_int, ctypes.c_int, POINTER, POINTER, POINTER])
        self.export_state = bind_symbol(state, "olala_mamba_live_export",
                                        [POINTER, POINTER, POINTER, ctypes.c_int, ctypes.c_int, POINTER])
        self.state_library = state
        self.tail = bind_symbol(state, "olala_mamba_live_tail", [POINTER, POINTER, POINTER])


class OutputProjection:
    """One Wo executable shared by all Mamba layers, with layer-specific resident B."""

    def __init__(self, bundle, shared=None):
        self.context = HRXContext.get()
        self.shared = shared
        if shared is not None:
            return
        self.image = (bundle / "mamba-flm-out-128.xclbin").read_bytes()
        self.transaction = (bundle / "mamba-flm-out-128.txn").read_bytes()
        self.executable = self.context.create_executable(self.image, self.transaction, "MLIR_AIE")
        try:
            self.ordinal = self.context.lookup_export(self.executable, "MLIR_AIE")
        except Exception:
            self.close()
            raise

    def close(self):
        if self.shared is None:
            self.context.release_executable(self.executable)

    def run(self, source, weights, output, budget=None, prefix="wo", context_timing=None,
            probe_reissue=False, tokens=TOKENS):
        start = perf_counter_ns() if budget is not None else 0
        self.context.flush_range(*source)
        published = perf_counter_ns() if budget is not None else 0
        proof = (self.shared is not None and self.shared.load_proof and context_timing is not None
                 and not probe_reissue)
        if proof:
            _, pdi = self.shared.run("load-only")
            context_timing["load_only_ns"] = pdi.npu_time
        if self.shared is None:
            self.context.dispatch(self.executable, self.ordinal, (source, weights, output))
        else:
            plain = prefix == "prime" or (proof and not self.shared.load_proof_explicit)
            entry = f"wo{tokens}" if tokens != TOKENS else "prime" if plain else "wo-load"
            self.shared.dispatch(entry, (source, weights, output))
        recorded = perf_counter_ns() if budget is not None else 0
        if context_timing is None:
            self.context.synchronize()
        else:
            library = hrx_bindings.lib._cdll
            submit = library.hrx_stream_flush
            wait = library.hrx_stream_wait
            for fn in (submit, wait):
                fn.argtypes = [ctypes.c_void_p]
                fn.restype = ctypes.c_void_p
            before_submit = perf_counter_ns()
            hrx_bindings._check(submit(self.context.stream), "submit diagnostic Wo")
            after_submit = perf_counter_ns()
            hrx_bindings._check(wait(self.context.stream), "wait for diagnostic Wo")
            context_timing["submit_ns"] = after_submit - before_submit
            context_timing["wait_ns"] = perf_counter_ns() - after_submit
        waited = perf_counter_ns() if budget is not None else 0
        if self.shared is not None:
            self.shared.complete(entry)
        self.context.invalidate_range(*output)
        if budget is not None:
            drained = perf_counter_ns()
            for name, duration in (("publish", published - start), ("record", recorded - published),
                                   ("wait", waited - recorded), ("invalidate", drained - waited)):
                budget[f"{prefix}_{name}_ns"] = duration


class Layer:
    def __init__(self, owner, layer, budget=None):
        args = owner.args
        self.owner = owner
        self.layer = layer
        self.group_heads = owner.lanes * owner.waves
        self.carry_out_stride = getattr(owner.shared, "carry_out_stride", 640)
        if self.carry_out_stride != 640:
            self.export_strided = bind_symbol(owner.native.state_library, "olala_mamba_live_export_strided",
                                              [POINTER, POINTER, POINTER, ctypes.c_int, ctypes.c_int, POINTER,
                                               ctypes.c_int])
        self.input = np.empty((1, ROW_ELEMENTS), dtype=np.float32)
        self.values = np.empty((HEADS, RANK, VALUE), dtype=np.uint16)
        self.input_address = self.input.ctypes.data
        self.values_address = self.values.ctypes.data

        @lru_cache(maxsize=None)
        def tensor_f32(name, shape):
            model_name = f"blk.{layer}." + name.removeprefix("blk.0.")
            entry = owner.entries[model_name]
            dtype = bfloat16 if entry.tensor_type == GGMLQuantizationType.BF16 else np.float32
            return np.ascontiguousarray(entry.data.view(dtype).reshape(shape), dtype=np.float32)

        self.mx = tensor_f32("blk.0.ssm_mimo_x", (HEADS, RANK, VALUE))
        norms = np.concatenate([tensor_f32(f"blk.0.ssm_{part}_norm.weight", (WIDTH,)) for part in ("b", "c")])
        biases = np.stack([tensor_f32(f"blk.0.ssm_{part}_bias", (HEADS, RANK, WIDTH))
                            for part in ("b", "c")], axis=1).reshape(HEADS, -1)
        constants = np.concatenate((np.broadcast_to(norms, (HEADS, 256)), biases), axis=1)
        phase_weights = SimpleNamespace(weights=[
            owner.entries[f"blk.{layer}.{part}.weight"].data for part in ("ssm_in", "ssm_in_dyn")
        ])
        self.selective = owner.selective_type(args.selective_library, "both", phase_weights, self.input,
                                             args.phase_cpus)
        try:
            lhs = iron.zeros((ROW_ELEMENTS,), dtype=bfloat16, device="npu")
            self.wi_weights = self.load_weights(owner.projection_weights, 1536 * PROJECTION // 8 * 9)
            projected = iron.zeros((TOKENS * PROJECTION,), dtype=bfloat16, device="npu")
            self.projected = projected
            self.initial = [(iron.zeros((self.group_heads * 2 * RECORDS * PACKET,), dtype=np.float32, device="npu"),
                             iron.zeros((self.group_heads * 640,), dtype=np.float32, device="npu"))
                            for _ in range(HEADS // self.group_heads)]
            setup = (None, owner.producer, tensor_f32, constants, owner.wi, [lhs], self.wi_weights, [projected],
                     [projected.data.view(np.uint16).reshape(TOKENS, PROJECTION)])
            schedule_args = SimpleNamespace(artifacts=args.artifacts, private_library=args.private_library,
                                            windows=1, threads=len(args.cpus))
            _, _, _, self.run_batch, outputs = owner.build_schedule(
                schedule_args, setup, owner.waves, simd_gates=True, simd_values=True, selective=self.selective,
                initial_state=self.initial, previous_value=self.values,
                recurrence_dispatch=owner.shared.recurrence if owner.shared is not None else None,
                lanes=owner.lanes, carry_out_stride=self.carry_out_stride)
            self.recurrent = outputs[0]
            self.readout = iron.zeros((TOKENS * HEADS * VALUE,), dtype=bfloat16, device="npu")
            self.result = iron.zeros((ROW_ELEMENTS,), dtype=bfloat16, device="npu")
            self.wo_weights = self.load_weights(owner.output_weights, HEADS * VALUE * EMBEDDING // 8 * 9)
            self.lhs_address = tensor_pointer(lhs)
            self.tail_address = projected.data.view(np.uint16).reshape(TOKENS, PROJECTION)[-1].ctypes.data
            self.readout_address = tensor_pointer(self.readout)
            self.result_address = tensor_pointer(self.result)
            self.readout_binding = memory_binding(self.readout)
            self.result_binding = memory_binding(self.result)
            self.wo_weights_binding = memory_binding(self.wo_weights)
            if not args.no_wo_prime:
                # The first command on each fresh layer's Wo buffers has
                # nonreproducible output. Run it on a zero readout before
                # admitting any live activation to those buffers.
                owner.wo.run(self.readout_binding, self.wo_weights_binding, self.result_binding,
                             budget, "prime")
                if args.trace_boundary:
                    nonzero = int(np.count_nonzero(self.result.data.view(np.uint16) & 0x7fff))
                    print(json.dumps({"kind": "mamba_live_wo_prime", "layer": layer, "nonzero": nonzero}), flush=True)
            self.initial_addresses = [(tensor_pointer(state), tensor_pointer(carry)) for state, carry in self.initial]
            self.recurrent_addresses = [(tensor_pointer(state), tensor_pointer(carry)) for state, carry in self.recurrent]
        except Exception:
            self.close()
            raise

    def load_weights(self, directory, expected):
        path = directory / f"layer-{self.layer}.bfp16"
        if path.stat().st_size != expected:
            raise ValueError(f"{path}: unexpected packed BF16 byte count")
        weights = iron.tensor(np.fromfile(path, dtype=np.uint8), device="npu")
        if self.owner.m512_transfer in ("publish", "both"):
            weights._sync_to_device()
        return weights

    def close(self):
        self.selective.close()

    def cast_input(self, _, target):
        self.owner.native.bf16(self.input_address, self.lhs_address, ROW_ELEMENTS)

    def process(self, activation, state_in, output_address, state_out, trace=False, budget=None,
                context_timing=None, prepared=None):
        native = self.owner.native
        begin = perf_counter_ns() if budget is not None else 0

        def finish(name, start):
            now = perf_counter_ns()
            budget[f"{name}_ns"] = now - start
            return now

        if prepared is None:
            ctypes.memmove(self.input_address, activation.ctypes.data, activation.nbytes)
            readout_address = self.readout_address
            direct_projection = None
            tail_address = self.tail_address
        else:
            projected, selective, readout_address, panel_binding = prepared
            if panel_binding is None:
                ctypes.memmove(tensor_pointer(self.projected), projected.ctypes.data, projected.nbytes)
                direct_projection = None
            else:
                direct_projection = projected.ctypes.data, panel_binding
            tail_address = projected.ctypes.data + projected.nbytes - PROJECTION * 2
            ctypes.memmove(self.selective.output[0], selective.ctypes.data, selective.nbytes)
        if budget is not None:
            begin = finish("copy_activation", begin)
        for group, (state, carry) in enumerate(self.initial_addresses):
            native.import_state(state_in, group * self.group_heads, self.group_heads, state, carry, self.values_address)
        if budget is not None:
            begin = finish("import", begin)
        observer = self.owner.context_observer if context_timing is not None else None
        def capture_projection():
            context_timing["after_wi"] = observer.read()

        if observer is not None:
            context_timing["before_wi"] = observer.read()
        self.run_batch(self.owner.pool, anticipate=False, cast=self.cast_input, budget=budget,
                       after_projection=capture_projection if observer is not None else None,
                       projection_ready=prepared is not None, direct_projection=direct_projection)
        if observer is not None:
            context_timing["after_recurrence"] = observer.read()
        if budget is not None:
            begin = finish("pipeline", begin)
            if getattr(self.owner.shared, "cycles", False):
                samples = []
                for _, carry in self.recurrent:
                    words = carry.data.view(np.uint32).reshape(self.group_heads, 640)[::self.owner.lanes, 320:353]
                    if not np.all(words[:, 0] == 0x4F4C4331):
                        raise RuntimeError("missing in-band cycle sample")
                    samples.append(words[:, 1:].reshape(-1, 2, 16).tolist())
                if self.owner.shared.cycles == "transport":
                    budget["transport_samples"] = samples
                else:
                    budget["tile_cycles"] = samples
        for group, (state, _) in enumerate(self.recurrent_addresses):
            if native.pack(state, readout_address, group * self.group_heads, self.group_heads):
                raise RuntimeError("could not pack Wo readout")
        if budget is not None:
            finish("pack", begin)
        if prepared is None:
            self.owner.wo.run(self.readout_binding, self.wo_weights_binding, self.result_binding, budget,
                              context_timing=context_timing)
        if observer is not None:
            context_timing["after_wo"] = observer.read()
            if self.owner.shared is not None and self.owner.shared.load_proof:
                context_timing["wo_crc32"] = zlib.crc32(self.result.data.view(np.uint16))
                if self.owner.shared.load_proof_explicit:
                    repeated = {}
                    self.owner.wo.run(self.readout_binding, self.wo_weights_binding, self.result_binding,
                                      context_timing=repeated, probe_reissue=True)
                    if zlib.crc32(self.result.data.view(np.uint16)) != context_timing["wo_crc32"]:
                        raise RuntimeError("reissued explicit-load Wo changed its BF16 output")
                    context_timing["reissue_wait_ns"] = repeated["wait_ns"]
                    context_timing["reissue_submit_ns"] = repeated["submit_ns"]
        begin = perf_counter_ns() if budget is not None else 0
        if prepared is None:
            native.f32(self.result_address, output_address, ROW_ELEMENTS)
        native.tail(tail_address, self.mx.ctypes.data, self.values_address)
        for group, (state, carry) in enumerate(self.recurrent_addresses):
            first = group * self.group_heads
            if self.carry_out_stride == 640:
                native.export_state(state, carry, self.values_address, first, self.group_heads, state_out)
            else:
                self.export_strided(state, carry, self.values_address, first, self.group_heads, state_out,
                                    self.carry_out_stride)
        if budget is not None:
            finish("export_and_widen", begin)
        if trace:
            return {
                "activation": zlib.crc32(activation),
                "state_in": zlib.crc32(ctypes.string_at(state_in, STATE_ELEMENTS * 4)),
                "wi": zlib.crc32(self.projected.data.view(np.uint16)),
                "readout": zlib.crc32(self.readout.data.view(np.uint16)),
                "wo": zlib.crc32(self.result.data.view(np.uint16)),
                "output": zlib.crc32(ctypes.string_at(output_address, ROW_ELEMENTS * 4)),
                "state_out": zlib.crc32(ctypes.string_at(state_out, STATE_ELEMENTS * 4)),
            }

    def process_large(self, activation, state_in, output_address, state_out, budget):
        mixer = self.owner
        windows = activation.reshape(-1, ROW_ELEMENTS)
        count = len(windows) * TOKENS
        scratch = mixer.projection_scratch(count)
        phase = scratch.phase
        clock = perf_counter_ns
        start = clock()
        correction = mixer.pool.submit(self.selective.run_all, tuple(row.ctypes.data for row in windows),
                                       tuple(row.ctypes.data for row in phase))
        try:
            mixer.native.bf16(activation.ctypes.data, tensor_pointer(scratch.input), activation.size)
            cast_end = clock()
            published = (1, 2) if count == 512 and mixer.m512_transfer in ("publish", "both") else ()
            _, projection = mixer.shared.run(f"wi{count}", scratch.input, self.wi_weights,
                                              scratch.projected, published=published)
            scratch.projected._sync_from_device()
            projected_at = clock()
        finally:
            correction.result()
        corrected_at = clock()
        if budget is not None:
            budget.update(bulk_cast_ns=cast_end - start, bulk_wi_wall_ns=projected_at - cast_end,
                          bulk_wi_hrx_ns=projection.npu_time, bulk_selective_wait_ns=corrected_at - projected_at,
                          bulk_selective_ns=self.selective.compute_ns)

        projected = scratch.projected.data.reshape(len(windows), TOKENS * PROJECTION)
        readout = scratch.readout.data.reshape(len(windows), TOKENS * HEADS * VALUE)
        timings = []
        for index, (window, panel, sideband, target) in enumerate(zip(windows, projected, phase, readout, strict=True)):
            destination = state_out if index + 1 == len(windows) else scratch.state.ctypes.data
            detail = {} if budget is not None else None
            binding = None
            if count == 512 and mixer.m512_transfer in ("direct", "both"):
                binding = scratch.projected.buffer_object(), index * panel.nbytes, panel.nbytes
            self.process(window, state_in, None, destination, budget=detail,
                         prepared=(panel, sideband, target.ctypes.data, binding))
            state_in = destination
            if detail is not None:
                timings.append(detail)
        mixer.wo.run(memory_binding(scratch.readout), self.wo_weights_binding, memory_binding(scratch.output),
                     budget, tokens=count)
        widen_start = clock()
        mixer.native.f32(tensor_pointer(scratch.output), output_address, activation.size)
        if budget is not None:
            budget.update(windows=timings, bulk_widen_ns=clock() - widen_start)


class Mixer:
    def __init__(self, args, pool, resources):
        self.args = args
        self.pool = pool
        self.resources = resources
        self.native = Native(args.ggml_library, args.state_library)
        self.reader = GGUFReader(args.model)
        self.entries = {entry.name: entry for entry in self.reader.tensors}
        self.allowed_layers = {int(name.split(".")[1]) for name in self.entries
                               if name.startswith("blk.") and name.endswith(".ssm_in.weight")}
        if len(self.allowed_layers) != 29:
            raise ValueError("the worker expects the 29 Olala Mamba layers")
        epsilon = self.reader.fields["olala.attention.layer_norm_rms_epsilon"]
        if not np.isclose(epsilon.parts[epsilon.data[0]][0], 1e-6, rtol=1e-6, atol=0):
            raise ValueError("Olala RMS epsilon differs from the precompiled images")
        self.producer = run_path(str(SCRIPTS / "mamba-private-native.py"))["PrivateProducer"]
        self.selective_type = run_path(str(SCRIPTS / "mamba-layer-compare.py"))["SelectiveProjection"]
        self.build_schedule = run_path(str(SCRIPTS / "mamba-wave-pipeline.py"))["build_schedule"]
        self.layers = {}
        self.batch_scratch = {}
        self.projection_batch = getattr(args, "projection_batch", None)
        self.m512_transfer = getattr(args, "m512_transfer", "copy")
        self.staged_state = np.empty(STATE_ELEMENTS, dtype=np.float32) if self.projection_batch is not None else None
        self.context_observer = None
        if getattr(args, "wo_context", False):
            self.context_observer = ContextObserver()
            resources.callback(self.context_observer.close)
        self.shared = None
        self.lanes, self.waves = 8, 2
        self.projection_weights = args.projection_bundle
        self.output_weights = args.output_bundle
        mode = getattr(args, "wo_mode", "default")
        if mode == "resident":
            self.shared = ResidentContext(resources, HRXContext.get(), args.wo_artifacts, args.wo_context)
            self.lanes, self.waves = self.shared.lanes, self.shared.waves
            if not self.shared.same_weights:
                self.projection_weights = args.wo_artifacts / "wi"
                self.output_weights = args.wo_artifacts / "wo"
            self.wi = self.shared.input
        elif mode == "pdi":
            self.shared = SharedContext(resources, HRXContext.get(), args.projection_bundle, args.output_bundle,
                                        args.artifacts / "packed_w2", args.wo_artifacts, args.wo_context,
                                        args.wo_load_proof, args.wo_load_proof_explicit)
            self.wi = self.shared.input
        else:
            self.wi = NPUKernel(args.projection_bundle / "mamba-flm-128.xclbin",
                                args.projection_bundle / "mamba-flm-128.txn", num_host_bos=3)
        self.wo = OutputProjection(args.output_bundle, self.shared)
        self.resources.callback(self.wo.close)
        if self.projection_batch is not None:
            if not isinstance(self.shared, ResidentContext):
                raise ValueError("batched projections require a resident PDI")
            for count in (256, 512):
                if count <= self.projection_batch and not all(f"{role}{count}" in self.shared.handles
                                                              for role in ("wi", "wo")):
                    raise ValueError(f"resident PDI lacks the M{count} projection transactions")

    def projection_scratch(self, count):
        if count not in self.batch_scratch:
            scratch = self.batch_scratch[count] = SimpleNamespace(
                input=iron.zeros((count * EMBEDDING,), dtype=bfloat16, device="npu"),
                projected=iron.zeros((count * PROJECTION,), dtype=bfloat16, device="npu"),
                readout=iron.zeros((count * HEADS * VALUE,), dtype=bfloat16, device="npu"),
                output=iron.zeros((count * EMBEDDING,), dtype=bfloat16, device="npu"),
                state=np.empty(STATE_ELEMENTS, dtype=np.float32),
                phase=np.empty((count // TOKENS, TOKENS, WIDTH // 4 + HEADS), dtype=np.float32))
            scratch.output._sync_to_device()
            if count == 512 and self.m512_transfer in ("publish", "both"):
                scratch.projected._sync_to_device()
        return self.batch_scratch[count]

    def dispatch(self, layer, activation, state_in, output, state_out, trace=False, budget=None,
                 context_timing=None):
        if layer not in self.allowed_layers:
            raise ValueError(f"layer {layer} is outside the Mamba mixer")
        if layer not in self.layers:
            begin = perf_counter_ns() if budget is not None else 0
            context = self.layers[layer] = Layer(self, layer, budget)
            if budget is not None:
                budget["layer_init_ns"] = perf_counter_ns() - begin
            self.resources.callback(context.close)
        context = self.layers[layer]
        if activation.size == ROW_ELEMENTS:
            return context.process(activation, state_in, output, state_out, trace, budget, context_timing)
        if self.projection_batch is None or activation.size // EMBEDDING not in (256, 512):
            raise ValueError("invalid enlarged mixer activation")
        # A graph node can contain multiple projection batches, each of which
        # advances the same recurrent row in M128 windows.
        if context_timing is not None or trace:
            raise ValueError("boundary tracing requires an M128 activation")
        batch_elements = self.projection_batch * EMBEDDING
        timings = []
        for start in range(0, activation.size, batch_elements):
            end = min(start + batch_elements, activation.size)
            destination = state_out if end == activation.size else self.staged_state.ctypes.data
            target = output + start * ctypes.sizeof(ctypes.c_float)
            detail = {} if budget is not None else None
            if end - start == ROW_ELEMENTS:
                context.process(activation[start:end], state_in, target, destination, budget=detail)
            else:
                context.process_large(activation[start:end], state_in, target, destination, detail)
            state_in = destination
            if detail is not None:
                timings.append(detail)
        if budget is not None:
            budget["projection_chunks"] = timings


def read_request(client):
    data = bytearray()
    while len(data) < REQUEST.size:
        chunk = client.recv(REQUEST.size - len(data))
        if not chunk:
            if data:
                raise ValueError("incomplete mixer request")
            return None
        data.extend(chunk)
    return REQUEST.unpack(data)


def serve_client(client, shared, mixer):
    variable = mixer.projection_batch is not None
    capacity = (BATCH_TOKENS if variable else TOKENS) * EMBEDDING
    state_in = shared[capacity:capacity + STATE_ELEMENTS]
    activation = shared[:capacity]
    output = shared[capacity + STATE_ELEMENTS:2 * capacity + STATE_ELEMENTS]
    state_out = shared[-STATE_ELEMENTS:]
    histories = {}
    counts = Counter()
    layers = Counter()
    layer_service_ns = Counter()
    budget_rows = [] if mixer.args.budget else None
    context_rows = []
    started = perf_counter_ns()
    while (request := read_request(client)) is not None:
        received = perf_counter_ns() if budget_rows is not None else 0
        magic, layer, slot, position = request
        if variable:
            count = magic & 0xFFFF if magic & 0xFFFF0000 == BATCH_MAGIC else 0
        else:
            count = TOKENS if magic == MAGIC else 0
        if count not in (128, 256, 512):
            client.sendall(RESPONSE.pack(-1))
            break
        identity = layer, slot
        previous = histories.get(identity)
        if position == UNKNOWN_POSITION:
            continuity = "position_unknown"
        elif position == 0:
            continuity = "start"
        elif previous is not None and previous[0] == position and previous[1] == zlib.crc32(state_in):
            continuity = "consecutive"
        else:
            continuity = "import"
        counts[continuity] += 1
        timing = {} if budget_rows is not None else None
        context_timing = {} if (mixer.context_observer is not None and
                                layer in (0, 17) and len(context_rows) < 16) else None
        dispatched = perf_counter_ns()
        try:
            watchdog = context_timing is not None and mixer.shared is not None
            if watchdog:
                faulthandler.dump_traceback_later(8, repeat=True)
            trace = mixer.args.trace_boundary and layer in (0, 1) and position == 0
            checksums = mixer.dispatch(layer, activation[:count * EMBEDDING], state_in.ctypes.data, output.ctypes.data,
                                       state_out.ctypes.data, trace, timing, context_timing)
            if context_timing is not None:
                context_rows.append(dict(context_timing, layer=layer, slot=slot, position=position))
            if checksums is not None:
                print(json.dumps({"kind": "mamba_live_boundary", "layer": layer, "slot": slot,
                                  "position": position, "crc32": checksums}), flush=True)
        except Exception as error:
            counts["errors"] += 1
            histories.pop(identity, None)
            print(json.dumps({"error": str(error), "layer": layer, "slot": slot, "position": position}), flush=True)
            client.sendall(RESPONSE.pack(-1))
            continue
        finally:
            if watchdog:
                faulthandler.cancel_dump_traceback_later()
        service_done = perf_counter_ns()
        layer_service_ns[layer] += service_done - dispatched
        if position != UNKNOWN_POSITION:
            histories[identity] = (position + count, zlib.crc32(state_out))
        layers[layer] += 1
        counts["requests"] += 1
        if variable:
            counts["causal_windows"] += count // TOKENS
        if budget_rows is not None:
            reply_at = perf_counter_ns()
            budget_rows.append(dict(timing, layer=layer, slot=slot, position=position, tokens=count, continuity=continuity,
                                    pre_service_ns=dispatched - received, service_ns=service_done - dispatched,
                                    post_service_ns=reply_at - service_done))
        client.sendall(RESPONSE.pack(0))
    if budget_rows is not None:
        for row in budget_rows:
            print(json.dumps({"kind": "mamba_live_budget", **row}))
    for row in context_rows:
        print(json.dumps({"kind": "mamba_live_wo_context", **row}))
    print(json.dumps({"kind": "mamba_live_client", "counts": dict(counts), "layers": sorted(layers),
                      "requests_per_layer": dict(layers),
                      "mean_service_us_by_layer": {layer: duration / layers[layer] / 1000
                                                   for layer, duration in layer_service_ns.items()},
                      "wall_us": (perf_counter_ns() - started) / 1000}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("socket", "model", "projection-bundle", "output-bundle", "private-library", "ggml-library",
                 "state-library", "selective-library", "artifacts"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpus", required=True, type=int, nargs="+")
    parser.add_argument("--phase-cpus", type=int, nargs="+", help="defaults to one core from --cpus")
    parser.add_argument("--trace-boundary", action="store_true", help="diagnostic CRCs of the first window at layers 0 and 1")
    parser.add_argument("--no-wo-prime", action="store_true", help="reproduce cold Wo solely for diagnosis")
    parser.add_argument("--budget", action="store_true", help="record host service wall time by stage")
    parser.add_argument("--wo-context", action="store_true", help="sample AMD XDNA contexts around Wo")
    parser.add_argument("--wo-mode", choices=("default", "pdi", "resident"), default="default",
                        help="choose separate images, explicit PDI loads, or one resident image")
    parser.add_argument("--wo-artifacts", type=Path, help="directory with the resident image or verified PDIs")
    parser.add_argument("--projection-batch", choices=(128, 256, 512), type=int,
                        help="use the variable mailbox and cap resident projection batches")
    parser.add_argument("--m512-transfer", choices=("copy", "direct", "publish", "both"), default="copy",
                        help="compare direct Wi panels or reduced Wi BO publication at M512")
    parser.add_argument("--wo-load-proof", action="store_true",
                        help="measure a projection LOAD_PDI with no Wo operands, then Wo")
    parser.add_argument("--wo-load-proof-explicit", action="store_true",
                        help="also name the same projection PDI on Wo and reissue that handle")
    args = parser.parse_args()
    if args.wo_mode != "default" and (args.wo_artifacts is None or args.no_wo_prime):
        parser.error("shared context modes require --wo-artifacts and the per-layer Wo prime")
    if args.wo_load_proof and (args.wo_mode != "pdi" or not args.wo_context):
        parser.error("--wo-load-proof requires --wo-mode pdi and --wo-context")
    if args.wo_load_proof_explicit and not args.wo_load_proof:
        parser.error("--wo-load-proof-explicit requires --wo-load-proof")
    if args.projection_batch is not None and (args.wo_mode != "resident" or args.wo_context or args.trace_boundary):
        parser.error("--projection-batch requires a resident image without boundary tracing")
    if args.m512_transfer != "copy" and args.projection_batch != 512:
        parser.error("--m512-transfer requires --projection-batch 512")
    args.phase_cpus = args.phase_cpus or args.cpus[:1]
    work = SCRIPTS.parent / ".work"
    path = args.socket.resolve()
    if not path.is_relative_to(work) or not path.parent.is_dir():
        parser.error("the socket path must be in an existing .work directory")
    args.cpus = tuple(args.cpus)
    if len(set(args.cpus)) != len(args.cpus) or not set(args.phase_cpus) <= set(args.cpus):
        parser.error("--cpus must be distinct and contain --phase-cpus")
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    mailbox_path = Path(str(path) + ".bin")
    fd = os.open(mailbox_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    socket_created = False
    try:
        capacity = BATCH_TOKENS if args.projection_batch is not None else TOKENS
        mailbox_bytes = 2 * (capacity * EMBEDDING + STATE_ELEMENTS) * 4
        os.ftruncate(fd, mailbox_bytes)
        with (mmap.mmap(fd, mailbox_bytes) as mailbox,
              socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener, ExitStack() as resources):
            shared = np.ndarray((mailbox_bytes // 4,), dtype="<f4", buffer=mailbox)
            pool = resources.enter_context(ThreadPoolExecutor(max_workers=1, initializer=os.sched_setaffinity,
                                                              initargs=(0, set(args.cpus))))
            pool.submit(lambda: None).result()
            resources.enter_context(iron.set_current_device(NPU2()))
            mixer = Mixer(args, pool, resources)
            listener.bind(str(path))
            socket_created = True
            path.chmod(0o600)
            listener.listen(1)
            print(json.dumps({"kind": "mamba_live_ready", "socket": str(path),
                              "mamba_layers": sorted(mixer.allowed_layers), "mailbox_bytes": mailbox_bytes}), flush=True)
            try:
                while True:
                    client, _ = listener.accept()
                    with client:
                        try:
                            serve_client(client, shared, mixer)
                        except (ConnectionError, ValueError) as error:
                            print(json.dumps({"client_error": str(error)}), flush=True)
            finally:
                del shared
    finally:
        os.close(fd)
        mailbox_path.unlink(missing_ok=True)
        if socket_created:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
