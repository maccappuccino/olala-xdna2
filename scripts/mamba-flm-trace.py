"""Profile one FastFlowLM Mamba projection on a traced diagnostic overlay."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
from runpy import run_path
from statistics import median
from tempfile import mkdtemp
from unittest.mock import patch

import aie.iron as iron
from aie.iron import Program
from aie.iron.device import NPU2
from aie.utils.trace import TraceConfig
from aie.utils.trace.events import CoreEvent
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
from iron.common import Precision
from iron.operators.flm import ProjectionGEMM
from iron.operators.flm.gemm import op
from ml_dtypes import bfloat16
import numpy as np

from hrx_trace import capture_image, summarize


def run_projection_trace(dma_only=False):
    directory = Path(mkdtemp(prefix="mamba-flm-trace-", dir=os.environ["TMPDIR"]))
    config = TraceConfig(trace_size=1 << 20, trace_file=str(directory / "trace.txt"))
    rng = np.random.default_rng(42)
    m, k, n = 256, 1536, 7680
    left = rng.standard_normal((m, k), dtype=np.float32).astype(bfloat16)
    right = rng.standard_normal((k, n), dtype=np.float32).astype(bfloat16)
    resolve = ProjectionGEMM.resolve
    enable_trace = Program.enable_trace
    fused_mm = op.fused_mm
    device = NPU2()

    def leave_trace_column(operator, dev):
        resolved = resolve(operator, dev)
        return resolved.replace(cols=dev.cols - 1, rows=2, c_l2=64 * resolved.tile_n)

    def enable_events(program, size, **kwargs):
        enable_trace(program, size, **kwargs, egress_shim_col=device.cols - 1,
                     coretile_events=[CoreEvent.INSTR_EVENT_0, CoreEvent.INSTR_EVENT_1,
                                      CoreEvent.LOCK_STALL, CoreEvent.MEMORY_STALL])

    def mark_steps(**kwargs):
        return fused_mm(**kwargs, step_markers=True)

    variant = nullcontext()
    if dma_only:
        override = run_path(str(Path(__file__).with_name("flm-pack-a-l1.py")))["packed_a_source"]
        variant = override(directory / "aie", dma_only=True)
    with (
        iron.set_current_device(device),
        variant,
        patch.object(ProjectionGEMM, "resolve", leave_trace_column),
        patch.object(ProjectionGEMM, "_reference_shape", property(lambda _: (m, k, n))),
        patch.object(ProjectionGEMM, "_b_slots", property(lambda _: 3)),
        patch.object(Program, "enable_trace", enable_events),
        patch.object(op, "fused_mm", mark_steps),
        patch.object(op, "_FRAMES", {}),
    ):
        projection = ProjectionGEMM(M=m, K=k, N=n, precision=Precision.MEDIUM, bfp16_b=True, trace=config)
        artifacts = projection.compile()
        a = HRXTensor(np.ascontiguousarray(left.reshape(projection.A.host_shape)))
        b = HRXTensor(np.ascontiguousarray(projection.pack_b(right).reshape(projection.B.host_shape)))
        c = HRXTensor(projection.C.host_shape, dtype=projection.C.host_dtype)
        paths = capture_image(artifacts.image, artifacts.insts, artifacts.lowered_mlir, config, a, b, c)
        observed = c.numpy().reshape(m, n)[:8, :32].astype(np.float32)
        expected = left[:8].astype(np.float32) @ right[:, :32].astype(np.float32)
        if dma_only:
            np.testing.assert_array_equal(observed, 0)
        error = 0.0 if dma_only else float(np.linalg.norm(observed - expected) / np.linalg.norm(expected))
        if not error < 0.025:
            raise RuntimeError(f"BFP16 projection error {error}")
        print(json.dumps({"operator": "mamba-flm-trace", "paths": [str(path) for path in paths],
                          "dma_only": dma_only, "compute_rows": 2, "compute_columns": device.cols - 1,
                          "relative_l2": error, "summary": [summarize(path) for path in paths],
                          "phase_cycles": [summarize_projection_phases(path) for path in paths]}), flush=True)


def summarize_projection_phases(path):
    events = json.loads(Path(path).read_text())
    starts, ends = ([e["ts"] for e in events if e["name"] == name and e["ph"] == "B"]
                    for name in ("INSTR_EVENT_0", "INSTR_EVENT_1"))
    # One clear, 3 K panels × 4 slices × 2 A bands, and 8 output chunks.
    if len(starts) != 1188 or len(ends) != len(starts):
        raise RuntimeError(f"Incomplete projection trace: {len(starts)} starts, {len(ends)} ends")
    spans = [end - start for start, end in zip(starts, ends, strict=True)]
    return {name: {"median": median(values), "total": sum(values)} for name, values in (
        ("clear", spans[::33]),
        ("k_step", [v for i, v in enumerate(spans) if 1 <= i % 33 < 25]),
        ("epilogue", [v for i, v in enumerate(spans) if i % 33 >= 25]),
    )}
