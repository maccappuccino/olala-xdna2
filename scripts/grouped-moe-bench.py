"""Measure grouped expert execution on a subset selected by Olala's original router."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from runpy import run_path
from statistics import median
from time import perf_counter_ns

from aie.utils.hostruntime.hrxruntime import HRXContext
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
from gguf import GGUFReader, dequantize
from ml_dtypes import bfloat16
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("cpu_library")
    args = parser.parse_args()
    base = run_path(str(Path(__file__).with_name("async-experts-bench.py")))
    tensors = {t.name.removeprefix("blk.0."): t for t in GGUFReader(args.model).tensors
               if t.name.startswith("blk.0.")}

    def weights(name):
        tensor = tensors[name]
        return dequantize(tensor.data, tensor.tensor_type)

    router = weights("ffn_gate_inp.weight")
    bias = weights("exp_probs_b")
    latent = weights("ffn_latent_down.weight")
    up, down = (tensors[name] for name in ("ffn_up_exps.weight", "ffn_down_exps.weight"))
    rng = np.random.default_rng(42)
    x = rng.standard_normal((512, router.shape[1]), dtype=np.float32)
    probabilities = base["sigmoid"](x @ router.T)
    routes = np.argsort(-(probabilities + bias), axis=1, kind="stable")[:, :6]
    histogram = np.bincount(routes.ravel(), minlength=router.shape[0])
    ids = np.argsort(-histogram, kind="stable")[:3]
    rows = np.stack([np.flatnonzero(np.any(routes == eid, axis=1))[:8] for eid in ids])
    if rows.shape != (3, 8):
        raise RuntimeError("insufficient routed tokens for the comparison")
    u, d = (dequantize(t.data[ids], t.tensor_type).astype(bfloat16) for t in (up, down))
    raw_up, raw_down = (np.ascontiguousarray(t.data[ids]) for t in (up, down))
    a = (x @ latent.T)[rows]
    cpu = base["ggml_cpu_reference"](args.cpu_library, *map(int, up.shape[:2]))
    context = HRXContext.get()
    print(json.dumps({"selected_experts": ids.tolist(), "selected_counts": histogram[ids].tolist()}),
          flush=True)
    control = []
    with ExitStack() as stack:
        single = HRXTensor(np.ascontiguousarray(a[:, 0].astype(bfloat16)))
        record, collect = base["bound_ffn"](stack, context, u, d, single)
        for token in range(8):
            single.data[:] = a[:, token].astype(bfloat16)
            context.flush_range(single.buffer_object(), 0, single.nbytes_alloc())
            record()
            control.append(collect())
    control = np.stack(control, axis=1)
    for group in (1, 4, 8, 1):
        packed_a = a[:, :group].astype(bfloat16).copy()
        with ExitStack() as stack:
            record, collect = base["bound_ffn"](stack, context, u, d, HRXTensor(packed_a), group=group)

            def npu():
                record()
                return collect().reshape(3, group, -1)

            def ggml():
                # The existing SIMD control broadcasts one input over its
                # expert argument. Routed groups have distinct inputs.
                return np.stack([
                    np.concatenate([cpu(raw_up[e:e + 1], raw_down[e:e + 1],
                                        np.ascontiguousarray(a[e, t]))
                                    for e in range(len(ids))])
                    for t in range(group)
                ], axis=1)

            metrics = {"group": group}
            for label, fn in (("npu", npu), ("ggml", ggml)):
                observed = fn()
                durations = []
                for _ in range(25):
                    start = perf_counter_ns()
                    fn()
                    durations.append(perf_counter_ns() - start)
                metrics[label + "_us"] = median(durations) / 1000
                if label == "npu":
                    actual = observed
                else:
                    metrics["relative_l2_vs_ggml"] = float(np.linalg.norm(actual - observed) / np.linalg.norm(observed))

            u32, d32 = u.astype(np.float32), d.astype(np.float32)
            expected = np.stack([base["cpu_experts"](u32, d32, packed_a[:, t].astype(np.float32))
                                 for t in range(group)], axis=1)
            error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
            metrics["relative_l2_vs_bf16"] = error
            np.testing.assert_array_equal(actual, control[:, :group])
            metrics["exact_vs_ungrouped_npu"] = True
            print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
