"""Compare paired Olala live-mixer and GGML diagnostics outside timed inference."""

import argparse
import json
from pathlib import Path
import struct

from gguf import GGUFReader
import numpy as np


N_LAYERS = 36
HEADS, VALUE_WIDTH, KEY_WIDTH, RANK, ANGLES = 48, 64, 128, 4, 32
STATE_COMPONENTS = {
    "S": HEADS * VALUE_WIDTH * KEY_WIDTH,
    "K": HEADS * RANK * KEY_WIDTH,
    "V": HEADS * RANK * VALUE_WIDTH,
    "phase": HEADS * ANGLES,
}
S_BYTES = 4 * sum(STATE_COMPONENTS.values())
R_BYTES = 4 * 2 * 128 * 12


def mamba_layers(model):
    reader = GGUFReader(model)
    layers = {int(tensor.name.split(".")[1]) for tensor in reader.tensors
              if tensor.name.startswith("blk.") and tensor.name.endswith(".ssm_in.weight")}
    if len(layers) != 29 or not layers <= set(range(N_LAYERS)):
        raise ValueError(f"{model}: expected the 29 Olala Mamba layers")
    return sorted(layers)


def recurrent_state(path, sequence, position):
    """Read llama_state_seq_get_data_ext(..., LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)."""
    data = path.read_bytes()
    offset = 0

    def read(layout):
        nonlocal offset
        fields = struct.unpack_from(layout, data, offset)
        offset += struct.calcsize(layout)
        return fields

    # Olala stores one logical current cell per saved sequence. The serialized
    # cell position is inclusive, while the driver's checkpoint is exclusive.
    if (read("<Ii") != (0xAF143CD8, sequence) or read("<I") != (1,)
            or read("<iI") != (position - 1, 0) or read("<II") != (0, N_LAYERS)):
        raise ValueError(f"{path}: unexpected Olala recurrent sequence header at position {position}")
    rows = {}
    for component, width in (("R", R_BYTES), ("S", S_BYTES)):
        tensors = []
        for layer in range(N_LAYERS):
            value_type, row_bytes = read("<iQ")
            if value_type != 0 or row_bytes != width or offset + row_bytes > len(data):
                raise ValueError(f"{path}: invalid FP32 {component} row at layer {layer}")
            tensors.append(np.frombuffer(data, dtype="<f4", count=width // 4, offset=offset))
            offset += width
        rows[component] = tensors
    if offset != len(data):
        raise ValueError(f"{path}: unexpected data after the recurrent rows")
    return rows


def error_totals(reference, candidate, angular=False):
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if reference.shape != candidate.shape or not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("unmatched or non-finite numeric data")
    delta = candidate - reference
    if angular:
        # Host publication may wrap an otherwise equivalent angle by 2 pi.
        delta = np.remainder(delta + np.pi, 2 * np.pi) - np.pi
    return (delta.size, abs(delta).max(), abs(delta).sum(), np.square(delta).sum(), np.square(reference).sum())


def summarize_errors(totals, angular=False):
    n = sum(row[0] for row in totals)
    squares = sum(row[3] for row in totals)
    reference_squares = sum(row[4] for row in totals)
    result = {"elements": n, "max_abs": float(max(row[1] for row in totals)),
              "mae": float(sum(row[2] for row in totals) / n), "rmse": float(np.sqrt(squares / n))}
    if not angular:
        result["relative_l2"] = float(np.sqrt(squares / reference_squares)) if reference_squares else None
    return result


def aligned_rows(reference, candidate, identity):
    ref_keys = [tuple(row[key] for key in identity) for row in reference]
    new_keys = [tuple(row[key] for key in identity) for row in candidate]
    new_indices = {key: i for i, key in enumerate(new_keys)}
    if (len(set(ref_keys)) != len(ref_keys) or len(new_indices) != len(new_keys)
            or set(ref_keys) != new_indices.keys()):
        raise ValueError(f"unmatched or duplicate diagnostic rows for {identity}")
    return [new_indices[key] for key in ref_keys]


def compare_states(reference_meta, experiment_meta, reference_root, experiment_root, layers):
    reference, experiment = reference_meta["states"], experiment_meta["states"]
    indices = aligned_rows(reference, experiment, ("seq", "position"))
    all_snapshots = []
    component_offsets = np.cumsum([0, *STATE_COMPONENTS.values()])
    for ref, index in zip(reference, indices):
        new = experiment[index]
        ref_state = recurrent_state(reference_root / ref["path"], ref["seq"], ref["position"])
        new_state = recurrent_state(experiment_root / new["path"], new["seq"], new["position"])
        per_layer = {layer: {} for layer in layers}
        aggregate = {}
        for component_index, component in enumerate(STATE_COMPONENTS):
            left, right = component_offsets[component_index:component_index + 2]
            angular = component == "phase"
            totals = []
            for layer in layers:
                sample = error_totals(ref_state["S"][layer][left:right], new_state["S"][layer][left:right], angular)
                totals.append(sample)
                per_layer[layer][component] = summarize_errors([sample], angular)
            aggregate[component] = summarize_errors(totals, angular)
        non_mamba_layers = set(range(N_LAYERS)) - set(layers)
        aggregate["attention_KV_carry"] = summarize_errors([
            error_totals(ref_state["R"][layer], new_state["R"][layer]) for layer in non_mamba_layers])
        all_snapshots.append({"seq": ref["seq"], "position": ref["position"],
                              "aggregate": aggregate, "layers": per_layer})
    return all_snapshots


def open_logits(prefix, count, vocab):
    path = Path(str(prefix) + ".logits.f32")
    if path.stat().st_size != count * vocab * 4:
        raise ValueError(f"{path}: incorrect FP32 logits size")
    return np.memmap(path, dtype="<f4", mode="r", shape=(count, vocab))


def compare_logits(reference_meta, experiment_meta, reference_prefix, experiment_prefix):
    reference, experiment = reference_meta["logit_rows"], experiment_meta["logit_rows"]
    indices = aligned_rows(reference, experiment, ("seq", "position", "target"))
    vocab = reference_meta["n_vocab"]
    if vocab != experiment_meta["n_vocab"] or vocab < 5 or not reference:
        raise ValueError("incompatible or missing logit rows")
    ref_logits = open_logits(reference_prefix, len(reference), vocab)
    new_logits = open_logits(experiment_prefix, len(experiment), vocab)
    totals, rows = [], []
    for i, j in enumerate(indices):
        ref, new = ref_logits[i].astype(np.float64), new_logits[j].astype(np.float64)
        errors = error_totals(ref, new)
        totals.append(errors)
        ref_logp = ref - np.logaddexp.reduce(ref)
        new_logp = new - np.logaddexp.reduce(new)
        ref_top = np.argpartition(ref, -5)[-5:]
        new_top = np.argpartition(new, -5)[-5:]
        row = dict(reference[i], **summarize_errors([errors]))
        row.update(top1_match=bool(ref.argmax() == new.argmax()),
                   top5_overlap=len(np.intersect1d(ref_top, new_top)),
                   kl_reference_candidate=max(0.0, float(np.exp(ref_logp) @ (ref_logp - new_logp))))
        target = row["target"]
        if target is not None and 0 <= target < vocab:
            row["reference_nll"] = float(-ref_logp[target])
            row["candidate_nll"] = float(-new_logp[target])
        rows.append(row)
    return {"aggregate": dict(summarize_errors(totals), rows=len(rows),
                              top1_matches=sum(row["top1_match"] for row in rows),
                              mean_top5_overlap=float(np.mean([row["top5_overlap"] for row in rows])),
                              mean_kl_reference_candidate=float(np.mean([row["kl_reference_candidate"] for row in rows]))),
            "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="reference driver JSON")
    parser.add_argument("--candidate", type=Path, required=True, help="candidate driver JSON")
    args = parser.parse_args()
    try:
        ref = json.loads(args.reference.read_text())
        new = json.loads(args.candidate.read_text())
        if ref["tokens_per_seq"] != new["tokens_per_seq"]:
            raise ValueError("the diagnostics use different context lengths")
        if not ref["states"]:
            raise ValueError("the diagnostics have no recurrent snapshots")
        layers = mamba_layers(args.model)
        report = {"tokens_per_seq": ref["tokens_per_seq"], "mamba_layers": layers,
                  "perplexity": {"reference": ref["perplexity"], "candidate": new["perplexity"]},
                  "logits": compare_logits(ref, new, args.reference.with_suffix(""), args.candidate.with_suffix("")),
                  "states": compare_states(ref, new, args.reference.parent, args.candidate.parent, layers)}
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, struct.error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
