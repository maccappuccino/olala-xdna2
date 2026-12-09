"""Build or verify the physical Olala FastFlowLM weight arena offline."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory


FORMAT = "olala-xdna2-weight-arena"
VERSION = 1
ALIGNMENT = 4096
COLUMNS = 8
ROWS = 4
LAYOUT = {
    "device": "AIE2P", "role": "mamba-input", "encoding": "fastflowlm-bfp16ebs8",
    "input": 1536, "output": 7680, "useful_output": 7344, "padding": "trailing-zero",
    "k_tile": 512, "n_tile": 64, "ct_k": 128, "rounding": "conv_even", "file_offset": 0,
}


def digest_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_bundle_manifest(path):
    manifest = json.loads(path.read_text())
    if (manifest["format"], manifest["version"], manifest["layout"]) != ("olala-xdna2-native", 1, LAYOUT):
        raise ValueError("expected the verified standard FastFlowLM Mamba input bundle")
    if len(manifest["layers"]) != 29 or any(str(int(i)) != i or int(i) < 0 for i in manifest["layers"]):
        raise ValueError("unexpected set of layer identifiers")
    if set(manifest["programs"]) != {"128", "256", "512"}:
        raise ValueError("expected programs M128, M256 and M512")
    return manifest


def transfer_plan():
    n_blocks = LAYOUT["output"] // LAYOUT["n_tile"]
    k_blocks = LAYOUT["input"] // LAYOUT["k_tile"]
    slot_bytes = LAYOUT["k_tile"] * LAYOUT["n_tile"] // 8 * 9
    return {
        "columns": COLUMNS,
        "compute_rows": ROWS,
        "kernel_weight_argument": 1,
        "order": ["n_tile", "k_tile", "k_slice", "n_block8", "k_block8", "n_lane", "ebs8"],
        "slot_bytes": slot_bytes,
        "slot_count_per_n_tile": k_blocks,
        "column_transfers": [
            {
                "column": column,
                "destination": "MemTile on the same column",
                "broadcast": [[column, row] for row in range(2, 2 + ROWS)],
                "bursts": [
                    {"n_tile": n, "offset_in_weight_bytes": n * k_blocks * slot_bytes,
                     "length_bytes": k_blocks * slot_bytes}
                    for n in range(column, n_blocks, COLUMNS)
                ],
            }
            for column in range(COLUMNS)
        ],
        "channel_authority": "compiled transaction for the selected image",
        "scope": "unique B ranges, not DMA execution order or transfer counters",
    }


def build(bundle, reference, output):
    source = read_bundle_manifest(reference)
    plan = transfer_plan()
    weight_bytes = sum(
        burst["length_bytes"] for column in plan["column_transfers"] for burst in column["bursts"]
    )
    for shape, program in source["programs"].items():
        for extension, expected in program.items():
            path = bundle / f"mamba-flm-{shape}.{extension}"
            if path.stat().st_size != expected["bytes"] or digest_file(path) != expected["sha256"]:
                raise ValueError(f"{path}: executable or transaction differs from the native manifest")
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".olala-arena-", dir=output.parent) as temp:
        staging = Path(temp) / "bundle"
        staging.mkdir()
        entries = {}
        unique = {}
        with (staging / "weights.bin").open("wb") as stream:
            for layer in sorted(source["layers"], key=int):
                expected = source["layers"][layer]["payload"]
                packed = (bundle / f"layer-{layer}.bfp16").read_bytes()
                fingerprint = sha256(packed).hexdigest()
                if len(packed) != weight_bytes or expected != {"bytes": len(packed), "sha256": fingerprint}:
                    raise ValueError(f"layer {layer}: inconsistent FastFlowLM panel payload")
                if fingerprint not in unique:
                    stream.write(bytes((-stream.tell()) % ALIGNMENT))
                    unique[fingerprint] = stream.tell()
                    stream.write(packed)
                entries[layer] = {"offset_bytes": unique[fingerprint], "length_bytes": len(packed),
                                  "sha256": fingerprint}
            size = stream.tell()
        manifest = {
            "format": FORMAT, "version": VERSION, "alignment_bytes": ALIGNMENT,
            "source": source["source_gguf"], "reference_manifest_sha256": digest_file(reference),
            "layout": LAYOUT, "programs": source["programs"], "static_transfer_plan": plan,
            "layers": entries, "arena_bytes": size,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        checked = verify(staging, reference)
        staging.rename(output)
    return checked


def verify(arena, reference):
    source = read_bundle_manifest(reference)
    manifest = json.loads((arena / "manifest.json").read_text())
    if (manifest["format"], manifest["version"], manifest["alignment_bytes"],
            manifest["layout"], manifest["static_transfer_plan"]) != (
            FORMAT, VERSION, ALIGNMENT, LAYOUT, transfer_plan()):
        raise ValueError("unsupported arena or transfer plan")
    if (manifest["reference_manifest_sha256"] != digest_file(reference)
            or manifest["source"] != source["source_gguf"] or manifest["programs"] != source["programs"]
            or set(manifest["layers"]) != set(source["layers"])):
        raise ValueError("arena identity does not match the verified bundle")
    path = arena / "weights.bin"
    size = path.stat().st_size
    if manifest["arena_bytes"] != size:
        raise ValueError("invalid arena size")
    unique = {}
    with path.open("rb") as stream:
        for layer, entry in manifest["layers"].items():
            offset, length = entry["offset_bytes"], entry["length_bytes"]
            fingerprint = entry["sha256"]
            if (type(offset) is not int or type(length) is not int or offset < 0 or offset % ALIGNMENT
                    or length <= 0 or offset + length > size
                    or {"bytes": length, "sha256": fingerprint} != source["layers"][layer]["payload"]):
                raise ValueError(f"layer {layer}: invalid HRX slice")
            if fingerprint in unique:
                if unique[fingerprint] != (offset, length):
                    raise ValueError(f"layer {layer}: duplicate panel payload")
                continue
            stream.seek(offset)
            if sha256(stream.read(length)).hexdigest() != fingerprint:
                raise ValueError(f"layer {layer}: arena bytes differ from FastFlowLM")
            unique[fingerprint] = (offset, length)
        end = 0
        for offset, length in sorted(unique.values()):
            aligned = end + (-end) % ALIGNMENT
            stream.seek(end)
            if offset != aligned or any(stream.read(aligned - end)):
                raise ValueError("invalid arena gap or overlapping slices")
            end = offset + length
        if end != size:
            raise ValueError("unreferenced data at the end of the arena")
    return len(unique), size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("arena", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--index", type=Path, help="publish or verify the fixed-layout HRX runtime index")
    args = parser.parse_args()
    if args.command == "build" and args.bundle is None:
        parser.error("build requires --bundle")
    try:
        if args.command == "build":
            unique, size = build(args.bundle, args.reference, args.arena)
        else:
            unique, size = verify(args.arena, args.reference)
        if args.index is not None:
            manifest = json.loads((args.arena / "manifest.json").read_text())
            layers = sorted(manifest["layers"].items(), key=lambda item: item[1]["offset_bytes"])
            length = LAYOUT["input"] * LAYOUT["output"] // 8 * 9
            if any(entry["offset_bytes"] != i * length or entry["length_bytes"] != length
                   for i, (_, entry) in enumerate(layers)):
                raise ValueError("the runtime requires consecutive, unique Mamba input slices")
            index = f"olala-xdna2-mamba-shared-v1 {size}\n" + "".join(
                f'{layer} {entry["offset_bytes"]} {entry["length_bytes"]}\n' for layer, entry in layers
            )
            if args.index.exists():
                if args.index.read_text() != index:
                    raise ValueError("runtime index differs from the verified arena")
            else:
                # The static plan has already been checked. Create without overwriting an existing index.
                with args.index.open("x") as stream:
                    stream.write(index)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Weight arena: {error}\n")
    print(json.dumps({"unique_slices": unique, "bytes": size, "alignment": ALIGNMENT}))


if __name__ == "__main__":
    main()
