#!/usr/bin/env python3
"""Build the reference Wi INT8/INT16 PDI from source, without model or device access."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import shutil

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PDI = "61639c42b3a057f19baee1ecbdbda3d098aacc41adf8cf3e4c4f84b4ee133df0"
REFERENCE_TXN = "4dbd6694d8e00229476a4e64aeefd61f3c120a927c7e00eca2410ca6bcd91061"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    wi = runpy.run_path(str(ROOT / "scripts/mamba-int8-projection.py"))
    iron = wi["iron"]
    with iron.set_current_device(wi["NPU2"]()):
        image, txn = wi["projection"].specialize(
            m=512, k=1536, n=7680, rows=4, cols=8, replay_b=True, replay_a=True,
            panel_k=128, unroll_k=True, pair_m=False, dma_floor=False,
            wide_microtile=False, packet_output=False, epilogue_probe="wider",
            thin_output=False, early_release=True, cursor_k=True, init_panel=True,
            fixed_bits=16, fixed_shift=8, register_schedule="bounded4", residency="bands-cursor",
        ).compile()
    image, txn = Path(image), Path(txn)
    build = image.parent
    files = {"final.xclbin": image, "insts.bin": txn}
    for name in ("input_with_addresses.mlir", "aie.mlir", "main.pdi",
                 "mamba_int8_band_init2.o", "mamba_int8_band_update2.o", "mamba_int8_band_final2.o"):
        files[name] = build / name
    files.update({str(f.relative_to(build)): f for f in sorted((build / "cdo_main").glob("*.bin"))})
    if not any(name.startswith("cdo_main/") for name in files):
        raise RuntimeError("The compiler produced no CDOs")
    manifest = {}
    for name, source in files.items():
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != dest:
            shutil.copyfile(source, dest)
        manifest[name] = sha256(dest.read_bytes()).hexdigest()
    manifest["reference_pdi_match"] = manifest["main.pdi"] == REFERENCE_PDI
    manifest["reference_transaction_match"] = manifest["insts.bin"] == REFERENCE_TXN
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))
    if not manifest["reference_transaction_match"]:
        raise RuntimeError("Rebuilt transaction differs from the verified Wi reference")


if __name__ == "__main__":
    main()
