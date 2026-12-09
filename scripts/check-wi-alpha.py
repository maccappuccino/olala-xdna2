#!/usr/bin/env python3
"""Check the rebuilt Wi PDI and native BF16 reconstruction with the historical fixture."""
import argparse
from hashlib import sha256
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]
TXN_HASH = "4dbd6694d8e00229476a4e64aeefd61f3c120a927c7e00eca2410ca6bcd91061"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("consumer_library", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / ".work/native-int8-layer0")
    parser.add_argument("--capture", type=Path,
                        default=ROOT / ".work/results/flm-shared-expert/routes-m512/m_00_00_in.bin")
    args = parser.parse_args()
    args.olala_weights, args.olala_capture = args.weights, args.capture
    args.compare_fixed_output, args.fixed_shift, args.abba_calls = 16, 8, 1
    image, txn = args.reference / "final.xclbin", args.reference / "insts.bin"
    assert sha256(txn.read_bytes()).hexdigest() == TXN_HASH
    wi = runpy.run_path(str(ROOT / "scripts/mamba-int8-projection.py"))
    iron = wi["iron"]
    a, b, sa, sb, weights = wi["load_olala_operands"](args, 512, 1536, 7680, 8)
    activation = wi["pack"](a, sa, True, 128).reshape(2, 4, -1).transpose(1, 0, 2)
    same_image = {arm: (f"rebuild-{arm}", image, txn) for arm in (0, 16)}
    settings = dict(m=512, k=1536, n=7680, rows=4, cols=8, output_joins=1)
    with iron.set_current_device(wi["NPU2"]()):
        left = iron.tensor(wi["pack_k256_bands"](activation).ravel(), device="npu")
        right = iron.tensor(wi["pack_k256_bands"](weights).ravel(), device="npu")
        wi["compare_fixed_output"](args, settings, left, right, a, b, sa, sb, prebuilt_pair=same_image)


if __name__ == "__main__":
    main()
