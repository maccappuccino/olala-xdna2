"""Export the fixed IRON programs consumed by the native HRX plugin."""

import argparse
from pathlib import Path

from iron.common import Precision
from iron.operators import GEMM, GEMV


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mamba-medium-only", action="store_true",
                    help="emit only the fused Mamba program using block floating-point inputs")
parser.add_argument("directory", type=Path)
args = parser.parse_args()
args.directory.mkdir(parents=True, exist_ok=True)
for name, inputs, outputs, batches in (
    ("latent", 384, 1536, (1, 128, 512)),
    ("mamba-static", 1536, 6400, (128, 512)),
    ("mamba-dynamic", 1536, 1152, (128, 512)),
    ("mamba-fused", 1536, 7680, (128, 256, 512)),
):
    if args.mamba_medium_only and name != "mamba-fused":
        continue
    for tokens in batches:
        if tokens == 1:
            op = GEMV(M=outputs, K=inputs, num_aie_columns=8)
        else:
            precision = Precision.MEDIUM if args.mamba_medium_only else Precision.HIGHEST
            op = GEMM(M=tokens, K=inputs, N=outputs, b_col_maj=True, precision=precision,
                      accumulate_f32=args.mamba_medium_only)
        artifacts = op.compile()
        if artifacts.full_elf or artifacts.insts is None or len(artifacts.designs) != 1:
            raise RuntimeError("expected a single static IRON program")
        artifact = args.directory / f"{name}-{tokens}"
        artifact.with_suffix(".xclbin").write_bytes(artifacts.image.read_bytes())
        artifact.with_suffix(".txn").write_bytes(artifacts.insts.read_bytes())
