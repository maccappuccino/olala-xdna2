"""Compile isolated FastFlowLM layouts for a 128-token prefill."""

from contextlib import contextmanager
from unittest.mock import patch

from iron.operators.flm.gemm import design, op


@contextmanager
def short_projection_layout(rows):
    # Keep physical column discovery and tile memory limits from the SDK.
    # A separate image key prevents reusing the default four-row design.
    if rows not in (2, 4):
        raise ValueError("the 128-token layouts use two or four compute rows")
    tile_m = 128 // rows
    config_name = op.ProjectionGEMM.config_name.fget
    design_key = op.ProjectionGEMM.design_key

    def short_key(instance):
        operator, parameters = design_key(instance)
        return operator, parameters + (("olala_short_shape", (rows, tile_m)),)

    with (
        patch.object(op, "compute_rows", return_value=rows),
        patch.object(op, "M_TILE", tile_m),
        patch.object(op.ProjectionGEMM, "_b_slots", property(lambda _: 3)),
        patch.object(design, "M_TILE", tile_m),
        patch.object(op.ProjectionGEMM, "design_key", short_key),
        patch.object(op.ProjectionGEMM, "config_name",
                     property(lambda instance: f"{config_name(instance)}_olala_r{rows}_m{tile_m}")),
    ):
        yield
