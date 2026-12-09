#!/usr/bin/env python3
"""Add the opt-in BF16 projection boundary to the experimental Olala fork."""
import sys
from pathlib import Path

path = Path(sys.argv[1]) / "src/models/olala.cpp"
source = path.read_text()
flag = "OLALA_XDNA2_EXPERIMENTAL_MAMBA_BF16_BOUNDARY"
if flag in source:
    sys.exit(0)


def replace_once(old, new):
    global source
    if source.count(old) != 1:
        raise ValueError(f"Unexpected Olala source around {old!r}")
    source = source.replace(old, new, 1)


replace_once(
    "    // Activations are fp32; weights come from the f32 packed cache.",
    """    const bool packed_projection = pdyn->type == GGML_TYPE_BF16;
    GGML_ASSERT(pstat->type == pdyn->type);
    GGML_ASSERT(!packed_projection || (pdyn->ne[0] == 1056 && per_head == 131));
    alignas(64) float dynamic_row[1056];
    alignas(64) float head_row[131];""",
)
replace_once(
    "            const float * ang_t = pdyn_d + t * pdyn_s1 + 2 * R * D_qk;",
    """            if (packed_projection) {
                ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t *>(pdyn->data) + t * pdyn_s1,
                                    dynamic_row, pdyn_s1);
            }
            const float * dynamic = packed_projection ? dynamic_row : pdyn_d + t * pdyn_s1;
            const float * ang_t = dynamic + 2 * R * D_qk;""",
)
replace_once(
    "            const float * bc_t = pdyn_d + t * pdyn_s1;",
    "            const float * bc_t = dynamic;",
)
replace_once(
    "                const float * ph    = pstat_d + t * pstat_s1 + h * per_head;",
    """                const auto offset = t * pstat_s1 + h * per_head;
                if (packed_projection) {
                    ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t *>(pstat->data) + offset,
                                        head_row, per_head);
                }
                const float * ph = packed_projection ? head_row : pstat_d + offset;""",
)
replace_once(
    "    auto * proj_joint = olala_layer_cpu ? olala_xdna2::mamba_joint(ctx, layer.ssm_in, layer.ssm_in_dyn, cur, il) : nullptr;",
    f"""    const bool bf16_boundary = !expanded_path && !fused_op && !mega_decode &&
        !std::getenv("OLALA_DUMP_DIR") && std::getenv("{flag}");
    auto * proj_joint = olala_layer_cpu
        ? olala_xdna2::mamba_joint(ctx, layer.ssm_in, layer.ssm_in_dyn, cur, il, bf16_boundary)
        : nullptr;
    const auto projection_element_size = proj_joint ? ggml_element_size(proj_joint) : sizeof(float);""",
)
replace_once(
    "layer.ssm_in->ne[1] * sizeof(float), 0) :",
    "layer.ssm_in->ne[1] * projection_element_size, 0) :",
)
replace_once(
    "layer.ssm_in_dyn->ne[1] * sizeof(float), layer.ssm_in->ne[1] * n_tokens * sizeof(float)) :",
    "layer.ssm_in_dyn->ne[1] * projection_element_size,\n"
    "        layer.ssm_in->ne[1] * n_tokens * projection_element_size) :",
)
path.write_text(source)
