"""Install the experimental projection hook in the local OVH checkout."""

from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = root / ".work/llama.cpp/src/models/olala.cpp"
source = target.read_text()
joint = "auto * proj_joint = olala_xdna2::mamba_joint(ctx, layer.ssm_in, layer.ssm_in_dyn, cur, il);"
mixed_joint = ("auto * proj_joint = olala_layer_cpu ? "
               "olala_xdna2::mamba_joint(ctx, layer.ssm_in, layer.ssm_in_dyn, cur, il) : nullptr;")
for original, replacement in (
    ("routed = ggml_mul_mat(ctx0, model.layers[il].ffn_latent_up, routed);",
     "routed = olala_xdna2::latent_up(ctx0, model.layers[il].ffn_latent_up, routed, il);"),
    ("proj_static = ggml_mul_mat(ctx, layer.ssm_in, cur);",
     "proj_static = olala_xdna2::mamba_projection(ctx, layer.ssm_in, cur, il);"),
    ("ggml_tensor * proj_dyn = ggml_mul_mat(ctx, layer.ssm_in_dyn, cur);",
     "ggml_tensor * proj_dyn = olala_xdna2::mamba_projection(ctx, layer.ssm_in_dyn, cur, il);"),
):
    if (joint in source or mixed_joint in source) and "ssm_in" in original:
        continue
    if source.count(replacement) == 1:
        continue
    if source.count(original) != 1:
        raise SystemExit("unexpected OVH source revision")
    source = source.replace(original, replacement)
if joint not in source and mixed_joint not in source:
    source = source.replace(
        "ggml_tensor * proj_static = nullptr;",
        joint + "\n    ggml_tensor * proj_static = nullptr;",
        1,
    )
    source = source.replace(
        "proj_static = olala_xdna2::mamba_projection(ctx, layer.ssm_in, cur, il);",
        "proj_static = proj_joint ? ggml_view_2d(ctx, proj_joint, layer.ssm_in->ne[1], n_tokens,\n"
        "            layer.ssm_in->ne[1] * sizeof(float), 0) :\n"
        "            olala_xdna2::mamba_projection(ctx, layer.ssm_in, cur, il);",
        1,
    )
    source = source.replace(
        "ggml_tensor * proj_dyn = olala_xdna2::mamba_projection(ctx, layer.ssm_in_dyn, cur, il);",
        "ggml_tensor * proj_dyn = proj_joint ? ggml_view_2d(ctx, proj_joint, layer.ssm_in_dyn->ne[1], n_tokens,\n"
        "        layer.ssm_in_dyn->ne[1] * sizeof(float), layer.ssm_in->ne[1] * n_tokens * sizeof(float)) :\n"
        "        olala_xdna2::mamba_projection(ctx, layer.ssm_in_dyn, cur, il);",
        1,
    )
source = source.replace(joint, mixed_joint, 1)
if not source.startswith('#include "projection_ipc.hpp"\n'):
    source = '#include "projection_ipc.hpp"\n' + source
if "olala_xdna2::decode_state(" not in source:
    def replace_one(old, new):
        global source
        if source.count(old) != 1:
            raise SystemExit(f"unexpected OVH recurrence source near {old[:70]}")
        source = source.replace(old, new, 1)

    replace_one(
        "const ggml_tensor * w_in = nullptr;\n    const ggml_tensor * w_wo = nullptr;",
        "const ggml_tensor * w_in = nullptr;\n    const ggml_tensor * w_wo = nullptr;\n    int native_decode_layer = -1;",
    )
    replace_one(
        "const int64_t L    = pdyn->ne[1];",
        """const int64_t L    = pdyn->ne[1];
    const bool native_decode = ud->native_decode_layer >= 0;
    if (native_decode) {
        if (ith != 0) {
            return;
        }
        nth = 1;
    }
    static thread_local olala_xdna2::DecodeHead native_heads[48];""",
    )
    replace_one(
        "            olala_step_v2_dispatch(st, K_st, V_st, kpv, qpv, vpv, zpv,",
        """            if (native_decode) {
                GGML_ASSERT(TB == 1 && S == 1 && inplace && H == 48 && R == 4 && D_qk == 128 && D_v == 64);
                auto & head = native_heads[h];
                head.state = st;
                head.previous_key = K_st;
                head.previous_value = V_st;
                head.output = ypv[0];
                head.alpha = alpha_g[0];
                head.beta = beta_g[0];
                head.gamma = gamma_g[0];
                std::memcpy(head.key, kpv[0], sizeof(head.key));
                std::memcpy(head.query, qpv[0], sizeof(head.query));
                std::memcpy(head.value, vpv[0], sizeof(head.value));
                std::memcpy(head.output_weight, zpv[0], sizeof(head.output_weight));
                continue;
            }
            olala_step_v2_dispatch(st, K_st, V_st, kpv, qpv, vpv, zpv,""",
    )
    replace_one(
        "        // Per-seq state writeback. Each unit writes only its own row slice;",
        """        if (native_decode) {
            const auto position = *static_cast<const int32_t *>(dst->src[5]->data);
            olala_xdna2::decode_state(ud->native_decode_layer, position, row_seq, native_heads);
        }

        // Per-seq state writeback. Each unit writes only its own row slice;""",
    )
    replace_one(
        "ggml_tensor * args[5] = { proj_dyn, proj_static, state_inplace ? rs_states : rs_view, state_dst, rs_ids };",
        """const bool native_decode = state_inplace && n_tokens == 1 && ubatch.n_seqs == 1 &&
            H_ssm == 48 && R == 4 && D_qk == 128 && D_v == 64 && il < olala_xdna2::decode_layers();
        ggml_tensor * args[6] = { proj_dyn, proj_static, state_inplace ? rs_states : rs_view,
                                 state_dst, rs_ids, native_decode ? gctx.build_inp_pos() : nullptr };""",
    )
    replace_one(
        "                           args, state_inplace ? 5 : 4,\n                           olala_mamba3_mimo_kernel,",
        "                           args, native_decode ? 6 : state_inplace ? 5 : 4,\n"
        "                           olala_mamba3_mimo_kernel,",
    )
    replace_one(
        "        ud->w_in = nullptr; ud->w_wo = nullptr;\n        y =",
        "        ud->w_in = nullptr; ud->w_wo = nullptr;\n"
        "        ud->native_decode_layer = native_decode ? il : -1;\n        y =",
    )
predicate = """const bool native_decode = state_inplace && n_tokens == 1 && ubatch.n_seqs == 1 &&
            H_ssm == 48 && R == 4 && D_qk == 128 && D_v == 64 && il < olala_xdna2::decode_layers();"""
old_branch = "    if (state_inplace && !cpu_custom_m && !mega_decode) {"
if old_branch in source:
    if source.count("        " + predicate + "\n") != 1 or source.count(old_branch) != 1:
        raise SystemExit("unexpected default OVH recurrence branch")
    source = source.replace("        " + predicate + "\n", "", 1)
    source = source.replace(old_branch,
        "    " + predicate + "\n    if (state_inplace && !cpu_custom_m && !mega_decode && !native_decode) {",
        1)
if source != target.read_text():
    target.write_text(source)
target.with_name("projection_ipc.hpp").write_bytes(
    (root / "src/projection_ipc.hpp").read_bytes()
)
target.with_name("decode_state_abi.hpp").write_bytes(
    (root / "src/decode_state_abi.hpp").read_bytes()
)
