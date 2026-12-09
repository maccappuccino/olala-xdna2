"""Install the experimental M128 mixer hook in the isolated llama.cpp copy."""

import argparse
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "src/mamba_live_hook.hpp"
INCLUDE = '#include "projection_ipc.hpp"'
MARKER = '#include "mamba_live_hook.hpp"'
MIXER = "static ggml_tensor * build_olala_m_mixer_real("
BUDGET_NAMES = (
    ('        cb(y_mixer, "mixer_out", il);',
     '''        const bool budget_mixer = std::getenv("OLALA_XDNA2_EXPERIMENTAL_MAMBA_BUDGET") != nullptr;
        const char * mixer_name = hparams.is_recr(il) ? "budget_mixer_m" : "budget_mixer_v";
        cb(y_mixer, budget_mixer ? mixer_name : "mixer_out", il);'''),
    ('    const auto projection_element_size = proj_joint ?',
     '''    if (proj_joint && std::getenv("OLALA_XDNA2_EXPERIMENTAL_MAMBA_BUDGET")) {
        ggml_set_name(proj_joint, "budget_iron_wi");
    }
    const auto projection_element_size = proj_joint ?'''),
)
ANCHOR = """    // Decide the recurrence path up-front (also gates whether the static
"""
LEGACY_SNIPPET = """    // The local worker receives a complete recurrent snapshot. Other shapes
    // use GGML and see the same destination cache row after an M128 handoff.
    if (state_inplace && olala_layer_cpu && !olala_env_on("OLALA_CPU_CUSTOM_M") &&
        n_tokens == olala_mamba_live::tokens && ubatch.n_seqs == 1 &&
        ubatch.n_seq_tokens == olala_mamba_live::tokens &&
        H_ssm == 48 && D_v == 64 && D_qk == 128 && R == 4 && G == 1 && angles_d == 32 &&
        hparams.n_embd_s() == olala_mamba_live::state_count &&
        ssm_states_all->type == GGML_TYPE_F32 && cur->type == GGML_TYPE_F32 &&
        cur->ne[0] == olala_mamba_live::width && ggml_is_contiguous(cur) &&
        layer.ssm_in->type == GGML_TYPE_BF16 && layer.ssm_in_dyn->type == GGML_TYPE_BF16 &&
        layer.wo->type == GGML_TYPE_BF16 && olala_mamba_live::eligible_layer(il)) {
        const auto kv_head = mctx_recr->get_head();
        auto * state_dst = ggml_view_2d(ctx, ssm_states_all, hparams.n_embd_s(), 1,
                ssm_states_all->nb[1], kv_head * ssm_states_all->nb[1]);
        ggml_tensor * inputs[] = { cur, rs_states, rs_ids, state_dst, gctx.build_inp_pos() };
        auto * result = ggml_custom_4d(ctx, GGML_TYPE_F32, olala_mamba_live::width, n_tokens, 1, 1,
                inputs, 5, olala_mamba_live::evaluate, 1,
                reinterpret_cast<void *>(static_cast<std::uintptr_t>(il)));
        ggml_set_name(result, "m_live_mixer");
        return result;
    }

"""
LOCAL_WAIT_SNIPPET = LEGACY_SNIPPET.replace(
    "        auto * result = ggml_custom_4d(",
    "        const bool local_wait = olala_mamba_live::local_wait_enabled();\n"
    "        auto * result = ggml_custom_4d(",
).replace(
    "                inputs, 5, olala_mamba_live::evaluate, 1,",
    "                inputs, 5, local_wait ? olala_mamba_live::evaluate_local : olala_mamba_live::evaluate,\n"
    "                local_wait ? GGML_N_TASKS_MAX : 1,",
)
SNIPPET = LOCAL_WAIT_SNIPPET.replace(
    "n_tokens == olala_mamba_live::tokens && ubatch.n_seqs == 1 &&\n"
    "        ubatch.n_seq_tokens == olala_mamba_live::tokens &&",
    "olala_mamba_live::eligible_tokens(n_tokens) && ubatch.n_seqs == 1 &&\n"
    "        ubatch.n_seq_tokens == n_tokens &&",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    live_tree = ROOT / ".work/mamba-live"
    if not checkout.is_relative_to(live_tree) or checkout == live_tree:
        parser.error("use an isolated checkout below .work/mamba-live")
    model = (checkout / "src/models/olala.cpp").resolve()
    if not model.is_relative_to(checkout) or not model.is_file():
        parser.error("the isolated checkout must contain src/models/olala.cpp")
    source = model.read_text()
    if (MARKER in source) != any(snippet in source for snippet in (SNIPPET, LOCAL_WAIT_SNIPPET, LEGACY_SNIPPET)):
        raise ValueError(f"{model}: partial or stale experimental mixer patch")
    if MARKER not in source:
        if source.count(INCLUDE) != 1 or source.count(MIXER) != 1:
            raise ValueError(f"{model}: unsupported Olala model revision")
        before, mixer = source.split(MIXER, maxsplit=1)
        if mixer.count(ANCHOR) != 1:
            raise ValueError(f"{model}: could not uniquely locate the mixer input boundary")
        source = before.replace(INCLUDE, f"{INCLUDE}\n{MARKER}") + MIXER + mixer.replace(ANCHOR, SNIPPET + ANCHOR)
    elif LEGACY_SNIPPET in source:
        source = source.replace(LEGACY_SNIPPET, SNIPPET, 1)
    elif LOCAL_WAIT_SNIPPET in source:
        source = source.replace(LOCAL_WAIT_SNIPPET, SNIPPET, 1)
    for anchor, replacement in BUDGET_NAMES:
        if replacement not in source:
            if source.count(anchor) != 1:
                raise ValueError(f"{model}: expected one timing label anchor")
            source = source.replace(anchor, replacement)
    destination = model.with_name(HOOK.name)
    if destination.is_symlink():
        raise ValueError(f"{destination}: refusing a symlink target")
    shutil.copyfile(HOOK, destination)
    if source != model.read_text():
        model.write_text(source)
    print(model)


if __name__ == "__main__":
    main()
