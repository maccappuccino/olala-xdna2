#!/usr/bin/env python3
"""Teach the experimental CPU in-place Mamba op to consume packed BF16."""
from pathlib import Path
import sys

root = Path(sys.argv[1]) / "ggml/src"


def patch(path, marker, start, replacements):
    source = path.read_text()
    if marker in source:
        return
    offset = source.index(start)
    prefix, source = source[:offset], source[offset:]
    for old, new in replacements:
        if old not in source:
            raise ValueError(f"{path}: missing {old!r}")
        source = source.replace(old, new, 1)
    path.write_text(prefix + source)


patch(root / "ggml.c", "const bool bf16_mamba_input", "struct ggml_tensor * ggml_mamba3_mimo_inplace(", [
    ("    for (int i = 0; i < 7; ++i) {\n        GGML_ASSERT(srcs[i]->type == GGML_TYPE_F32);",
     """    const bool bf16_mamba_input = pdyn->type == GGML_TYPE_BF16;
    GGML_ASSERT(pstat->type == pdyn->type);
    GGML_ASSERT(!bf16_mamba_input || (pdyn->ne[0] == 1056 && pstat->ne[0] == 6288));
    for (int i = bf16_mamba_input ? 2 : 0; i < 7; ++i) {
        GGML_ASSERT(srcs[i]->type == GGML_TYPE_F32);"""),
])

patch(root / "ggml-cpu/ops.cpp", "const bool bf16_mamba_input",
      "static void ggml_compute_forward_mamba3_mimo_f32(", [
    ("    // head-independent per-token prep:",
     """    const bool bf16_mamba_input = pdyn->type == GGML_TYPE_BF16;
    const auto static_element_size = ggml_element_size(pstat);
    const int64_t head_width = 2*D_v + 3;
    auto static_row = [&](int64_t tok, int64_t h) {
        return static_cast<const char *>(pstat->data) + tok*pstat->nb[1] + h*head_width*static_element_size;
    };

    // head-independent per-token prep:"""),
    ("        const float * pd = (const float *) ((const char *) pdyn->data + tok*pdyn->nb[1]);",
     """        alignas(64) float dynamic_row[1056];
        const char * row = static_cast<const char *>(pdyn->data) + tok*pdyn->nb[1];
        if (bf16_mamba_input) {
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(row), dynamic_row, pdyn->ne[0]);
        }
        const float * pd = bf16_mamba_input ? dynamic_row : reinterpret_cast<const float *>(row);"""),
    ("        const float * ps = (const float *) ((const char *) pstat->data + tok*pstat->nb[1]) + h*(2*D_v + 3);\n"
     "        dt = m3_softplus(ps[2*D_v + 0] + misc_d[h]);\n"
     "        const float a = fminf(-m3_softplus(ps[2*D_v + 1]), -a_floor);\n"
     "        alpha = expf(a*dt);\n"
     "        trap  = 1.0f/(1.0f + expf(-ps[2*D_v + 2]));",
     """        const auto * row = static_row(tok, h);
        auto scalar = [&](int64_t offset) {
            return bf16_mamba_input ? ggml_bf16_to_fp32(reinterpret_cast<const ggml_bf16_t *>(row)[offset])
                                   : reinterpret_cast<const float *>(row)[offset];
        };
        dt = m3_softplus(scalar(2*D_v) + misc_d[h]);
        const float a = fminf(-m3_softplus(scalar(2*D_v + 1)), -a_floor);
        alpha = expf(a*dt);
        trap = 1.0f/(1.0f + expf(-scalar(2*D_v + 2)));"""),
    ("        const float * ps     = (const float *) ((const char *) pstat->data + tok*pstat->nb[1]) + h*(2*D_v + 3);",
     """        alignas(64) float head_row[128];
        const auto * row = static_row(tok, h);
        if (bf16_mamba_input) {
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(row), head_row, 2*D_v);
        }
        const float * ps = bf16_mamba_input ? head_row : reinterpret_cast<const float *>(row);"""),
    ("const char * pn = (const char *) pstat->data + (tok + 2)*pstat->nb[1] + h*(2*D_v + 3)*sizeof(float);\n"
     "                        for (size_t off = 0; off < (2*D_v + 3)*sizeof(float); off += 64)",
     "const char * pn = static_row(tok + 2, h);\n"
     "                        for (size_t off = 0; off < head_width*static_element_size; off += 64)"),
    ("    switch (dst->src[0]->type) {\n        case GGML_TYPE_F32:",
     "    switch (dst->src[0]->type) {\n        case GGML_TYPE_BF16:\n        case GGML_TYPE_F32:"),
])

patch(root / "ggml-cpu/ggml-cpu.c", "GGML_OP_PROFILE_SKIP",
      "static thread_ret_t ggml_graph_compute_thread(void * data) {", [
    ("    const bool prof = g_ggml_prof.enabled == 1 && state->ith == 0;",
     """    static _Thread_local int64_t profile_graphs_seen;
    const bool profile_main_thread = g_ggml_prof.enabled == 1 && state->ith == 0;
    const char * skip = profile_main_thread ? getenv("GGML_OP_PROFILE_SKIP") : NULL;
    const int64_t skip_graphs = skip ? strtoll(skip, NULL, 10) : 0;
    const bool prof = profile_main_thread && profile_graphs_seen++ >= skip_graphs;"""),
])
