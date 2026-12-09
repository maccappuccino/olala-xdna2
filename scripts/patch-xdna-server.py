"""Install the opt-in phase scheduler in the isolated BF16 server checkout."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if sys.argv[1:] == ["--flm-chunks"]:
    path = ROOT / ".work/bf16-boundary/llama.cpp/tools/server/server-context.cpp"
    initial = path.read_text()
    source = initial
    flag = "OLALA_XDNA2_SERVER_FLM_256"
    if flag not in source:
        original = "                    limit = 128;"
        if source.count(original) != 1:
            raise RuntimeError("The isolated server must already contain the experimental phase scheduler")
        source = source.replace(original, f'                    limit = std::getenv("{flag}") ? 256 : 128;')
    small_flag = "OLALA_XDNA2_SERVER_FLM_64"
    if small_flag not in source:
        original = f'                    limit = std::getenv("{flag}") ? 256 : 128;'
        if source.count(original) != 1:
            raise RuntimeError("Unexpected adaptive prefill limit")
        source = source.replace(original, f'''                    limit = std::getenv("{small_flag}") ? 64 :
                        (std::getenv("{flag}") ? 256 : 128);''')
    if "OLALA_XDNA2 phase_call=" not in source:
        original = "                bool ok = decode(n_batch, off);"
        if source.count(original) != 1:
            raise RuntimeError("Unexpected isolated server decode loop")
        source = source.replace(original, """                const bool trace_calls = std::getenv("OLALA_XDNA2_SERVER_TRACE") != nullptr;
                const int64_t call_start = trace_calls ? ggml_time_us() : 0;
                bool ok = decode(n_batch, off);
                if (trace_calls && ok) {
                    int32_t prompt_tokens = 0;
                    for (int32_t i = off; i < off + n_tokens; ++i) {
                        prompt_tokens += !batch.tokens[i].output;
                    }
                    const char * phase = off < olala_decode_prefix ? "generation" :
                        prompt_tokens > 0 ? "prefill" : "output_only";
                    SRV_INF("OLALA_XDNA2 phase_call=%s tokens=%d us=%lld\\n",
                        phase, n_tokens, (long long) (ggml_time_us() - call_start));
                }""", 1)
    if "OLALA_XDNA2_SERVER_DECODE_THREADS" not in source:
        original = "                bool ok = decode(n_batch, off);"
        if source.count(original) != 1:
            raise RuntimeError("Unexpected isolated server decode loop")
        source = source.replace(original, """                const char * decode_threads_arg = std::getenv("OLALA_XDNA2_SERVER_DECODE_THREADS");
                const int32_t decode_threads = decode_threads_arg ? std::atoi(decode_threads_arg) : 0;
                const int32_t normal_threads = llama_n_threads(ctx_tgt);
                const int32_t batch_threads = llama_n_threads_batch(ctx_tgt);
                const bool change_threads = off < olala_decode_prefix &&
                    decode_threads > 0 && decode_threads < normal_threads && decode_threads <= batch_threads;
                if (change_threads) {
                    llama_set_n_threads(ctx_tgt, decode_threads, decode_threads);
                }
                struct restore_decode_threads {
                    llama_context * context;
                    int32_t normal;
                    int32_t batch;
                    ~restore_decode_threads() {
                        if (context) {
                            llama_set_n_threads(context, normal, batch);
                        }
                    }
                };
                const bool ok = [&] {
                    const restore_decode_threads restore{change_threads ? ctx_tgt : nullptr, normal_threads, batch_threads};
                    return decode(n_batch, off);
                }();""", 1)
    if source != initial:
        path.write_text(source)
    model_path = ROOT / ".work/bf16-boundary/llama.cpp/src/models/olala.cpp"
    model = model_path.read_text()
    if "olala_xdna2::mamba_output(" not in model:
        original = "        out = ggml_mul_mat(ctx, layer.wo, y_flat);"
        if model.count(original) != 1:
            raise RuntimeError("Unexpected Mamba mixer output in the isolated model")
        model = model.replace(original, """        out = olala_layer_cpu
            ? olala_xdna2::mamba_output(ctx, layer.wo, y_flat, il)
            : ggml_mul_mat(ctx, layer.wo, y_flat);""")
        model_path.write_text(model)
    model = model_path.read_text()
    if "post_mixer_%02d.bin" not in model:
        original = '        cb(cur, "post_mixer", il);'
        if model.count(original) != 1:
            raise RuntimeError("Unexpected shared expert input in the isolated model")
        model = model.replace(original, '''        if (std::getenv("OLALA_DUMP_SHARED_EXPERT") &&
            (il == 0 || il == 17 || il == 35)) {
            cur = olala_maybe_dump(ctx0, cur, "post_mixer_%02d.bin", il);
        }
        cb(cur, "post_mixer", il);''')
        model_path.write_text(model)
    if "olala_xdna2::submit_shared_expert(" not in model:
        original = "        ggml_tensor * moe_op = nullptr;"
        shared_output = "            if (olala_layer_cpu && !force_no_fused_moe) {\n                shared = ggml_mul_mat"
        if model.count(original) != 1 or model.count(shared_output) != 1:
            raise RuntimeError("Unexpected shared expert branch in the isolated model")
        model = model.replace(original, """        auto * shared_pending = (olala_layer_cpu && !lazy_experts && !use_moe_op)
            ? olala_xdna2::submit_shared_expert(ctx0, cur, model.layers[il].ffn_up_shexp,
                                              model.layers[il].ffn_down_shexp, il)
            : nullptr;
        if (shared_pending) {
            ggml_build_forward_expand(gf, shared_pending);
        }
        ggml_tensor * moe_op = nullptr;""")
        model = model.replace(shared_output, """            if (shared_pending) {
                shared = olala_xdna2::collect_shared_expert(ctx0, shared_pending, routed);
            } else if (olala_layer_cpu && !force_no_fused_moe) {
                shared = ggml_mul_mat""")
        model_path.write_text(model)
    if "share_after_router" not in model:
        early = """        if (shared_pending) {
            ggml_build_forward_expand(gf, shared_pending);
        }
        ggml_tensor * moe_op = nullptr;"""
        routed = "                ggml_tensor * up = ggml_mul_mat_id(ctx0, model.layers[il].ffn_up_exps, lat3, sel);"
        if model.count(early) != 1 or model.count(routed) != 1:
            raise RuntimeError("Unexpected shared expert scheduling boundary")
        model = model.replace(early, """        const bool share_after_router = shared_pending && !force_no_fused_moe;
        if (shared_pending && !share_after_router) {
            ggml_build_forward_expand(gf, shared_pending);
        }
        ggml_tensor * moe_op = nullptr;""")
        model = model.replace(routed, """                if (share_after_router) {
                    ggml_build_forward_expand(gf, lat3);
                    ggml_build_forward_expand(gf, sel);
                    ggml_build_forward_expand(gf, w_sel);
                    ggml_build_forward_expand(gf, shared_pending);
                }
""" + routed)
        model_path.write_text(model)
    if "const bool joint_rows =" not in model:
        layout = (
            ("!std::getenv(\"OLALA_DUMP_DIR\") && std::getenv(\"OLALA_XDNA2_EXPERIMENTAL_MAMBA_BF16_BOUNDARY\");",
             """!std::getenv("OLALA_DUMP_DIR") && std::getenv("OLALA_XDNA2_EXPERIMENTAL_MAMBA_BF16_BOUNDARY") &&
        (!olala_xdna2::mamba_bf16_row_major() || (state_inplace && !olala_env_on("OLALA_CPU_CUSTOM_M")));"""),
            ("    ggml_tensor * proj_static = nullptr;\n    if (!mega_decode) {",
             """    const bool joint_rows = proj_joint && proj_joint->type == GGML_TYPE_BF16 &&
        olala_xdna2::mamba_bf16_row_major();
    ggml_tensor * proj_static = nullptr;
    if (!mega_decode) {"""),
            ("layer.ssm_in->ne[1] * projection_element_size, 0) :",
             "(joint_rows ? proj_joint->nb[1] : layer.ssm_in->ne[1] * projection_element_size), 0) :"),
            ("    if (!mega_decode) {\n        per = ggml_reshape_3d",
             "    if (!mega_decode && !joint_rows) {\n        per = ggml_reshape_3d"),
            ("        layer.ssm_in_dyn->ne[1] * projection_element_size,\n"
             "        layer.ssm_in->ne[1] * n_tokens * projection_element_size) :",
             "        joint_rows ? proj_joint->nb[1] : layer.ssm_in_dyn->ne[1] * projection_element_size,\n"
             "        layer.ssm_in->ne[1] * (joint_rows ? 1 : n_tokens) * projection_element_size) :"),
        )
        for before, after in layout:
            if model.count(before) != 1:
                raise RuntimeError("Unexpected Mamba graph layout")
            model = model.replace(before, after, 1)
        model_path.write_text(model)
    raise SystemExit(0)

path = ROOT / ".work/bf16-xdna/llama.cpp/tools/server/server-context.cpp"
source = path.read_text()
if "OLALA_XDNA2_SERVER scheduler v2" in source:
    raise SystemExit(0)
if "OLALA_XDNA2_SERVER scheduler v1" in source:
    source = source.replace("scheduler v1", "scheduler v2", 1)
    source = source.replace("std::clamp(limit + olala_decode_prefix, olala_decode_prefix, n_batch)",
                            "std::min(n_batch, limit + olala_decode_prefix)", 1)
    source = source.replace(r'prefill=%d\\n", olala_decode_prefix', r'prefill=%d\n", olala_decode_prefix', 1)
    path.write_text(source)
    raise SystemExit(0)

replacements = [
    ("#include <algorithm>", "#include <algorithm>\n#include <cstdlib>"),
    ("    std::vector<server_slot> slots;", """    std::vector<server_slot> slots;
    int32_t olala_decode_prefix = 0; // OLALA_XDNA2_SERVER scheduler v2"""),
    ("    void pre_decode() {\n", "    void pre_decode() {\n        olala_decode_prefix = 0;\n"),
    ("""            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            try {""", """            const int32_t phase_end = off < olala_decode_prefix ? olala_decode_prefix : batch.size();
            const int32_t n_tokens = std::min(n_batch, phase_end - off);
            try {"""),
    ("""        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch""", """        // Split newly sampled tokens from prompt work without moving the sequence state.
        // This is restricted to ordinary text completions in the experimental launcher.
        const char * policy_arg = std::getenv("OLALA_XDNA2_SERVER_POLICY");
        const std::string policy = policy_arg ? policy_arg : "";
        const bool olala_phase_batching =
            (policy == "throughput" || policy == "latency" || policy == "adaptive") &&
            !spec && !mctx && std::all_of(slots.begin(), slots.end(), [](const server_slot & slot) {
                return !slot.task || (slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                                       !slot.task->is_parent() && !slot.task->is_child());
            });
        if (olala_phase_batching) {
            olala_decode_prefix = batch.size();
            int32_t limit = n_batch;
            if (olala_decode_prefix > 0) {
                if (policy == "latency" || (policy == "adaptive" && generating.size() >= 2)) {
                    limit = 128;
                } else if (policy == "adaptive") {
                    limit = 256;
                }
            }
            n_batch = std::min(n_batch, limit + olala_decode_prefix);
        }

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch"""),
]

for before, after in replacements:
    if source.count(before) != 1:
        raise SystemExit("unexpected isolated llama-server source revision")
    source = source.replace(before, after, 1)

before = """                batch.render(off, n_tokens);
                bool ok = decode(n_batch, off);"""
after = """                batch.render(off, n_tokens);
                if (olala_decode_prefix > 0 && phase_end != olala_decode_prefix &&
                    off == olala_decode_prefix && std::getenv("OLALA_XDNA2_SERVER_TRACE")) {
                    SRV_INF("OLALA_XDNA2 phase decode=%d prefill=%d\\n", olala_decode_prefix, n_tokens);
                }
                bool ok = decode(n_batch, off);"""
if source.count(before) != 1:
    raise SystemExit("unexpected isolated llama-server batch renderer")
path.write_text(source.replace(before, after, 1))
