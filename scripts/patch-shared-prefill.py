"""Install explicit partial-prefix sharing in the isolated FastFlowLM server."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
path = ROOT / ".work/bf16-boundary/llama.cpp/tools/server/server-context.cpp"
source = path.read_text()
if 'json_value(data, "olala_share_prefix", false)' not in source:
    edits = (
        (
            "                            if (slot.task->params.cache_prompt && !is_stateless_task) {",
            """                            // Completion children enter STARTED only after a live prefix copy.
                            if (slot.task->type == SERVER_TASK_TYPE_COMPLETION && slot.task->is_child()) {
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);
                            } else if (slot.task->params.cache_prompt && !is_stateless_task) {""",
        ),
        (
            """        rd.post_tasks(std::move(tasks));
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));""",
            """        if (json_value(data, "olala_share_prefix", false) &&
                type == SERVER_TASK_TYPE_COMPLETION && res_type == TASK_RESPONSE_TYPE_NONE &&
                !ctx_server.mctx && common_speculative_n_max(&params.speculative) == 0 && params.lora_adapters.empty() &&
                tasks.size() > 1 && tasks.size() <= static_cast<size_t>(params.n_parallel) &&
                std::all_of(tasks.begin(), tasks.end(), [&](const server_task & task) {
                    constexpr size_t minimum_shared = 128;
                    return task.id_slot == -1 && task.params.n_cmpl == 1 && task.params.lora.empty() &&
                           task.tokens.size() > minimum_shared &&
                           tasks.front().tokens.get_common_prefix(task.tokens) >= minimum_shared;
                })) {
            tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
        }
        rd.post_tasks(std::move(tasks));
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));""",
        ),
    )
    for before, after in edits:
        if source.count(before) != 1:
            raise RuntimeError("Unexpected isolated llama-server source revision")
        source = source.replace(before, after, 1)
    path.write_text(source)
