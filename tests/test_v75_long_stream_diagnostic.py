"""Source-only planning and real tiny-backbone long-state continuation checks."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import v75_long_stream_diagnostic as diagnostic
from test_v6_runtime import CharacterTokenizer, question
from test_v75_runtime import make_runner
from train_v4_e01 import tensor_hash
from train_v5_curriculum import canonical


class PlanTokenizer(CharacterTokenizer):
    backend_tokenizer = SimpleNamespace(to_str=lambda: '{"fixture": "character IDs"}')
    special_tokens_map = {"eos_token": "<eos>"}
    chat_template = "tiny CPU fixture"


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def world(index, tokens):
    q = question()
    q.update(memory_role="retain", id=f"q{index}")
    return {"id": f"task{index}", "split": "val", "family": "controlled_relation_time",
        "blocks": [" " + chr(97 + index % 20) * (tokens - 1)], "questions": [q],
        "metadata": {"evaluation_role": "checkpoint_selection"}}


def plan():
    return diagnostic.build_plan([world(i, n * 128) for i, n in enumerate((128, 384, 512, 512))],
        PlanTokenizer(), split="val", evaluation_role="checkpoint_selection",
        early_tasks=1, latest_tasks=1)


def save_plan(tmp_path, value):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def micro_plan():
    # The public prepare/load path rejects <=1024 blocks. A short private-runner
    # fixture exercises actual source forwarding without pretending to be an 8B run.
    tasks = [{"world": world(i, 128), "world_sha256": canonical(world(i, 128)),
        "token_start": i * 128, "token_end": (i + 1) * 128, "complete_after_block": i + 1}
        for i in range(3)]
    return {"plan_sha256": "CPU-fixture-only", "tasks": tasks,
        "blocks": [PlanTokenizer().encode(t["world"]["blocks"][0]) for t in tasks],
        "query_schedule": diagnostic._query_schedule(tasks, [1, 3], 1, 1)}


def runner():
    value = make_runner()
    value.memory.budget = 10.0
    value.pilot.tokenizer = PlanTokenizer()
    return value


def test_plan_exact_source_ids_full_blocks_and_no_qa_tokens():
    result = plan()
    assert len(result["blocks"]) == 1536
    assert all(len(block) == 128 for block in result["blocks"])
    expected = [token for t in result["tasks"] for token in PlanTokenizer().encode(t["world"]["blocks"][0])]
    assert [token for block in result["blocks"] for token in block] == expected
    assert result["source_tokens_written"] == 1536 * 128
    assert result["source_tokens_omitted"] == 0
    assert result["tasks"][0]["complete_after_block"] == 128
    assert not result["protocol"]["selection_uses_results"]
    assert "not a clean forgetting rate" in result["protocol"]["interpretation"]
    assert result == plan()


def test_boundary_queries_only_completed_early_and_latest_tasks():
    result = plan()
    by_block = {entry["block"]: entry for entry in result["query_schedule"]}
    assert by_block[128]["queries"] == [{"task_index": 0, "question_id": "q0", "cohorts": ["early", "latest"]}]
    assert [q["task_index"] for q in by_block[1024]["queries"]] == [0, 2]
    assert [q["task_index"] for q in by_block[1536]["queries"]] == [0, 3]
    assert [entry["completed_tasks"] for entry in result["query_schedule"]] == [1, 2, 3, 4]


@pytest.mark.parametrize("boundaries", [[1, 1024], [1536, 128], [128, 128, 1536], [True, 1536]])
def test_invalid_or_nonlong_boundaries_rejected(boundaries):
    with pytest.raises(ValueError, match="strictly increasing"):
        diagnostic.build_plan([], PlanTokenizer(), split="val", evaluation_role="checkpoint_selection", boundaries=boundaries)


def test_insufficient_real_source_never_repeats_or_pads():
    with pytest.raises(ValueError, match="no repetition or padding"):
        diagnostic.build_plan([world(0, 1024 * 128 + 127)], PlanTokenizer(),
            split="val", evaluation_role="checkpoint_selection", boundaries=[1025])


def test_partial_final_task_is_not_queried_and_unwritten_tail_is_recorded():
    result = diagnostic.build_plan([world(0, 128), world(1, 2000 * 128 + 17)], PlanTokenizer(),
        split="val", evaluation_role="checkpoint_selection", boundaries=[1025])
    assert result["source_tokens_omitted"] == (2001 - 1025) * 128 + 17
    assert result["available_partial_tail_tokens"] == 17
    assert [q["task_index"] for q in result["query_schedule"][0]["queries"]] == [0]


def test_boundary_without_complete_task_rejected():
    with pytest.raises(ValueError, match="no completely written task"):
        diagnostic.build_plan([world(0, 1536 * 128)], PlanTokenizer(),
            split="val", evaluation_role="checkpoint_selection")


def test_file_order_partition_and_original_indices_preserved(tmp_path):
    worlds = [world(i, 512 * 128) for i in range(4)]
    worlds[0]["split"] = "train"
    worlds[0]["metadata"]["evaluation_role"] = "training"
    result = diagnostic.build_plan(worlds, PlanTokenizer(), split="val", evaluation_role="checkpoint_selection",
        boundaries=[512, 1536])
    assert [t["file_index"] for t in result["tasks"]] == [1, 2, 3]
    assert diagnostic.load_plan(save_plan(tmp_path, result)) == result
    diagnostic.verify_plan_tokenizer(result, PlanTokenizer())


def test_duplicate_task_or_question_rejected():
    first = world(0, 512 * 128)
    with pytest.raises(ValueError, match="task identities"):
        diagnostic.build_plan([first, first], PlanTokenizer(), split="val", evaluation_role="checkpoint_selection")
    first["questions"] *= 2
    with pytest.raises(ValueError, match="question identities"):
        diagnostic.build_plan([first], PlanTokenizer(), split="val", evaluation_role="checkpoint_selection")


def test_planning_stops_without_loading_unneeded_dataset_tail():
    def source():
        yield world(0, 128)
        yield world(1, 1535 * 128)
        pytest.fail("later dataset records should not be loaded")
    result = diagnostic.build_plan(source(), PlanTokenizer(), split="val", evaluation_role="checkpoint_selection")
    assert len(result["tasks"]) == 2
    assert "unscanned" in result["source_count_scope"]


def test_original_unlabelled_memory_questions_are_not_given_invented_roles():
    worlds = [world(0, 128), world(1, 1535 * 128)]
    for item in worlds:
        item["questions"][0].pop("memory_role")
    result = diagnostic.build_plan(worlds, PlanTokenizer(), split="val", evaluation_role="checkpoint_selection")
    assert all("memory_role" not in task["world"]["questions"][0] for task in result["tasks"])


def test_file_digest_reads_large_inputs_in_bounded_chunks(tmp_path, monkeypatch):
    path = tmp_path / "source.jsonl"
    path.write_bytes(b"source-only" * 200000)
    expected = diagnostic.hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(Path, "read_bytes", lambda *_: pytest.fail("large source cannot be materialized by hashing"))
    assert diagnostic.file_sha(path) == expected


@pytest.mark.parametrize("change", ["tokens", "future_query", "task_source"])
def test_resigned_semantic_plan_tampering_rejected(change):
    value = plan()
    if change == "tokens":
        value["blocks"][0][0] += 1
        value["stream_token_sha256"] = canonical([t for b in value["blocks"] for t in b])
    elif change == "future_query":
        value["query_schedule"][0]["queries"][0]["task_index"] = 3
    else:
        value["tasks"][0]["world"]["blocks"][0] = value["tasks"][0]["world"]["blocks"][0].replace("a", "b")
    value.pop("plan_sha256")
    value = diagnostic._seal(value)
    with pytest.raises(ValueError, match="source-only"):
        diagnostic.verify_plan_tokenizer(value, PlanTokenizer())


def test_checksum_and_tokenizer_mismatch_rejected(tmp_path):
    value = plan()
    value["blocks"][0][0] += 1
    with pytest.raises(ValueError, match="checksum"):
        diagnostic.load_plan(save_plan(tmp_path, value))
    changed = PlanTokenizer()
    changed.chat_template = "different"
    with pytest.raises(ValueError, match="checkpoint tokenizer"):
        diagnostic.verify_plan_tokenizer(plan(), changed)


def test_equivalent_fast_wrapper_class_names_do_not_change_tokenizer_identity():
    class RenamedFastWrapper(PlanTokenizer):
        pass
    assert diagnostic.tokenizer_receipt(RenamedFastWrapper()) == diagnostic.tokenizer_receipt(PlanTokenizer())
    diagnostic.verify_plan_tokenizer(plan(), RenamedFastWrapper())


@pytest.mark.parametrize("condition", [diagnostic.kappa.FIXED_CONDITION, diagnostic.kappa.KAPPA_CONDITION])
def test_real_tiny_backbone_state_continues_across_queries(condition, tmp_path, monkeypatch):
    value = runner()
    if condition == diagnostic.kappa.KAPPA_CONDITION:
        diagnostic.kappa.enable_kappa_diagnostic(value)
    calls, states = [], []
    original_empty, original_write = value.empty, value.write_encoded_block
    def empty():
        calls.append("empty")
        return original_empty()
    def write(state, *args, **kwargs):
        states.append(state.commits["D1"])
        return original_write(state, *args, **kwargs)
    monkeypatch.setattr(value, "empty", empty)
    monkeypatch.setattr(value, "write_encoded_block", write)
    monkeypatch.setattr(value, "write_world", lambda *_: pytest.fail("world reset must never run"))
    monkeypatch.setattr(value, "write_blocks", lambda *_: pytest.fail("block reset must never run"))
    # Preserve real native generation while limiting test work; production _query
    # still passes the frozen cap=256 and the public CLI cannot lower it.
    original_generate = value.generate_question
    monkeypatch.setattr(value, "generate_question", lambda state, text, limit:
        original_generate(state, text, limit=2))
    before = tensor_hash(value.writer.state_dict().items())
    try:
        result = diagnostic.run_condition(value, micro_plan(), tmp_path / condition, condition=condition, runtime={"fixture": "tiny CPU"})
        assert result["write_blocks"] == 3 and result["questions"] == 3
        assert calls == ["empty"] and states == [0, 1, 2]
        assert value.memory_encoder_calls == 2
        assert result["parameters_unchanged"] and result["gradients_unchanged"]
        assert tensor_hash(value.writer.state_dict().items()) == before
        rows = [json.loads(line) for line in (tmp_path / condition / "outputs.jsonl").read_text().splitlines()]
        assert all(row["generation"]["memory_readonly"] for row in rows)
        assert all("slot_retention_audit" not in row["reference"] for row in rows)
        assert [row["blocks_since_task_complete"] for row in rows] == [0, 2, 0]
        assert result["boundaries"][-1]["N_over_kappa"] == 3 / 1024
    finally:
        value.close()


def test_native_successor_projection_is_used_without_future_block_peek(monkeypatch):
    value = runner()
    import v7_runtime
    calls, original = [], v7_runtime.output_successors
    def output(pilot, ids):
        calls.append(tuple(ids))
        return original(pilot, ids)
    monkeypatch.setattr(v7_runtime, "output_successors", output)
    try:
        ids = PlanTokenizer().encode(world(0, 128)["blocks"][0])
        state = diagnostic.write_next_block(value, value.empty(), ids)
        state = diagnostic.write_next_block(value, state, ids)
        assert calls == [tuple(ids), tuple(ids)]
        assert state.commits["D1"] == 2
    finally:
        value.close()


def test_mutating_loss_is_detected_before_generation(tmp_path, monkeypatch):
    value = runner()
    original = value.question_loss
    def mutate(state, question):
        loss = original(state, question)
        state.commits["D1"] += 1
        return loss
    monkeypatch.setattr(value, "question_loss", mutate)
    monkeypatch.setattr(value, "generate_question", lambda *_args, **_kwargs: pytest.fail("must fail before generation"))
    try:
        with pytest.raises(RuntimeError, match="question loss mutated"):
            diagnostic.run_condition(value, micro_plan(), tmp_path / "mutation",
                condition=diagnostic.kappa.FIXED_CONDITION, runtime={})
        assert json.loads((tmp_path / "mutation" / "summary.json").read_text())["status"] == "failed"
    finally:
        value.close()


def test_incomplete_training_refused_before_runner_or_output(tmp_path, monkeypatch):
    path = save_plan(tmp_path, plan())
    def incomplete(*args):
        raise ValueError("matching complete training summary required")
    monkeypatch.setattr(diagnostic.kappa, "validate_training_complete", incomplete)
    monkeypatch.setattr(diagnostic.evaluation, "reconstruct_checkpoint", lambda *_a, **_k: pytest.fail("must not load a model"))
    out = tmp_path / "not-created"
    with pytest.raises(ValueError, match="complete training"):
        diagnostic.execute(path, "missing-config", "missing-checkpoint", "missing-summary", out)
    assert not out.exists()


def test_execution_pair_reconstructs_and_closes_each_runner_independently(tmp_path, monkeypatch):
    path = save_plan(tmp_path, plan())
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"write_mode": "fixed_bias_corrected_ema", "fixed_ema_alpha": .99,
        "next_token_feature": "first_input_then_output"}), encoding="utf-8")
    monkeypatch.setattr(diagnostic.kappa, "validate_training_complete", lambda *_: {"status": "complete"})
    reconstructed, executed, closed = [], [], []
    def reconstruct(*args, **kwargs):
        value = runner()
        reconstructed.append(value)
        close = value.close
        value.close = lambda: (closed.append(value), close())
        return value, {"checkpoint_sha256": "same"}
    def run(value, plan, out, *, condition, runtime):
        assert runtime["completed_curriculum_required"] is True
        assert runtime["training_completion"]["status"] == "complete"
        assert runtime["frequency_condition"] == condition
        executed.append((value, type(value.memory), condition))
        out.mkdir()
        result = {"write_blocks": 1536, "questions": 7}
        (out / "summary.json").write_text(json.dumps(result), encoding="utf-8")
        return result
    monkeypatch.setattr(diagnostic.evaluation, "reconstruct_checkpoint", reconstruct)
    monkeypatch.setattr(diagnostic, "run_condition", run)
    result = diagnostic.execute(path, config, "checkpoint", "summary", tmp_path / "pair", device="cpu")
    assert result["status"] == "complete"
    assert len(reconstructed) == 2 and reconstructed[0] is not reconstructed[1]
    assert closed == reconstructed
    assert executed[0][1] is diagnostic.kappa.V7Memory
    assert executed[1][1] is diagnostic.kappa.KappaDiagnosticMemory
    with pytest.raises(FileExistsError):
        diagnostic.execute(path, config, "checkpoint", "summary", tmp_path / "pair", device="cpu")


def test_prepare_cli_requires_local_tokenizer_and_never_loads_model(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostic.evaluation, "reconstruct_checkpoint", lambda *_a, **_k: pytest.fail("prepare cannot load model"))
    with pytest.raises(SystemExit):
        diagnostic.main(["prepare", "--dataset", "missing", "--split", "val", "--evaluation-role", "checkpoint_selection",
            "--tokenizer", "Qwen/remote-model", "--out", str(tmp_path / "out.json")])


def test_anchor_survival_reports_reexposure_and_does_not_claim_semantics():
    row, key = (0, 1), ("old",)
    state = SimpleNamespace(row_keys={row: key}, delta={row: torch.ones(4)})
    metrics = diagnostic._anchor_metrics(state, {row: (key, torch.zeros(4))}, {key: 4}, {key: 1})
    assert metrics["anchor_keys_reexposed_after_anchor"] == 1
    assert metrics["survivor_mean_l2_change"] == 2
    assert "not semantic retention" in metrics["interpretation"]
