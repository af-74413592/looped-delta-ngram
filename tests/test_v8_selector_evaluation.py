"""CPU probes for selector denominators, runtime observation and compact VAL."""
from pathlib import Path
import copy
import json
import sys
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3] / "looped-delta-ngram-master"
if not (REPO / "scripts").exists():
    REPO = HERE.parent
sys.path[:0] = [str(HERE), str(HERE.parent / "runtime"), str(REPO / "scripts"),
                str(REPO / "tests"), str(REPO / "src")]
import eval_v8_selector as evaluation
import v8_readout as v8
from test_v75_runtime import make_runner
from v6_rolling_gate_runtime import AppearanceSlot
from v7_curriculum_inputs import DATA_REVISION, VALIDATION_SCHEMA


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def minimal_world():
    question = {"id": "question", "question": "Where was A in 2001?", "answer": "red",
        "kind": "memory", "needs_recall": True, "recall": ["A red key."], "memory_role": "slot",
        "support_block_indices": [0], "support_event_ids": ["event0"], "focal_entity": "A",
        "query": {"entity": "A", "relation": "home", "time": 2001}, "fact_identity": "fact0"}
    return {"id": "world", "group_id": "group", "family": "controlled_relation_time",
        "split": "val", "variant": "base", "difficulty": 0,
        "blocks": ["A red key.", "A blue key.", "A green key."], "questions": [question],
        "metadata": {"evaluation_role": "checkpoint_selection", "focal_entity": "A"}}


def minimal_plan(world):
    question = world["questions"][0]
    item = {"id": "occurrence", "world_id": world["id"], "question_id": question["id"],
        "world_sha256": evaluation.canonical(world), "question_sha256": evaluation.canonical(question),
        "stratum": "controlled_relation_time/memory", **{k: world[k] for k in ("group_id", "family", "difficulty", "variant")}}
    plan = {"schema": VALIDATION_SCHEMA, "data_revision": DATA_REVISION, "split": "val", "seed": 17,
        "dataset_sha256": "fixture", "selection_uses_model_outputs": False, "items": [item],
        "strata": [item["stratum"]], "counts": {"occurrences": 1, "by_kind": {"memory": 1}}}
    return {**plan, "plan_sha256": evaluation.canonical(plan)}


def synthetic_observer():
    world = minimal_world()
    row, key = (0, 1), ("hello",)
    state = SimpleNamespace(row_keys={row: key}, appearance_slots={row: [SimpleNamespace(block_id=4), SimpleNamespace(block_id=5)]})
    index = {"final": {(row, key): {"run_write_block_ids": [1, 4, 5]}}}
    support = {"status": "verified", "reason": None, "required_support_sentences": 1,
        "multi_support_question": False, "by_key": {(row, key): {4}}}
    observer = evaluation.SelectorObserver(world, world["questions"][0], index, support, 2)
    return observer, state, row, key


def payload(state, row, key, *, selected=(1, 0, 2, 1), deltas=(-.2, 0., .4, -.1)):
    return {"position": torch.arange(len(selected)), "hits": torch.ones(len(selected), dtype=torch.bool),
        "two_slots": torch.ones(len(selected), dtype=torch.bool), "selected": torch.tensor(selected),
        "delta": torch.tensor(deltas), "traces": [{"row": row, "key": key} for _ in selected], "state": state}


def test_prompt_generation_content_and_margin_denominators_are_separate():
    observer, state, row, key = synthetic_observer()
    observer(payload(state, row, key))
    result = evaluation.summarize_observers([observer])
    generated = result["groups"]["generation/content"]["overall"]
    prompt = result["groups"]["prompt/content"]["overall"]
    assert generated["pick_accuracy"] == {"numerator": 1, "denominator": 2, "rate": .5}
    assert generated["high_margin_pick_accuracy"]["denominator"] == 2
    assert prompt["high_margin_pick_accuracy"]["denominator"] == 1
    assert prompt["mixed_when_support_in_slots"]["rate"] == .5
    assert result["groups"]["generation/content"]["by_question_type"]["year"]["by_target_slot"]["old"]["pick_accuracy"]["denominator"] == 2
    assert result["groups"]["generation/content"]["by_target_slot"]["new"]["pick_accuracy"]["denominator"] == 0
    assert result["groups"]["generation/content"]["by_target_slot"]["new"]["pick_accuracy"]["rate"] is None


def test_eviction_rebirth_ambiguity_and_missing_proof_are_not_conflated():
    observer, state, row, key = synthetic_observer()
    trace = {"row": row, "key": key}
    for relevant, expected in (({1}, ("support_evicted_from_slots", None)),
                               ({4, 5}, ("ambiguous_both_support_slots", None)),
                               ({0}, ("support_lost_before_current_lifetime", None)),
                               (set(), ("support_never_on_key", None))):
        observer.support["by_key"][(row, key)] = relevant
        assert evaluation.classify_support(trace, state, observer.index, observer.support) == expected
    observer.support["status"] = "unavailable"
    assert evaluation.classify_support(trace, state, observer.index, observer.support) == ("support_unknown", None)


def test_streaming_additive_counts_equal_union_without_trace_storage():
    left, state, row, key = synthetic_observer()
    right, _, _, _ = synthetic_observer()
    left(payload(state, row, key)); right(payload(state, row, key))
    combined = evaluation.summarize_observers([left, right])
    assert combined["groups"]["generation/content"]["overall"]["pick_accuracy"]["denominator"] == 4
    assert not any(name in vars(left) for name in ("traces", "positions", "state", "tensors"))
    assert all(isinstance(counts, evaluation.Counts) for counts in left.buckets.values())
    invalid = payload(state, row, key)
    invalid["position"][0] = 100
    with pytest.raises(RuntimeError, match="complete ordered"):
        left(invalid)


def test_babi_support_sentence_spans_do_not_label_whole_containing_block():
    runner = make_runner(arm="R")
    try:
        world = {"id": "babi", "family": "babi_qa1", "blocks": ["A red key.\nB blue box."], "questions": []}
        question = {"kind": "memory", "support_block_indices": [0], "support_sentence_indices": [0],
            "recall": ["A red key."], "babi_fact_proof": {"prefix_replay_verified": True, "support_only_replay_verified": True}}
        layout = evaluation.source_layout(runner, world)
        support = evaluation.support_provenance(runner, world, question, layout)
        assert support["status"] == "verified" and support["required_support_sentences"] == 1
        keys = {key for _, key in support["by_key"]}
        assert ("a",) in keys and ("b",) not in keys
        question["support_sentence_indices"] = [1]
        assert evaluation.support_provenance(runner, world, question, layout)["status"] == "unavailable"
        question["support_sentence_indices"] = [0, 1]
        question["recall"] = ["A red key.", "B blue box."]
        assert evaluation.support_provenance(runner, world, question, layout)["multi_support_question"] is True
    finally:
        runner.close()


def test_control_observation_preserves_exact_generation_and_restores_on_failure():
    runner = make_runner(arm="R")
    try:
        world = minimal_world()
        state, layout, index = evaluation.write_with_provenance(runner, world)
        question = world["questions"][0]
        prompt = runner.pilot.ids(runner.prompt_text(question["question"]))
        support = evaluation.support_provenance(runner, world, question, layout)
        observer = evaluation.SelectorObserver(world, question, index, support, len(prompt))
        with evaluation.suppress_legacy_trace(runner):
            expected = runner.generate_question(state, question["question"], limit=4)
            with evaluation.observe_control_reads(runner, observer):
                actual = runner.generate_question(state, question["question"], limit=4)
        assert actual == expected
        assert observer.next_position == len(prompt) + len(actual["tokens"])
        assert "native" not in vars(runner) and "route" not in vars(runner.writer.readout_gate)
        def broken(_):
            raise RuntimeError("observer failure")
        with pytest.raises(RuntimeError, match="observer failure"):
            with evaluation.observe_control_reads(runner, broken):
                runner.generate_question(state, question["question"], limit=4)
        assert "native" not in vars(runner) and "route" not in vars(runner.writer.readout_gate)
        assert not runner.pilot.base.model.layers[1]._forward_pre_hooks
    finally:
        runner.close()


@pytest.mark.parametrize("mode", ["control", "v8"])
def test_real_tiny_qwen_terminal_val_compact_scores_and_year_replay(tmp_path, mode):
    runner = make_runner(arm="R")
    try:
        if mode == "v8":
            v8.attach_v8(runner)
            with torch.no_grad():
                runner.writer.readout_gate.e_old.fill_(.1)
                runner.writer.readout_gate.e_new.fill_(-.1)
        world = minimal_world()
        plan = minimal_plan(world)
        before = evaluation.parameter_snapshot(runner)
        metadata = {"dataset_sha256": "fixture", "readout_arm": "R", "fork_mode": mode,
                    "max_new_tokens": 64, "writer_sha256": before["writer"]}
        out = tmp_path / mode
        summary = evaluation.evaluate_selector_plan(runner, [world], plan, out, metadata)
        assert before == evaluation.parameter_snapshot(runner)
        assert summary["scoring"]["groups"]["memory"]["total"] == 1
        assert summary["year_age_zero"]["questions"] == int(mode == "v8")
        raw = (out / "outputs.jsonl").read_bytes()
        assert len(raw) <= evaluation.RECORD_CAP
        assert b'"read_trace"' not in raw and b'"v7_diagnostics"' not in raw
        assert summary["storage"]["outputs_bytes"] == len(raw)
        row = json.loads(raw)
        assert row["generation"]["read_positions"] == row["generation"]["prompt_tokens"] + len(row["generation"]["tokens"])
        if mode == "v8":
            assert row["selector"]["coverage"] == row["year_age_zero_same_path"]["coverage"]
            assert runner._v8_qa_context is None and runner.v8_read_observer is None
        with pytest.raises(FileExistsError):
            evaluation.evaluate_selector_plan(runner, [world], plan, out, metadata)
    finally:
        runner.close()


def test_zero_age_restores_exact_parameters_on_exception():
    runner = make_runner(arm="R")
    try:
        v8.attach_v8(runner)
        with torch.no_grad():
            runner.writer.readout_gate.e_old.fill_(.42)
        before = evaluation.parameter_snapshot(runner)
        with pytest.raises(RuntimeError):
            with evaluation.zero_ages(runner):
                assert not torch.count_nonzero(runner.writer.readout_gate.e_old)
                raise RuntimeError("ablation failure")
        assert before == evaluation.parameter_snapshot(runner)
    finally:
        runner.close()


def test_frozen_drift_uses_new_selector_and_separate_empty_filled_prefixes():
    runner = make_runner(arm="R")
    try:
        world = minimal_world()
        state = runner.write_world(world).detach()
        import eval_v5_natural_drift as original
        ids = runner.pilot.ids("A red key.")
        expected = original.evaluate_segment(runner, state, ids, 0)
        actual = evaluation.evaluate_drift_segment(runner, state, ids, 0)
        assert actual == expected
        v8.attach_v8(runner)
        gate = runner.writer.readout_gate
        original_read = gate.read_forward
        prefixes, scopes = [], []
        def observed(*args, **kwargs):
            prefixes.append(kwargs.get("prefix")); scopes.append(runner._v8_qa_context)
            return original_read(*args, **kwargs)
        gate.read_forward = observed
        try:
            actual = evaluation.evaluate_drift_segment(runner, state, ids, 0)
        finally:
            del gate.read_forward
        assert prefixes == [None, None] and scopes[0] is not scopes[1]
        assert runner._v8_qa_context is None
        assert actual["empty_hidden_exact"] and actual["tokens"] == len(ids)
    finally:
        runner.close()


def test_invalid_plan_and_incomplete_terminal_fail_before_any_model_work(tmp_path):
    runner = make_runner(arm="R")
    try:
        world = minimal_world()
        plan = minimal_plan(world)
        plan["items"][0]["question_sha256"] = "changed"
        with pytest.raises(ValueError):
            evaluation.evaluate_selector_plan(runner, [world], plan, tmp_path / "bad", {"dataset_sha256": "fixture"})
        assert not (tmp_path / "bad").exists()
        with pytest.raises(ValueError, match="prepared fork contract"):
            evaluation.evaluate_fork_terminal(runner, [world], plan, tmp_path / "terminal", {"fork_updates": 0})
        with pytest.raises(ValueError, match="explicit frozen"):
            evaluation.prepare_drift_inputs([world], {"dataset_sha256": "fixture"})
    finally:
        runner.close()


def test_compact_generation_rejects_protocol_conflicts_and_discards_large_trace():
    generated = {"text": "x", "tokens": [1], "completed": False, "prompt_tokens": 2,
        "provided_action_prefix": "", "vocabulary_mask": False, "memory_readonly": True,
        "read_trace": ["large"]*100000, "v7_diagnostics": {"private": "not exported"}}
    compact = evaluation.compact_generation(generated, 2)
    assert "read_trace" not in compact and "v7_diagnostics" not in compact
    generated["vocabulary_mask"] = True
    with pytest.raises(ValueError, match="protocol"):
        evaluation.compact_generation(generated, 2)


def prepared_terminal_metadata(available=48322):
    actual = min(12288, available)
    contract = {"schema": "v8_final_r_fork_v3", "fork_mode": "v8",
        "requested_updates": 12288, "updates": actual, "parent_step": 48322,
        "shortfall_updates": 12288 - actual,
        "final_stage": {"index": 0, "name": "continuous_qa_raw", "available_updates": available,
            "original_first_step": 48322 - available + 1, "original_last_step": 48322},
        "tail_slice": [48322 - actual, 48322], "new_global_step_range": [48323, 48322 + actual]}
    return {"fork_contract": contract, "fork_contract_sha256": evaluation.canonical(contract),
        "fork_updates": actual, "fork_expected_updates": actual, "step": 48322 + actual,
        "fork_mode": "v8", "fork_requested_updates": 12288,
        "fork_final_stage_available_updates": available, "fork_shortfall_updates": 12288 - actual}


@pytest.mark.parametrize("available", [48322, 5000])
def test_terminal_uses_complete_prepared_tail_and_evaluates_once(tmp_path, monkeypatch, available):
    metadata = prepared_terminal_metadata(available)
    questions = [{"id": str(index), "kind": kind}
                 for index, kind in enumerate(["memory"] * 208 + ["absent"] * 56 + ["common"] * 56)]
    worlds = [{"id": "world", "questions": questions}]
    plan = {"items": [{"world_id": "world", "question_id": q["id"]} for q in questions]}
    runner = SimpleNamespace(writer=torch.nn.Linear(1, 1))
    calls = []

    def validation(*args):
        calls.append("val320")
        assert not runner.writer.training
        return {"status": "complete"}

    def drift(*args):
        calls.append("drift")
        return {"status": "complete"}

    monkeypatch.setattr(evaluation, "prepare_drift_inputs", lambda *args: object())
    monkeypatch.setattr(evaluation, "evaluate_selector_plan", validation)
    monkeypatch.setattr(evaluation, "evaluate_frozen_drift", drift)
    out = tmp_path / "terminal"
    result = evaluation.evaluate_fork_terminal(runner, worlds, plan, out, metadata)
    assert result["validation_calls"] == 1 and calls == ["val320", "drift"]
    assert result["update_contract"]["updates"] == min(12288, available)
    assert result["update_contract"]["shortfall_updates"] == max(0, 12288 - available)
    assert runner.writer.training
    with pytest.raises(FileExistsError, match="already been started"):
        evaluation.evaluate_fork_terminal(runner, worlds, plan, out, metadata)
    assert calls == ["val320", "drift"]


@pytest.mark.parametrize("case", ["missing_contract", "wrong_digest", "incomplete_cursor",
    "arbitrary_expected", "forged_short_tail", "old_requested_length", "cross_stage_tail",
    "false_shortfall", "boolean_count", "wrong_fork_mode"])
def test_terminal_rejects_unbound_or_incomplete_tail_before_model_work(tmp_path, case):
    metadata = prepared_terminal_metadata()
    contract = metadata["fork_contract"]
    if case == "missing_contract":
        del metadata["fork_contract"]
    elif case == "wrong_digest":
        metadata["fork_contract_sha256"] = "0" * 64
    elif case == "incomplete_cursor":
        metadata["fork_updates"] = 4096
    elif case == "arbitrary_expected":
        metadata["fork_expected_updates"] = 4096
    elif case == "forged_short_tail":
        contract.update(updates=4096, shortfall_updates=8192,
                        tail_slice=[44226, 48322], new_global_step_range=[48323, 52418])
        metadata.update(fork_updates=4096, fork_expected_updates=4096, step=52418)
    elif case == "old_requested_length":
        contract["requested_updates"] = 4096
    elif case == "cross_stage_tail":
        contract["final_stage"].update(available_updates=4096, original_first_step=44227)
    elif case == "false_shortfall":
        metadata["fork_shortfall_updates"] = 1
    elif case == "boolean_count":
        metadata["fork_expected_updates"] = True
    elif case == "wrong_fork_mode":
        metadata["fork_mode"] = "control"
    if case not in ("missing_contract", "wrong_digest"):
        metadata["fork_contract_sha256"] = evaluation.canonical(contract)
    out = tmp_path / "terminal"
    # A bare object has no model attributes: guards must fail before touching it.
    with pytest.raises(ValueError):
        evaluation.evaluate_fork_terminal(object(), [], {"items": [{}] * 320}, out, metadata)
    assert not out.exists()
