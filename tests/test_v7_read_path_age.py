"""Shortest support-key paths, leak boundaries, and unchanged real gate calls."""
import copy
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from looped_delta_ngram.memory.v4 import TokenNormalizer
from test_v7_runtime import make_runner, set_constant_writer
from test_v7_slot_retention_trace import WordTokenizer, capture_world, world
from v7_read_path_age import (SCHEMA, ReadPathObserver, digest, fixed_potential_audit,
    observed_path_audit, source_index)
from v7_slot_retention_trace import audit_question
from v7_runtime import state_fingerprint
from v7_readout import summarize_forgetting_curve


@pytest.fixture
def runner():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    value = make_runner("R")
    value.pilot.tokenizer = WordTokenizer()
    value.memory.normalizer = TokenNormalizer(value.pilot.tokenizer)
    value.memory.budget = 10000.
    value.cache_sources = 0
    value.sources.clear()
    set_constant_writer(value, alpha=.7, beta=.2)
    yield value
    value.close()
    torch.set_num_threads(old)


def q(text="Where does A work?", answer="red"):
    return {"id": "q", "question": text, "kind": "memory", "needs_recall": True,
        "memory_role": "retain", "focal_entity": "A", "support_block_indices": [0],
        "answer": answer, "recall": ["A work red."]}


def captured(runner, blocks, question):
    sample = world(blocks)
    question = copy.deepcopy(question)
    question["recall"] = [blocks[0]]
    state, trace = capture_world(runner, sample)
    return sample, question, state, trace, source_index(trace)


def test_forty_name_writes_have_zero_age_native_shortcut(runner):
    sample, question, _, trace, index = captured(runner,
        ["A work red."] + ["A home blue."] * 40, q())
    old = audit_question(runner, sample, question, trace)
    new = fixed_potential_audit(runner, sample, question, index, arm="R")
    assert old["writes_after_support"] == 40
    assert new["minimum_writes_after_support"] == 0
    assert any(row["key"] == ["a", "work"] and row["writes_after_support"] == 0 for row in new["candidate_keys"])


def test_arms_use_separate_pre_answer_prefixes(runner):
    sample, question, _, _, index = captured(runner,
        ["A work red."] + ["A home blue."] * 40, q("Which location did A have?"))
    r = fixed_potential_audit(runner, sample, question, index, arm="R")
    runner.readout_arm = "X"
    x = fixed_potential_audit(runner, sample, question, index, arm="X")
    assert r["minimum_writes_after_support"] == 0
    assert x["minimum_writes_after_support"] == 40
    assert r["prefix"]["reference_prefix_tokens"] > 0 and x["prefix"]["reference_prefix_tokens"] == 0
    assert r["fixed_cohort_sha256"] != x["fixed_cohort_sha256"]


def test_r_stops_inside_recall_before_answer_and_later_rare_keys(runner):
    sample, question, _, _, index = captured(runner,
        ["A red rarecue."] + ["A home blue."] * 40, q("Which location did A have?"))
    fixed = fixed_potential_audit(runner, sample, question, index, arm="R")
    assert fixed["status"] == "measured"
    assert fixed["minimum_writes_after_support"] == 40
    assert fixed["prefix"]["reference_prefix_text"] == "Recall:\n A "
    assert not any("red" in row["key"] or "rarecue" in row["key"] for row in fixed["candidate_keys"])
    assert fixed["prefix"]["reference_prefix_used_for_model_forward"] is False


def test_fixed_bin_does_not_depend_on_budget_deletion_or_generation(runner):
    sample, question, _, _, index = captured(runner, ["A work red.", "A home blue."], q())
    expected = fixed_potential_audit(runner, sample, question, index, arm="R")
    deleted = {**index, "final": {}}
    assert fixed_potential_audit(runner, sample, question, deleted, arm="R") == expected


def test_gate_observer_preserves_exact_values_gradients_rng_and_state(runner):
    _, _, state, _, index = captured(runner, ["A work red.", "A work blue."], q())
    ids = runner.pilot.ids("A work")
    hidden = torch.randn(len(ids), runner.memory.config.hidden_size)
    gate = runner.writer.readout_gate
    gate.force_open = True
    gate.force_mixed = True
    params = [p for p in runner.writer.parameters() if p.requires_grad]
    before = state_fingerprint(state)
    plain = runner.native(state, ids)(hidden)
    left = torch.autograd.grad(plain.sum(), params, allow_unused=True, retain_graph=True)
    rng = torch.get_rng_state().clone()
    observer = ReadPathObserver(index)
    runner.memory._read_path_observer = observer
    try:
        observed = runner.native(state, ids)(hidden)
        right = torch.autograd.grad(observed.sum(), params, allow_unused=True, retain_graph=True)
    finally:
        del runner.memory._read_path_observer
    assert torch.equal(observed, plain) and torch.equal(rng, torch.get_rng_state())
    assert state_fingerprint(state) == before
    for expected, actual in zip(left, right):
        if expected is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert observer.records and all(row["selected_index"] == 0 for row in observer.records)
    assert not hasattr(gate, "_read_path_active")


def observed_generation(runner, state, index, *, text, input_text):
    ids = runner.pilot.ids(input_text)
    observer = ReadPathObserver(index)
    runner.memory._read_path_observer = observer
    try:
        runner.native(state, ids)(torch.zeros(len(ids), runner.memory.config.hidden_size))
    finally:
        del runner.memory._read_path_observer
    generated = {"text": text, "tokens": runner.pilot.tokenizer.encode(text), "prompt_tokens": len(ids)}
    generated["read_path_observation"] = observer.finish(generated, runner.pilot.tokenizer, arm=runner.readout_arm)
    return generated


def test_actual_mixed_vs_occurrence_and_closed_branch_support(runner):
    sample, question, state, _, index = captured(runner,
        ["A work red.", "A home blue.", "A home green."], q("Which value did A have?"))
    runner.readout_arm = "X"
    fixed = fixed_potential_audit(runner, sample, question, index, arm="X")
    gate = runner.writer.readout_gate
    gate.force_open = True
    gate.force_mixed = True
    mixed = observed_generation(runner, state, index, text="wrong", input_text="A")
    actual = observed_path_audit(mixed, fixed, arm="X")
    assert actual["status"] == "measured" and actual["minimum_writes_after_support"] == 2
    gate.force_mixed = False
    with torch.no_grad():
        gate.bias_mixed.fill_(-100.)
    slots = observed_generation(runner, state, index, text="wrong", input_text="A")
    actual = observed_path_audit(slots, fixed, arm="X")
    assert actual["status"] == "no_support_path"
    assert slots["read_path_observation"]["reads"][0]["selected_index"] in (1, 2)
    gate.force_open = False
    with torch.no_grad():
        gate.tau.fill_(100.)
    closed = observed_generation(runner, state, index, text="red", input_text="A")
    assert observed_path_audit(closed, fixed, arm="X")["status"] == "no_support_path"


def test_r_divergent_prefix_is_unknown_even_if_later_answer_is_correct(runner):
    sample, question, state, _, index = captured(runner, ["A work red.", "A home blue."], q())
    fixed = fixed_potential_audit(runner, sample, question, index, arm="R")
    runner.writer.readout_gate.force_open = True
    generated = observed_generation(runner, state, index, text="Recall:\n Unverified words.\nAnswer: red", input_text="A work")
    assert observed_path_audit(generated, fixed, arm="R")["status"] == "unknown"


def test_actual_path_never_uses_read_after_answer_token(runner):
    sample, question, state, _, index = captured(runner,
        ["A work red."] + ["A home blue."] * 40, q("Which value did A have?"))
    runner.readout_arm = "X"
    fixed = fixed_potential_audit(runner, sample, question, index, arm="X")
    runner.writer.readout_gate.force_open = True
    generated = observed_generation(runner, state, index, text="red", input_text="A work")
    observed = generated["read_path_observation"]
    # The low-age 'a work' branch is only encountered after answer content.
    observed["prompt_tokens"] = 1
    observed["reads"][1]["position"] = 1
    actual = observed_path_audit(generated, fixed, arm="X")
    assert actual["minimum_writes_after_support"] == 40


def row(identifier, fixed, *, correct=False):
    return {"id": str(identifier), "readout_arm": "X", "family": "synthetic",
        "reference": {"kind": "memory", "memory_role": "retain", "needs_recall": True,
            "answer": "red", "recall": ["A work red."], "memory_length_class": "long",
            "slot_retention_audit": {"writes_after_support": 40, "read_path_age": fixed}},
        "generation": {"text": "red" if correct else "wrong", "completed": True}}


def test_every_failure_and_legacy_row_keeps_an_explicit_denominator():
    fixed = {"schema": SCHEMA, "readout_arm": "X", "status": "measured", "minimum_writes_after_support": 0}
    rows = [row(1, fixed, correct=True), row(2, fixed),
        row(3, {**fixed, "status": "no_support_path", "minimum_writes_after_support": None}),
        row(4, {**fixed, "status": "unknown", "minimum_writes_after_support": None}), row(5, None)]
    rows[-1]["reference"]["slot_retention_audit"].pop("read_path_age")
    summary = summarize_forgetting_curve(rows, arm="X")
    zero = next(x for x in summary["bins"] if x["memory_length_class"] == "long" and x["writes_after_support_min"] == 0)
    assert zero["questions"] == 2 and zero["free_generation_strict_accuracy"] == .5
    assert {x["bin"] for x in summary["special_strata"]} == {"unknown", "no_support_path", "legacy_only"}
    assert summary["denominator_check"] == {"all_historical_questions": 5, "numeric_plus_explicit_special_strata": 5}
    assert summary["actual_trajectory"]["denominator_check"]["numeric_plus_explicit_special_strata"] == 5
    assert summary["legacy_focal_key_curve"]["schema"] == "v7_legacy_focal_key_forgetting_curve_v1"
    assert summary["coverage"]["legacy_only_questions"] == 1


def test_cross_arm_audit_is_rejected():
    fixed = {"schema": SCHEMA, "readout_arm": "R", "status": "measured", "minimum_writes_after_support": 0}
    with pytest.raises(ValueError, match="arm"):
        summarize_forgetting_curve([row(1, fixed)], arm="X")


def test_real_cached_generation_tokens_inputs_and_memory_are_unchanged(monkeypatch):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    runner = make_runner("X")  # Complete character vocabulary for tiny-model outputs.
    runner.cache_sources = 0
    runner.memory.budget = 10000.
    try:
        sample = world(["A red.", "A blue.", "A green."])
        question = q("A?")
        question["recall"] = [sample["blocks"][0]]
        sample["questions"] = [question]
        sample["metadata"]["controlled_task_revision"] = "v7_slot_retention_controlled_v1"
        state = runner.write_world(sample)
        index = runner._read_path_source_index
        initial = state_fingerprint(state)
        original = runner.pilot.embeddings
        inputs = []
        def record(ids):
            inputs.append(list(ids))
            return original(ids)
        monkeypatch.setattr(runner.pilot, "embeddings", record)
        runner._read_path_source_index = None
        plain = runner.generate_question(state, question["question"], limit=12)
        baseline_inputs = copy.deepcopy(inputs)
        inputs.clear()
        rng = torch.get_rng_state().clone()
        runner._read_path_source_index = index
        measured = runner.generate_question(state, question["question"], limit=12)
        observation = measured.pop("read_path_observation")
        assert measured == plain
        assert inputs == baseline_inputs  # No reference/Recall prefix was forwarded.
        assert state_fingerprint(state) == initial and torch.equal(rng, torch.get_rng_state())
        assert observation["reads"] and observation["keys"]
        assert observation["generated_text_sha256"] == digest(plain["text"])
    finally:
        runner.close()
        torch.set_num_threads(old_threads)


def test_paired_baseline_never_receives_reference_actual_branch_observations():
    from plot_v7_forgetting import align_comparison
    fixed = {"schema": SCHEMA, "readout_arm": "X", "status": "measured", "minimum_writes_after_support": 0}
    reference = row(1, fixed, correct=True)
    reference.update(world_id="w", question_id="q", question="Where?", world_sha256="same")
    reference["generation"].update(provided_action_prefix="", vocabulary_mask=False, memory_readonly=True,
        read_path_observation={"reference_only": True})
    baseline = copy.deepcopy(reference)
    baseline["reference"].pop("slot_retention_audit")
    baseline["generation"].pop("read_path_observation")
    paired = align_comparison([reference], [baseline], arm="X")[0]
    assert "read_path_observation" not in paired["generation"]
    assert paired["fixed_path_cohort_provenance"]["actual_read_observations_copied"] is False
    result = summarize_forgetting_curve([paired], arm="X")
    assert result["actual_trajectory"]["special_strata"][0]["bin"] == "unknown"
