"""CPU-only checks of the isolated V7.5 kappa inference intervention."""
import copy
import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import v75_kappa_diagnostic as diagnostic
from looped_delta_ngram.memory.v4 import KeyFrequency
from test_v75_runtime import direct_write, make_runner
from train_v4_e01 import tensor_hash
from v7_runtime import V7Memory, state_fingerprint


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def runner():
    runner = make_runner()
    runner.memory.budget = 10.0
    try:
        yield runner
    finally:
        runner.close()


def test_explicit_attach_preserves_writer_and_original_memory_object(runner):
    old_memory = runner.memory
    before = tensor_hash(runner.writer.state_dict().items())
    diagnostic.enable_kappa_diagnostic(runner)
    assert type(old_memory) is V7Memory
    assert type(runner.memory) is diagnostic.KappaDiagnosticMemory
    assert runner.memory is not old_memory
    assert runner.memory.frequencies is old_memory.frequencies
    assert tensor_hash(runner.writer.state_dict().items()) == before
    with pytest.raises(ValueError, match="unmodified V7.5"):
        diagnostic.enable_kappa_diagnostic(runner)


def test_disabled_module_import_leaves_baseline_and_contract_unchanged(runner):
    assert type(runner.memory) is V7Memory
    assert not isinstance(runner.empty(), diagnostic.KappaDiagnosticState)
    from v7_runtime import v7_protocol_contract
    assert v7_protocol_contract()["added_kappa"] is False


def test_gradient_enabled_write_and_old_state_migration_rejected(runner):
    old = runner.empty()
    diagnostic.enable_kappa_diagnostic(runner)
    with pytest.raises(RuntimeError, match="no_grad"):
        direct_write(runner, runner.empty(), "a")
    with torch.no_grad(), pytest.raises(TypeError, match="fresh diagnostic state"):
        direct_write(runner, old, "a")


def test_exact_key_appearance_counts_precede_collisions_and_deduplicate(runner, monkeypatch):
    monkeypatch.setattr(runner.memory, "hash_key", lambda key: 0)
    diagnostic.enable_kappa_diagnostic(runner)
    with torch.no_grad():
        first = direct_write(runner, runner.empty(), "aaab")
        assert first.exposure_blocks == 1
        assert first.exposure_counts[("a",)] == first.exposure_counts[("b",)] == 1
        assert ("a",) not in first.row_keys.values()  # lost the same-block collision
        second = direct_write(runner, first, "a")
    assert second.counts[(0, 0)] == 1  # EMA starts again after collision
    assert second.exposure_counts[("a",)] == 2
    assert second.exposure_counts[("b",)] == 1
    assert first.exposure_counts[("a",)] == 1


def test_physical_prune_and_rebirth_do_not_reset_exposures(runner):
    runner.memory.frequencies = KeyFrequency(10_000_000, {})
    diagnostic.enable_kappa_diagnostic(runner)
    runner.memory.budget = 0.0
    with torch.no_grad():
        pruned = direct_write(runner, runner.empty(), "aaa")
        assert not pruned.delta and not pruned.counts
        assert pruned.exposure_counts[("a",)] == 1
        runner.memory.budget = 10.0
        reborn = direct_write(runner, pruned, "a")
    row = (0, runner.memory.hash_key(("a",)))
    assert reborn.counts[row] == 1
    assert reborn.exposure_counts[("a",)] == 2
    assert reborn.exposure_blocks == 2


def test_empty_and_short_blocks_increment_actual_N_once(runner):
    diagnostic.enable_kappa_diagnostic(runner)
    with torch.no_grad():
        state = direct_write(runner, runner.empty(), "a")
        empty = direct_write(runner, state, "", inputs=torch.empty(0, 16), outputs=torch.empty(0, 16))
        short = direct_write(runner, empty, "bb")
    assert empty.exposure_blocks == 2 and short.exposure_blocks == 3
    assert empty.exposure_counts == state.exposure_counts
    assert short.exposure_counts[("b",)] == 1
    assert state.exposure_blocks == 1


def test_fork_detach_and_owners_preserve_independent_history(runner):
    diagnostic.enable_kappa_diagnostic(runner)
    with torch.no_grad():
        state = direct_write(runner, runner.empty(), "ab")
        forked, detached = state.fork(), state.detach()
        other = direct_write(runner, runner.empty(), "b")
    assert isinstance(detached, diagnostic.KappaDiagnosticState)
    assert detached.exposure_counts == state.exposure_counts
    assert detached.exposure_counts is not state.exposure_counts
    forked.exposure_counts.clear()
    assert state.exposure_counts and ("a",) not in other.exposure_counts
    assert state_fingerprint(state) == state_fingerprint(detached)


def test_frequency_posterior_floor_and_single_rare_key_cost():
    prior = KeyFrequency(1_000_000, {})
    state = diagnostic.KappaDiagnosticState(owner="test", exposure_counts={("rare",): 1}, exposure_blocks=10)
    view = diagnostic._EffectiveFrequency(prior, state)
    p = prior.probability(("rare",))
    assert view.probability(("rare",)) == pytest.approx((1024 * p + 1) / 1034)
    assert view.probability(("unseen",)) == p
    assert view.probability(("rare",)) / p > 900


def test_fixed_prior_equal_one_is_bitwise_baseline_parity(runner):
    # KeyFrequency(1,{}) yields .5, so use a prior that is identically one.
    runner.memory.frequencies = KeyFrequency(1, {("a",): 1, ("a", "a"): 1,
                                                ("a", "a", "a"): 1})
    runner.memory.budget = 1.1
    with torch.no_grad():
        baseline = direct_write(runner, runner.empty(), "aaaa")
        diagnostic.enable_kappa_diagnostic(runner)
        altered = direct_write(runner, runner.empty(), "aaaa")
    assert baseline.row_keys == altered.row_keys
    for name in ("delta", "scores", "masks", "codes"):
        assert getattr(baseline, name).keys() == getattr(altered, name).keys()
        for row, value in getattr(baseline, name).items():
            torch.testing.assert_close(value, getattr(altered, name)[row], rtol=0, atol=0)
    assert baseline.budget_history[-1]["weighted_sum"] == altered.budget_history[-1]["weighted_sum"]


def test_budget_cost_changes_but_cap_prior_object_is_unchanged(runner):
    prior = KeyFrequency(1_000_000, {})
    runner.memory.frequencies = prior
    runner.memory.budget = .001
    diagnostic.enable_kappa_diagnostic(runner)
    cap_before = runner.memory.cap_for_key(("a",))
    with torch.no_grad():
        state = direct_write(runner, runner.empty(), "ab")
    assert runner.memory.frequencies is prior
    assert runner.memory.cap_for_key(("a",)) == cap_before
    block = state.budget_history[-1]
    assert block["bound"] and block["weighted_sum"] <= .001
    assert block["frequency_condition"] == diagnostic.KAPPA_CONDITION
    info = runner.memory.diagnostics(state)
    assert info["frequency_sum"] >= info["prior_frequency_sum"]
    assert info["training_inference_frequency_mismatch"]
    assert not info["selection_uses_results"]


def test_desynchronized_exposure_history_fails(runner):
    diagnostic.enable_kappa_diagnostic(runner)
    state = runner.empty()
    state.exposure_blocks = 3
    with torch.no_grad(), pytest.raises(ValueError, match="commits differ"):
        direct_write(runner, state, "a")


@pytest.mark.parametrize("field,value", [
    ("status", "interrupted"), ("schedule_sha256", "b" * 64),
    ("schema", "other"), ("readout_arm", "X"), ("v7_runtime", {})])
def test_completion_receipt_must_match_experiment(tmp_path, field, value):
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    contract = {"schedule_sha256": "a" * 64, "config_sha256": diagnostic.file_sha(config),
                "v7_runtime": {"added_kappa": False}}
    (tmp_path / "method_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"schema": "training", "readout_arm": "R", "method_contract": contract}, checkpoint)
    summary = {"schema": "training", "status": "complete", "readout_arm": "R",
               "schedule_sha256": "a" * 64, "v7_runtime": contract["v7_runtime"]}
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    assert diagnostic.validate_training_complete(path, config, checkpoint)["status"] == "complete"
    summary[field] = value
    path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="matching complete"):
        diagnostic.validate_training_complete(path, config, checkpoint)


def completion_bundle(folder, *, lr=.001, extra_contract=None):
    folder.mkdir()
    config = folder / "config.json"
    config.write_text(json.dumps({"lr": lr}), encoding="utf-8")
    contract = {"schedule_sha256": "a" * 64, "config_sha256": diagnostic.file_sha(config),
        "v7_runtime": {"added_kappa": False}, **(extra_contract or {})}
    (folder / "method_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    checkpoint = folder / "step_100.pt"
    torch.save({"schema": "training", "readout_arm": "R", "method_contract": contract}, checkpoint)
    summary = {"schema": "training", "status": "complete", "readout_arm": "R",
        "schedule_sha256": "a" * 64, "v7_runtime": contract["v7_runtime"]}
    path = folder / "summary.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    return path, config, checkpoint


@pytest.mark.parametrize("difference", ["config", "contract"])
def test_other_completed_run_with_same_schedule_cannot_certify_checkpoint(tmp_path, difference):
    a_summary, a_config, a_checkpoint = completion_bundle(tmp_path / "still_training_run")
    a_summary.write_text(a_summary.read_text().replace('"complete"', '"interrupted"'), encoding="utf-8")
    b_summary, _, _ = completion_bundle(tmp_path / "completed_other_run",
        lr=.002 if difference == "config" else .001,
        extra_contract={"writer_initialization": "different"} if difference == "contract" else None)
    # The old implementation accepted this: schedule, schema, arm and runtime
    # agree, while the checkpoint still matches its own --config file.
    with pytest.raises(ValueError, match="run identity"):
        diagnostic.validate_training_complete(b_summary, a_config, a_checkpoint)


@pytest.mark.parametrize("missing", ["config.json", "method_contract.json"])
def test_completion_summary_without_run_artifact_is_rejected(tmp_path, missing):
    summary, config, checkpoint = completion_bundle(tmp_path / "run")
    copied = tmp_path / "receipt"
    copied.mkdir()
    for filename in ("summary.json", "config.json", "method_contract.json"):
        if filename != missing:
            (copied / filename).write_bytes((summary.parent / filename).read_bytes())
    with pytest.raises(ValueError, match="run artifacts"):
        diagnostic.validate_training_complete(copied / "summary.json", config, checkpoint)


def test_complete_receipt_bundle_may_be_copied_without_rewriting_config(tmp_path):
    summary, config, checkpoint = completion_bundle(tmp_path / "original_run")
    copied = tmp_path / "copied_receipt"
    copied.mkdir()
    for filename in ("summary.json", "config.json", "method_contract.json"):
        (copied / filename).write_bytes((summary.parent / filename).read_bytes())
    receipt = diagnostic.validate_training_complete(copied / "summary.json", config, checkpoint)
    assert receipt["status"] == "complete"
    assert receipt["run_config_sha256"] == diagnostic.file_sha(config)
    assert receipt["run_method_contract_file_sha256"] == diagnostic.file_sha(copied / "method_contract.json")


def test_adjacent_config_must_match_even_when_contract_was_copied(tmp_path):
    summary, config, checkpoint = completion_bundle(tmp_path / "original")
    copied = tmp_path / "mixed_bundle"
    copied.mkdir()
    for filename in ("summary.json", "method_contract.json"):
        (copied / filename).write_bytes((summary.parent / filename).read_bytes())
    (copied / "config.json").write_text('{"lr": 0.002}', encoding="utf-8")
    with pytest.raises(ValueError, match="run identity"):
        diagnostic.validate_training_complete(copied / "summary.json", config, checkpoint)


def test_paired_outputs_explicitly_named_and_prohibit_overwrite(runner, tmp_path, monkeypatch):
    observed = []
    def evaluate(runner, samples, out, *, runtime):
        with torch.no_grad():
            state = direct_write(runner, runner.empty(), "a")
        observed.append((type(state), samples, copy.deepcopy(runtime), runner.cache_sources))
        out.mkdir()
        result = {"status": "complete", "questions": len(samples), "memory_role_metrics": {"toy": 1}}
        (out / "summary.json").write_text(json.dumps(result), encoding="utf-8")
        return result
    monkeypatch.setattr(diagnostic.evaluation, "evaluate_samples", evaluate)
    samples = [({"id": "world"}, {"id": "question"})]
    out = tmp_path / "diagnostic"
    result = diagnostic.evaluate_pair(runner, samples, out, runtime={"checkpoint_sha256": "a" * 64})
    assert observed[0][0] is not observed[1][0]
    assert observed[0][1] == observed[1][1] == samples
    assert all(item[3] == 0 for item in observed)
    assert all(not item[2]["selection_uses_results"] for item in observed)
    assert result["status"] == "complete"
    assert set(result["results"]) == {diagnostic.FIXED_CONDITION, diagnostic.KAPPA_CONDITION}
    assert (out / "kappa_diagnostic.json").is_file()
    fresh = make_runner()
    fresh.memory.budget = 10.0
    try:
        with pytest.raises(FileExistsError):
            diagnostic.evaluate_pair(fresh, samples, out, runtime={})
    finally:
        fresh.close()


def test_cli_requires_explicit_opt_in_and_training_receipt():
    with pytest.raises(SystemExit):
        diagnostic.main([])


def test_actual_tiny_backbone_paired_generation(runner, tmp_path):
    from test_v6_runtime import question
    q = question()
    world = {"id": "tiny-world", "blocks": ["A red key."], "questions": [q],
        "family": "controlled_relation_time", "split": "val", "metadata": {}}
    before = tensor_hash(runner.writer.state_dict().items())
    result = diagnostic.evaluate_pair(runner, [(world, q)], tmp_path / "actual", runtime={"fixture": "tiny CPU"})
    assert result["status"] == "complete"
    assert tensor_hash(runner.writer.state_dict().items()) == before
    for condition in result["conditions"]:
        row = json.loads((tmp_path / "actual" / condition / "outputs.jsonl").read_text())
        assert row["generation"]["memory_readonly"]
        assert row["generation"]["provided_action_prefix"] == ""
        assert row["world_id"] == world["id"]


def test_native_query_loss_and_generation_never_observe_query_keys(runner):
    from test_v6_runtime import question
    diagnostic.enable_kappa_diagnostic(runner)
    with torch.no_grad():
        state = runner.write_blocks([runner.pilot.ids("A red key.")])
        before = (state.exposure_blocks, dict(state.exposure_counts), state_fingerprint(state))
        loss = runner.question_loss(state, question())
        generated = runner.generate_question(state, question()["question"], limit=3)
    assert torch.isfinite(loss.loss_sum) and loss.target_tokens > 0
    assert generated["memory_readonly"]
    assert (state.exposure_blocks, state.exposure_counts, state_fingerprint(state)) == before


def test_pair_rejects_non_normal_readout_before_output(runner, tmp_path):
    runner.set_readout_condition("force_mixed")
    with pytest.raises(ValueError, match="unmodified V7.5"):
        diagnostic.evaluate_pair(runner, [({}, {})], tmp_path / "must-not-exist", runtime={})
    assert not (tmp_path / "must-not-exist").exists()


def test_contract_discloses_distribution_shift_and_no_drift_guarantee():
    contract = diagnostic.diagnostic_contract()
    assert contract["training_inference_frequency_mismatch"]
    assert not contract["default_inference_changed"]
    assert not contract["selection_uses_results"] and not contract["drift_guarantee"]
    assert contract["optimizer_steps"] == 0
