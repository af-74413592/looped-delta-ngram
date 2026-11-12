"""CPU tests for V7's frozen training stream, diagnostics and exact resume."""
import copy
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_v6_readout as evaluation
import eval_v5_curriculum as eval_v5
import train_v5_curriculum as v5
import train_v6_curriculum as v6
import train_v7_curriculum as training
from test_v6_curriculum_training import TinyRunner, inputs as legacy_inputs, argv as legacy_argv
from test_v5_curriculum_training import world


# The local validation adapter replaces this name in a private globals copy.
EVAL_SCHEMA = evaluation.EVAL_SCHEMA


def inputs(tmp_path, monkeypatch):
    """Explicit historical fixture; production main has no compatibility flag."""
    paths, data, schedule = legacy_inputs(tmp_path, monkeypatch)
    def load(*args, inputs_manifest, inputs_manifest_sha256, **kwargs):
        return training.legacy_load_frozen_inputs(*args, **kwargs)
    monkeypatch.setattr(training, "load_frozen_inputs", load)
    return paths, data, schedule


def argv(paths, out, arm="R"):
    return legacy_argv(paths, out, arm) + ["--inputs-manifest", str(paths["dataset"]),
        "--inputs-manifest-sha256", training.file_sha(paths["dataset"])]


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class TinyReadoutGate(torch.nn.Module):
    """A cheap differentiable stand-in for runtime parameters, not V7 math."""
    def __init__(self):
        super().__init__()
        self.alpha = torch.nn.Parameter(torch.tensor(.3))
        self.route = torch.nn.Parameter(torch.tensor(.2))
        self.force_open = self.force_mixed = False
        self.resets = 0
        self.reset_stats()

    def reset_stats(self):
        self.resets += 1
        self.read_positions = 0

    def stats(self):
        return {"matched_read_positions": self.read_positions,
                "mean_opening": float(self.alpha.detach().sigmoid()) if self.read_positions else None,
                "closed_fraction": 0. if self.read_positions else None,
                "fully_open_fraction": 0. if self.read_positions else None,
                "forced_open": self.force_open, "forced_mixed": self.force_mixed}


class TinyV7Runner(TinyRunner):
    def __init__(self, arm="R", seed=17):
        from v7_runtime import (WRITE_SEMANTICS, WRITE_BUDGET_SCHEMA, TEMPERATURE_FLOOR,
            INITIALIZATION_SCHEMA, GATE_INITIAL_PROBABILITIES)
        super().__init__(arm, seed)
        common = training.tensor_hash(self.writer.state_dict().items())
        self.writer.add_module("readout_gate", TinyReadoutGate())
        self.last_write_diagnostics = None
        self.write_calls = 0
        self.set_readout_condition("normal")
        self.memory.initialization_receipt = {
            "schema": INITIALIZATION_SCHEMA, "seed": seed,
            **WRITE_SEMANTICS, "write_budget_schema": WRITE_BUDGET_SCHEMA,
            "temperature_floor": TEMPERATURE_FLOOR,
            "gate_output_order": ["alpha", "beta", "drop", "score"],
            "threeway_initial_probabilities": list(GATE_INITIAL_PROBABILITIES),
            "threeway_weights_zero": True,
            "legacy_gate_output_preserved_as": "independent_score",
            "simplex_gate_replaces_legacy_beta_behavior": True,
            "old_v7_checkpoint_compatible": False,
            "all_v6_tensors_preserved": True, "v6_common_sha256": common,
            "v7_common_sha256": common,
            "v7_full_sha256": training.tensor_hash(self.writer.state_dict().items()),
        }

    def set_readout_condition(self, condition):
        assert condition in ("normal", "force_mixed")
        self.readout_condition = condition
        self.writer.readout_gate.force_mixed = condition == "force_mixed"
        self.writer.readout_gate.force_open = False

    def native(self, state, ids, start=0, orders=(1, 2, 3)):
        value = super().native(state, ids, start=start, orders=orders)
        gate = self.writer.readout_gate
        gate.read_positions += int(value.detach().ne(0).any(-1).sum())
        return value * gate.alpha.sigmoid() * gate.route.sigmoid()

    def write_world(self, source):
        state = super().write_world(source)
        self.write_calls += 1
        self.last_write_diagnostics = {
            "schema": "test_write_diagnostics", "world_id": source["id"],
            "family": source["family"], "surviving_rows": len(state.delta),
            "mutable_probe": {"value": self.write_calls},
        }
        return state


def protocol_file(tmp_path):
    path = tmp_path / "v7_protocol.md"
    path.write_text("V7 fixed protocol fixture\n", encoding="utf-8")
    return path


def tiny_runtime(monkeypatch):
    from v7_runtime import WRITE_SEMANTICS, WRITE_BUDGET_SCHEMA, TEMPERATURE_FLOOR, RUNTIME_SCHEMA
    monkeypatch.setattr(training, "v7_protocol_contract", lambda: {
        "schema": RUNTIME_SCHEMA, "budget": 10., "slots": 2,
        **WRITE_SEMANTICS, "write_budget_schema": WRITE_BUDGET_SCHEMA,
        "temperature_floor": TEMPERATURE_FLOOR,
        "soft_read_training": False, "added_losses": [],
    })
    monkeypatch.setattr(training, "pool_state_receipt", lambda *args: {"rho_forward": .1, "rho_backward": .2})
    monkeypatch.setattr(training, "source_fingerprints", lambda: {"test": "fixed-source"})


@pytest.mark.parametrize("field,value", [
    ("schema", "v7_convex_gate_independent_score_initialization_v3"),
    ("temperature_floor", .1), ("occurrence_value", "mean(beta * target)"),
    ("gate_old_input", "raw old row"), ("mixed_code", "(1-beta)*old + mean(beta*code)"),
])
def test_initialization_rejects_previous_or_mixed_write_semantics(field, value):
    runner = TinyV7Runner()
    training.initialization_receipt(runner)
    runner.memory.initialization_receipt[field] = value
    with pytest.raises(ValueError, match="declared V6 initialization"):
        training.initialization_receipt(runner)


@pytest.mark.parametrize("field,value", [
    ("schema", "v7_convex_gate_independent_score_runtime_v3"),
    ("temperature_floor", .1), ("first_occurrence_cache", "mixed first write"),
    ("write_budget_schema", "v7_shifted_score_nonnegative_budget_v3"),
])
def test_runtime_contract_rejects_previous_or_mixed_write_semantics(field, value):
    from v7_runtime import v7_protocol_contract
    contract = v7_protocol_contract()
    training.validate_runtime_contract(contract)
    contract[field] = value
    with pytest.raises(ValueError, match="write semantics or budget contract"):
        training.validate_runtime_contract(contract)


def test_legacy_loader_is_explicit_and_prepare_has_v7_identity(tmp_path, monkeypatch):
    assert training.legacy_load_frozen_inputs is v6.load_frozen_inputs
    assert training.load_frozen_inputs is not v6.load_frozen_inputs
    assert training.STAGE_UPDATES == (769, 5022, 4028, 4051, 4201, 7650, 7533, 4000, 13983)
    assert sum(training.STAGE_UPDATES) == 51237 and training.QUESTIONS_PER_UPDATE == 4
    paths, _, _ = inputs(tmp_path, monkeypatch)
    protocol = protocol_file(tmp_path)
    tiny_runtime(monkeypatch)
    monkeypatch.setattr(training, "build_runner", lambda *a, **k: pytest.fail("loaded a model"))
    monkeypatch.setattr(v5, "make_schedule", lambda *a, **k: pytest.fail("resampled the stream"))
    out = tmp_path / "prepared"
    original = paths["schedule"].read_bytes()
    training.main(argv(paths, out, "X") + ["--protocol", str(protocol), "--prepare-only"])
    result = json.loads((out / "summary.json").read_text())
    assert result["schema"] == training.SCHEMA != v6.SCHEMA
    assert result["arm"] == result["readout_arm"] == "X"
    assert result["status"] == "prepared" and result["updates"] == 9 and result["question_exposures"] == 36
    assert not result["weights_loaded"] and not result["gpu_preflight_passed"] and not result["resampled"]
    assert result["protocol"] == {"path": str(protocol.resolve()), "sha256": training.file_sha(protocol)}
    assert not list(out.glob("*.pt")) and paths["schedule"].read_bytes() == original
    paths["schedule"].write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="frozen V5 rerun schedule bytes"):
        training.legacy_load_frozen_inputs(**paths)


@pytest.mark.parametrize("arm", ["R", "X"])
def test_full_ce_and_per_question_diagnostics_require_no_extra_writes(arm):
    runner = TinyV7Runner(arm)
    samples = [(source, source["questions"][0]) for source in (world(0), world(1))]
    optimizer = torch.optim.AdamW(runner.writer.parameters(), lr=3e-4, weight_decay=.01)
    gate = runner.writer.readout_gate
    before = {name: p.detach().clone() for name, p in gate.named_parameters()}
    gate.read_positions = 999999
    resets = gate.resets
    result = training.train_update(runner, optimizer, samples, arm=arm, audit_first_token_gradient=True)
    assert gate.resets == resets + 1 and runner.write_calls == len(samples)
    assert 0 < result["gate"]["matched_read_positions"] < 999999
    assert result["target_tokens"] == sum(len(runner.target_encoding(q)["target_ids"]) for _, q in samples)
    assert result["full_token_loss_sum"] == result["optimization_loss_sum"] and result["all_target_tokens_supervised"]
    assert result["question_exposures"] == 2 and result["readout_arm"] == arm
    for i, row in enumerate(result["questions"]):
        assert row["world_id"] == row["write_diagnostics"]["world_id"] == samples[i][0]["id"]
        assert row["write_diagnostics"]["mutable_probe"]["value"] == i + 1
        assert row["supervised_first_tokens"] == 1 and row["first_token_writer_gradient_norm"] > 0
        assert 0 <= row["read_diagnostics"]["matched_positions"] <= row["read_diagnostics"]["positions"]
    assert result["by_kind"]["memory"]["questions"] == len(samples)
    assert result["by_kind"]["memory"]["target_tokens"] == result["target_tokens"]
    assert result["by_kind"]["memory"]["writer_gradient_norm_before_clip"] == pytest.approx(result["writer_gradient_norm_before_clip"])
    assert result["by_kind"]["common"]["ce_nats_per_token"] is None
    assert result["last_write_diagnostics"] == result["questions"][-1]["write_diagnostics"]
    runner.last_write_diagnostics["mutable_probe"]["value"] = -1
    assert result["last_write_diagnostics"]["mutable_probe"]["value"] == 2
    assert all(not torch.equal(before[name], p) for name, p in gate.named_parameters())
    assert all(p.grad is None for p in runner.pilot.base.parameters())
    json.dumps(result, allow_nan=False)


def test_training_rejects_eval_modes_and_preserves_no_gradient_adam_state():
    runner = TinyV7Runner("X")
    optimizer = torch.optim.AdamW(runner.writer.parameters(), lr=3e-4)
    source = world()
    sample = [(source, source["questions"][0])]
    runner.set_readout_condition("force_mixed")
    with pytest.raises(ValueError, match="normal routing"):
        training.train_update(runner, optimizer, sample, arm="X")
    runner.set_readout_condition("normal")
    runner.writer.readout_gate.force_open = True
    with pytest.raises(ValueError, match="learned gamma"):
        training.train_update(runner, optimizer, sample, arm="X")
    runner.writer.readout_gate.force_open = False
    with pytest.raises(ValueError, match="clipping"):
        training.train_update(runner, optimizer, sample, arm="X", clip_norm=.5)
    training.train_update(runner, optimizer, sample, arm="X")
    before = training.tensor_hash(runner.writer.state_dict().items())
    before_optimizer = copy.deepcopy(optimizer.state_dict())
    source = world(4, blocks=[])
    result = training.train_update(runner, optimizer, [(source, source["questions"][0])], arm="X")
    assert result["skipped_no_gradient"] and result["no_gradient_questions"] == 1
    assert result["gate"]["matched_read_positions"] == 0
    assert before == training.tensor_hash(runner.writer.state_dict().items())
    for pid, values in before_optimizer["state"].items():
        for name, value in values.items():
            assert torch.equal(value, optimizer.state_dict()["state"][pid][name])


@pytest.mark.parametrize("arm", ["R", "X"])
def test_kind_observation_preserves_exact_update_and_adds_no_backward(monkeypatch, arm):
    observed, reference = TinyV7Runner(arm), TinyV7Runner(arm)
    source = world(0)
    samples = []
    for index, kind in enumerate(("memory", "common", "absent", "memory")):
        question = copy.deepcopy(source["questions"][0])
        question.update(id=f"q{index}", kind=kind, needs_recall=kind == "memory",
            recall=question["recall"] if kind == "memory" else [],
            answer="unknown" if kind == "absent" else question["answer"])
        samples.append((source, question))
    expected_optimizer = torch.optim.AdamW(reference.writer.parameters(), lr=3e-4, weight_decay=.01)
    actual_optimizer = torch.optim.AdamW(observed.writer.parameters(), lr=3e-4, weight_decay=.01)
    v6.train_update(reference, expected_optimizer, samples, arm=arm, audit_first_token_gradient=True)
    original_v5, original_v6, original_gradients = v5.train_update, v6.train_update, v5.gradient_values
    calls = []
    def track(loss, parameters, **kwargs):
        calls.append(kwargs.get("retain_graph", False))
        return original_gradients(loss, parameters, **kwargs)
    monkeypatch.setattr(v5, "gradient_values", track)
    result = training.train_update(observed, actual_optimizer, samples, arm=arm, audit_first_token_gradient=True)
    assert calls == [True, False] * len(samples)
    assert v5.train_update is original_v5 and v6.train_update is original_v6 and v5.gradient_values is track
    assert observed.write_calls == reference.write_calls == 4
    assert training.tensor_hash(observed.writer.state_dict().items()) == training.tensor_hash(reference.writer.state_dict().items())
    assert sum(row["target_tokens"] for row in result["by_kind"].values()) == result["target_tokens"]
    for kind in training.QUESTION_KINDS:
        expected = [row for row in result["questions"] if row["kind"] == kind]
        measured = result["by_kind"][kind]
        assert measured["full_token_loss_sum"] == sum(row["full_token_loss_sum"] for row in expected)
        assert measured["matched_read_positions"] == sum(row["read_diagnostics"]["matched_positions"] for row in expected)
        assert measured["gamma_mean"] == pytest.approx(float(reference.writer.readout_gate.alpha.detach().sigmoid()), abs=1e-3)


def test_kind_gradients_use_real_vector_sums_and_preserve_within_kind_cancellation():
    class AnalyticRunner(TinyV7Runner):
        def question_loss(self, state, question, **kwargs):
            value = next(self.writer.parameters()).flatten()[0] * question["slope"] + 5.
            groups = {name: {"tokens": int(name == "first_token"),
                "loss_sum": float(value.detach()) if name == "first_token" else 0.,
                "supervised_tokens": int(name == "first_token")}
                for name in ("first_token", "format_suffix", "recall_newline")}
            return v5.QuestionLoss(value, value, 2, value * .25, 1, True, 2, 0, {"groups": groups})
        def layout(self, question):
            return [1, 2], [3, 4], [0]
    runner = AnalyticRunner("X")
    source = world(0)
    samples = [(source, {**source["questions"][0], "id": f"q{i}", "kind": kind, "slope": slope})
        for i, (kind, slope) in enumerate((("memory", 1.), ("memory", -1.), ("common", 2.), ("absent", 0.)))]
    result = training.train_update(runner, torch.optim.SGD(runner.writer.parameters(), lr=.1), samples,
                                   arm="X", audit_first_token_gradient=True)
    assert [row["writer_gradient_norm"] for row in result["questions"]] == [1., 1., 2., 0.]
    assert result["target_tokens"] == 8
    assert result["by_kind"]["memory"]["writer_gradient_norm_before_clip"] == 0.
    assert result["by_kind"]["common"]["writer_gradient_norm_before_clip"] == .25
    assert result["by_kind"]["absent"]["writer_gradient_norm_before_clip"] == 0.
    assert result["writer_gradient_norm_before_clip"] == .25
    rows = [{"step": step, "by_kind": copy.deepcopy(result["by_kind"])} for step in range(1, 501)]
    summary = training.first_500_summary(rows)
    assert summary["status"] == "complete" and summary["observed_updates"] == 500
    assert summary["by_kind"]["memory"]["questions"] == 1000
    assert summary["by_kind"]["memory"]["update_gradient_norm_mean"] == 0.
    assert summary["by_kind"]["common"]["update_gradient_norm_rms"] == .25
    assert summary["by_kind"]["memory"]["gamma_mean"] is None
    with pytest.raises(ValueError, match="consecutive updates"):
        training.first_500_summary(rows[1:])


@pytest.mark.parametrize("arm", ["R", "X"])
def test_native_v7_kind_reads_are_actual_forward_counts_with_checkpoint_recomputation(arm):
    from test_v7_runtime import make_runner
    from test_v6_runtime import question as native_question
    runner = make_runner(arm, recompute=True)
    try:
        source = {"id": "native", "family": "tiny", "difficulty": 0, "blocks": ["A red key."]}
        samples = []
        for index, kind in enumerate(("memory", "common", "absent", "memory")):
            question = native_question()
            question.update(id=f"q{index}", kind=kind, needs_recall=kind == "memory",
                recall=question["recall"] if kind == "memory" else [],
                answer="unknown" if kind == "absent" else question["answer"])
            samples.append((source, question))
        result = training.train_update(runner, torch.optim.AdamW(runner.writer.parameters(), lr=3e-4),
            samples, arm=arm, audit_first_token_gradient=True)
        assert sum(row["matched_read_positions"] for row in result["by_kind"].values()) == result["gate"]["matched_read_positions"]
        for kind in training.QUESTION_KINDS:
            measured = result["by_kind"][kind]
            assert 0 < measured["matched_read_positions"] <= measured["read_positions"]
            assert 0 <= measured["gamma_mean"] <= 1
            assert measured["writer_gradient_norm_before_clip"] > 0
        assert all(parameter.grad is None for parameter in runner.pilot.base.parameters())
    finally:
        runner.close()


def fake_evaluation(runner, worlds, plan, out, **kwargs):
    out.mkdir(parents=True)
    training.append(out / "outputs.jsonl", {"step": kwargs["runtime"]["step"]})
    result = {"schema": EVAL_SCHEMA, "status": "complete", "split": "val", "readout_arm": runner.readout_arm,
        "full_plan": kwargs["max_difficulty"] is None, "macro_strict_accuracy": .25,
        "macro_selection_accuracy": .5, "plan_sha256": "fixed-plan",
        "writer_sha256": training.tensor_hash(runner.writer.state_dict().items()),
        "outputs_file": "outputs.jsonl", "outputs_sha256": training.file_sha(out / "outputs.jsonl")}
    training.dump(out / "summary.json", result)
    return result


def test_validation_schema_is_local_and_does_not_patch_frozen_modules(tmp_path, monkeypatch):
    runner = TinyV7Runner("R")
    original_fingerprint, original_schema = v5.state_fingerprint, evaluation.EVAL_SCHEMA
    monkeypatch.setattr(evaluation, "evaluate_plan", fake_evaluation)
    result = training.evaluate_plan(runner, [], {}, tmp_path / "validation",
        max_difficulty=None, runtime={"step": 9})
    assert result["schema"] == training.VALIDATION_SCHEMA
    assert result["scoring_contract"]["schema"] == "v7_answer_and_recall_scoring_v2"
    assert result["scoring_contract"]["original_v6_score_preserved"]
    assert evaluation.EVAL_SCHEMA == EVAL_SCHEMA == original_schema
    assert v5.state_fingerprint is original_fingerprint
    def failed(*args, **kwargs):
        assert EVAL_SCHEMA == training.VALIDATION_SCHEMA
        raise RuntimeError("validation failure")
    monkeypatch.setattr(evaluation, "evaluate_plan", failed)
    with pytest.raises(RuntimeError, match="validation failure"):
        training.evaluate_plan(runner, [], {}, tmp_path / "failed")
    assert evaluation.EVAL_SCHEMA == EVAL_SCHEMA == original_schema
    assert v5.state_fingerprint is original_fingerprint


@pytest.mark.parametrize("arm", ["R", "X"])
def test_actual_validation_code_keeps_original_gold_scoring_and_v7_failure_schema(tmp_path, monkeypatch, arm):
    runner = TinyV7Runner(arm)
    source = world(20, split="val")
    question = source["questions"][0]
    plan = eval_v5._finish_plan([eval_v5._item(source, question, stratum="memory/tiny", role="base")],
        split="val", seed=17, dataset_sha256="tiny-dataset", counts={})
    text = "Recall:\nThe key is red.\nAnswer: red" if arm == "R" else "red"
    generated = {"text": text, "tokens": list(map(ord, text)), "completed": True,
        "generated_tokens": len(text), "first_generated_token_id": ord(text[0]),
        "first_generated_token_text": text[0], "provided_action_prefix": "",
        "vocabulary_mask": False, "memory_readonly": True, "read_trace": []}
    monkeypatch.setattr(runner, "generate_question", lambda *a, **k: copy.deepcopy(generated))
    old_schema = evaluation.EVAL_SCHEMA
    directory = tmp_path / "actual"
    result = training.evaluate_plan(runner, [source], plan, directory, dataset_sha256="tiny-dataset")
    assert result["schema"] == training.VALIDATION_SCHEMA and result["full_plan"]
    assert result["overall"]["strict_answer_correct"] == {"correct": 1, "total": 1, "rate": 1.}
    rows = list(training.read_jsonl(directory / "outputs.jsonl"))
    assert rows[0]["reference"]["answer"] == question["answer"]
    assert rows[0]["reference"]["recall"] == question["recall"]
    assert rows[0]["score"]["original_v6_score"] == evaluation.score_output(text, True, question["answer"], arm=arm,
        kind=question["kind"], needs_recall=question["needs_recall"], support=question["recall"], family=source["family"])
    generated["memory_readonly"] = False
    with pytest.raises(RuntimeError, match="read-only protocol"):
        training.evaluate_plan(runner, [source], plan, tmp_path / "failure", dataset_sha256="tiny-dataset")
    failed = json.loads((tmp_path / "failure/summary.json").read_text())
    assert failed["schema"] == training.VALIDATION_SCHEMA and failed["status"] == "failed"
    assert evaluation.EVAL_SCHEMA == old_schema


@pytest.mark.parametrize("arm", ["R", "X"])
def test_complete_loop_and_resume_preserve_budget_parameters_selection_and_contract(tmp_path, monkeypatch, arm):
    paths, _, _ = inputs(tmp_path, monkeypatch)
    protocol = protocol_file(tmp_path)
    tiny_runtime(monkeypatch)
    manifests = {}
    for name in ("frequencies", "tokenizer_verification", "model_manifest", "pool_calibration", "cap_calibration"):
        manifests[name] = tmp_path / (name + ".json")
        manifests[name].write_text("{}", encoding="utf-8")
    constructed = []
    def build(config):
        runner = TinyV7Runner(config["arm"], config["seed"])
        constructed.append(runner)
        return runner, {}
    monkeypatch.setattr(training, "build_runner", build)
    monkeypatch.setattr(training.time, "monotonic", lambda: 0.)
    monkeypatch.setattr(evaluation, "preflight_targets", lambda *args, **kwargs: {})
    monkeypatch.setattr(evaluation, "evaluate_plan", fake_evaluation)
    adam = torch.optim.AdamW
    optimizer_parameters = []
    def optimizer(parameters, **kwargs):
        parameters = list(parameters)
        expected = [p for p in constructed[-1].writer.parameters() if p.requires_grad]
        assert [id(p) for p in parameters] == [id(p) for p in expected]
        assert all(any(p is q for p in parameters) for q in constructed[-1].writer.readout_gate.parameters())
        optimizer_parameters.append(len(parameters))
        return adam(parameters, **kwargs)
    monkeypatch.setattr(torch.optim, "AdamW", optimizer)
    def run(out, extras=(), chosen_arm=arm):
        args = argv(paths, out, chosen_arm) + ["--protocol", str(protocol), "--model", "tiny"]
        for name, path in manifests.items():
            args += ["--" + name.replace("_", "-"), str(path)]
        training.main(args + list(extras))
    continuous, paused = tmp_path / "continuous", tmp_path / "paused"
    run(continuous)
    run(paused, ["--stop-after-updates", "1"])
    preserved = {name: (paused / name).read_bytes() for name in ("initial.pt", "method_contract.json", "config.json")}
    checkpoint = paused / "step_000001.pt"
    with pytest.raises(ValueError, match="saved execution config"):
        run(paused, ["--resume", str(checkpoint)], "X" if arm == "R" else "R")
    run(paused, ["--resume", str(checkpoint)])
    assert all((paused / name).read_bytes() == content for name, content in preserved.items())
    a = torch.load(continuous / "final.pt", weights_only=False)
    b = torch.load(paused / "final.pt", weights_only=False)
    assert a["schema"] == b["schema"] == training.SCHEMA != v6.SCHEMA
    assert a["step"] == b["step"] == 9 and a["readout_arm"] == b["readout_arm"] == arm
    assert a["ledger"]["question_exposures"] == b["ledger"]["question_exposures"] == 36
    assert training.tensor_hash(a["writer"].items()) == training.tensor_hash(b["writer"].items())
    assert torch.equal(a["rng"]["torch"], b["rng"]["torch"]) and a["rng"]["python"] == b["rng"]["python"]
    for pid, values in a["optimizer"]["state"].items():
        for name, value in values.items():
            assert torch.equal(value, b["optimizer"]["state"][pid][name])
    assert all(a["ledger"][k] == b["ledger"][k] for k in a["ledger"] if k != "selection")
    assert a["ledger"]["selection"]["best_step"] == b["ledger"]["selection"]["best_step"] == 9
    assert [r["eligible"] for r in b["ledger"]["selection"]["history"]] == [False]*8 + [True]
    assert all(count == optimizer_parameters[0] for count in optimizer_parameters)
    contract = b["method_contract"]
    assert contract["schema"] == training.SCHEMA and contract["soft_read_training"] is False
    assert contract["protocol"]["sha256"] == training.file_sha(protocol)
    assert contract["input_files"]["protocol"] == contract["protocol"]
    assert contract["writer_initialization"]["v7_full_sha256"] == contract["initial_writer_sha256"]
    assert contract["validation"]["condition"] == contract["training_condition"] == "normal"
    assert any(name.startswith("readout_gate.") for name in b["writer"])
    training_rows = list(training.read_jsonl(paused / "train.jsonl"))
    assert [r["step"] for r in training_rows] == list(range(1, 10))
    assert all(len(r["questions"]) == 4 and r["last_write_diagnostics"] == r["questions"][-1]["write_diagnostics"] for r in training_rows)
    assert all(r["gate"]["matched_read_positions"] > 0 for r in training_rows)
    assert all(json.loads(path.read_text())["schema"] == training.VALIDATION_SCHEMA
               for path in (paused / "validation").glob("*/summary.json"))
    early_a = json.loads((continuous / "first_500_updates.json").read_text())
    early_b = json.loads((paused / "first_500_updates.json").read_text())
    assert early_a["by_kind"] == early_b["by_kind"]
    assert early_a["observed_updates"] == early_b["observed_updates"] == 9
    assert early_b["status"] == "partial" and early_b["readout_arm"] == arm
    with pytest.raises(ValueError, match="unsafe rewind"):
        run(paused, ["--resume", str(checkpoint)])
    protocol.write_text("changed protocol\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contract differs"):
        run(paused, ["--resume", str(paused / "step_000009.pt")])


def test_checkpoint_cannot_restore_v6_architecture_and_init_provenance_is_checked(tmp_path):
    runner = TinyV7Runner("X")
    optimizer = torch.optim.AdamW(runner.writer.parameters(), lr=3e-4)
    contract = {"schema": training.SCHEMA, "arm": "X"}
    path = tmp_path / "state.pt"
    saved = training.save_checkpoint(path, runner, optimizer, contract=contract, cursor=0,
                                     ledger={"attempted_updates": 0})
    saved["schema"] = v6.SCHEMA
    torch.save(saved, path)
    with pytest.raises(ValueError, match="architecture"):
        training.restore_checkpoint(path, runner, optimizer, contract)
    assert training.initialization_receipt(runner)["all_v6_tensors_preserved"]
    runner.memory.initialization_receipt["v6_common_sha256"] = "changed"
    with pytest.raises(ValueError, match="initialization"):
        training.initialization_receipt(runner)


def test_source_receipt_includes_v7_family_and_frozen_gate_dependencies(tmp_path, monkeypatch):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    names = ("train_v7_curriculum.py", "v7_runtime.py", "v7_budget.py", "eval_v7_campaign.py",
             "v6_single_gate_runtime.py", "v6_rolling_gate_runtime.py", "v7_full_frequency.py",
             "v7_curriculum_inputs.py", "prepare_v7_curriculum_inputs.py")
    for name in names:
        (scripts / name).write_text("# " + name + "\n", encoding="utf-8")
    monkeypatch.setattr(training, "ROOT", tmp_path)
    monkeypatch.setattr(v6, "source_fingerprints", lambda: {"src/frozen.py": "frozen-hash"})
    result = training.source_fingerprints()
    assert result["src/frozen.py"] == "frozen-hash"
    for name in names:
        assert result["scripts/" + name] == training.file_sha(scripts / name)


def test_runtime_generation_guard_uses_full_v7_fingerprint_without_global_patch(monkeypatch):
    import v7_runtime as runtime
    from v6_single_gate_runtime import SingleGateRunner
    state = runtime.V7State(owner="content_only")
    state.masks[(0, 1)] = torch.zeros(4096)
    # Interior changes disappear from Tensor repr, which is why the old V5
    # fingerprint is insufficient for newly added tensor containers.
    old_repr = repr(state.masks)
    old_v5 = v5.state_fingerprint(state)
    runner = object.__new__(runtime.V7Runner)
    original_fingerprint = v5.state_fingerprint
    def mutate(self, state, question, limit=256):
        state.masks[(0, 1)][2000] = 1.
        return {"text": "Answer: red", "completed": True}
    monkeypatch.setattr(SingleGateRunner, "generate_question", mutate)
    with pytest.raises(RuntimeError, match="V7 memory state"):
        runner.generate_question(state, "question")
    assert repr(state.masks) == old_repr and v5.state_fingerprint(state) == old_v5
    assert v5.state_fingerprint is original_fingerprint
    def unchanged(self, state, question, limit=256):
        return {"text": "Answer: red", "completed": True, "memory_readonly": True}
    monkeypatch.setattr(SingleGateRunner, "generate_question", unchanged)
    assert runner.generate_question(state, "question")["memory_readonly"]
