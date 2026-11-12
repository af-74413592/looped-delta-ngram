"""CPU tests for frozen-stream V6 supervision and exact continuation."""
import copy
import json
from pathlib import Path
import random
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_v6_curriculum as training
import train_v5_curriculum as v5
import eval_v5_curriculum as eval_v5
import eval_v6_readout as evaluation
import v6_readout_contract as readout
from test_v5_curriculum_training import TinyPilot, Tokenizer, world, worlds, write_dataset
from looped_delta_ngram.memory.v4 import V4Memory


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class TinyRunner(v5.CurriculumRunner):
    def __init__(self, arm="R", seed=17):
        torch.manual_seed(seed)
        pilot = TinyPilot()
        pilot.base = torch.nn.Linear(1, 1).requires_grad_(False)
        memory = V4Memory.from_m1(pilot.mem.W1, pilot.tokenizer, c_max=2., epsilon=.02, idf_enabled=False)
        super().__init__(pilot, memory, cache_sources=8, pooling="block")
        self.readout_arm = arm

    def prompt_text(self, question):
        return readout.question_prompt(self.pilot.tokenizer, question, arm=self.readout_arm)

    def target_encoding(self, question):
        return readout.encode_target(self.pilot.tokenizer, self.prompt_text(question["question"]),
            readout.target_text(question, arm=self.readout_arm), arm=self.readout_arm, eos_token_id=self.pilot.eos)

    def close(self):
        pass


def inputs(tmp_path, monkeypatch):
    data = worlds()
    dataset = tmp_path / "worlds.jsonl"
    write_dataset(dataset, data)
    stages = {"schema": v5.CURRICULUM_SCHEMA, "questions_per_update": 4,
        "stages": [{"name": f"level_{i}", "max_difficulty": min(i, 7), "updates": 1,
            "questions_per_update": 4, "warmup": i < 8, "replay_fraction": .25,
            "kind_weights": {"memory": 1.} if i < 8 else {"memory": .6, "common": .2, "absent": .2}}
            for i in range(9)]}
    schedule = v5.make_schedule(data, stages, 17)
    plan = {"counts": eval_v5.VAL_COUNTS, "plan_sha256": "fixed-plan"}
    paths = {"dataset": dataset}
    for name, value in (("curriculum", stages), ("schedule", schedule), ("validation_plan", plan)):
        paths[name] = tmp_path / (name + ".json")
        paths[name].write_text(json.dumps(value), encoding="utf-8")
    monkeypatch.setattr(training, "FROZEN_INPUTS", {name: training.file_sha(path) for name, path in paths.items()})
    monkeypatch.setattr(training, "STAGE_UPDATES", (1,) * 9)
    monkeypatch.setattr(eval_v5, "verify_plan", lambda *args, **kwargs: None)
    return paths, data, schedule


def argv(paths, out, arm="R"):
    result = ["--out", str(out), "--arm", arm]
    for name, path in paths.items():
        result += ["--" + name.replace("_", "-"), str(path)]
    return result


def test_frozen_schedule_is_loaded_not_resampled_and_preserves_source_bytes(tmp_path, monkeypatch):
    paths, _, schedule = inputs(tmp_path, monkeypatch)
    original = paths["schedule"].read_bytes()
    monkeypatch.setattr(v5, "make_schedule", lambda *a, **k: pytest.fail("resampled frozen stream"))
    _, _, loaded, _, receipt = training.load_frozen_inputs(**paths)
    assert loaded == schedule and not receipt["resampled"]
    assert receipt["question_exposures"] == 36 and receipt["updates"] == 9
    assert paths["schedule"].read_bytes() == original
    # Even a semantically equivalent rewrite is not the frozen source bytes.
    paths["schedule"].write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="frozen V5 rerun schedule bytes"):
        training.load_frozen_inputs(**paths)


def test_frozen_schedule_checks_each_selected_question_not_only_metadata(tmp_path, monkeypatch):
    paths, _, schedule = inputs(tmp_path, monkeypatch)
    schedule["entries"][0]["questions"][0]["question_id"] = "unknown"
    paths["schedule"].write_text(json.dumps(schedule), encoding="utf-8")
    training.FROZEN_INPUTS["schedule"] = training.file_sha(paths["schedule"])
    with pytest.raises(ValueError, match="unknown question"):
        training.load_frozen_inputs(**paths)


def test_prepare_only_never_constructs_backbone_or_claims_gpu_preflight(tmp_path, monkeypatch):
    paths, _, _ = inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(training, "build_runner", lambda *a, **k: pytest.fail("loaded model"))
    monkeypatch.setattr(v5, "make_schedule", lambda *a, **k: pytest.fail("resampled"))
    out = tmp_path / "prepared"
    training.main(argv(paths, out, "X") + ["--prepare-only"])
    result = json.loads((out / "summary.json").read_text())
    assert result["status"] == "prepared" and result["arm"] == "X"
    assert result["question_exposures"] == 36 and result["updates"] == 9
    assert not result["weights_loaded"] and not result["gpu_preflight_passed"]
    assert not list(out.glob("*.pt")) and not (out / "schedule.json").exists()


@pytest.mark.parametrize("arm", ["R", "X"])
def test_both_arms_use_full_ce_including_first_answer_token_and_eos(arm):
    runner = TinyRunner(arm)
    sample = world()
    q = sample["questions"][0]
    encoding = runner.target_encoding(q)
    initial = training.tensor_hash(runner.writer.state_dict().items())
    result = training.train_update(runner, torch.optim.SGD(runner.writer.parameters(), lr=.001),
        [(sample, q)], arm=arm, audit_first_token_gradient=True)
    assert result["readout_arm"] == arm and result["all_target_tokens_supervised"]
    assert result["optimization_loss_sum"] == result["full_token_loss_sum"]
    assert result["target_tokens"] == len(encoding["target_ids"])
    assert encoding["target_ids"][-1] == runner.pilot.eos
    assert result["format_ce"]["first_token"]["supervised_tokens"] == 1
    row = result["questions"][0]
    assert row["supervised_first_tokens"] == 1 and row["first_token_writer_gradient_norm"] > 0
    assert row["first_token_is_action_choice"] == (arm == "R")
    assert row["target_has_recall"] == (arm == "R")
    assert row["reference_needs_recall"] is True
    assert not any(key.startswith("action_") for key in row)
    assert training.tensor_hash(runner.writer.state_dict().items()) != initial
    assert all(p.grad is None for p in runner.pilot.base.parameters())
    if arm == "X":
        assert encoding["first_token_text"] == "r"
        assert encoding["format_suffix_indices"] == encoding["recall_newline_indices"] == []


def test_readout_difference_never_changes_initial_writer_bytes():
    r, x = TinyRunner("R"), TinyRunner("X")
    assert training.tensor_hash(r.writer.state_dict().items()) == training.tensor_hash(x.writer.state_dict().items())
    q = world()["questions"][0]
    assert len(r.layout(q)[1]) > len(x.layout(q)[1])
    with pytest.raises(ValueError, match="arm differs"):
        training.train_update(r, torch.optim.SGD(r.writer.parameters(), lr=.001), [(world(), q)], arm="X")


def test_empty_memory_update_preserves_adam_momentum_and_weights():
    runner = TinyRunner("X")
    optimizer = torch.optim.AdamW(runner.writer.parameters(), lr=.001)
    sample = world()
    training.train_update(runner, optimizer, [(sample, sample["questions"][0])], arm="X")
    before_weights = training.tensor_hash(runner.writer.state_dict().items())
    before_optimizer = copy.deepcopy(optimizer.state_dict())
    empty = world(9, blocks=[])
    result = training.train_update(runner, optimizer, [(empty, empty["questions"][0])], arm="X")
    assert result["skipped_no_gradient"] and result["no_gradient_questions"] == 1
    assert training.tensor_hash(runner.writer.state_dict().items()) == before_weights
    for pid, values in before_optimizer["state"].items():
        for name, value in values.items():
            assert torch.equal(value, optimizer.state_dict()["state"][pid][name])


@pytest.mark.parametrize("arm", ["R", "X"])
def test_main_prefix_resume_matches_continuous_and_rejects_other_arm(tmp_path, monkeypatch, arm):
    paths, _, _ = inputs(tmp_path, monkeypatch)
    manifests = {}
    for name in ("frequencies", "tokenizer_verification", "model_manifest", "pool_calibration", "cap_calibration"):
        manifests[name] = tmp_path / (name + ".json")
        manifests[name].write_text("{}", encoding="utf-8")
    monkeypatch.setattr(training, "build_runner", lambda config: (TinyRunner(config["arm"], config["seed"]), {}))
    monkeypatch.setattr(training, "pool_state_receipt", lambda *args: {"kappa_forward": .1, "kappa_backward": .2})
    monkeypatch.setattr(training, "source_fingerprints", lambda: {"test": "fixed-source"})
    monkeypatch.setattr(training.time, "monotonic", lambda: 0.)
    monkeypatch.setattr(evaluation, "preflight_targets", lambda *args, **kwargs: {})
    def evaluate(runner, worlds, plan, out, **kwargs):
        out.mkdir(parents=True)
        training.append(out / "outputs.jsonl", {"step": kwargs["runtime"]["step"]})
        value = {"status": "complete", "split": "val", "readout_arm": runner.readout_arm,
            "full_plan": kwargs["max_difficulty"] is None, "macro_strict_accuracy": .25,
            "macro_selection_accuracy": .5, "plan_sha256": "fixed-plan",
            "writer_sha256": training.tensor_hash(runner.writer.state_dict().items()),
            "outputs_file": "outputs.jsonl", "outputs_sha256": training.file_sha(out / "outputs.jsonl")}
        training.dump(out / "summary.json", value)
        return value
    monkeypatch.setattr(evaluation, "evaluate_plan", evaluate)
    def run(out, extras=(), chosen_arm=arm):
        args = argv(paths, out, chosen_arm) + ["--model", "tiny"]
        for name, path in manifests.items():
            args += ["--" + name.replace("_", "-"), str(path)]
        training.main(args + list(extras))
    continuous, paused = tmp_path / "continuous", tmp_path / "paused"
    run(continuous)
    run(paused, ["--stop-after-updates", "1"])
    preserved = {name: (paused / name).read_bytes() for name in ("initial.pt", "method_contract.json", "config.json")}
    checkpoint = paused / "step_000001.pt"
    assert json.loads((paused / "summary.json").read_text())["status"] == "interrupted"
    with pytest.raises(ValueError, match="saved execution config"):
        run(paused, ["--resume", str(checkpoint)], "X" if arm == "R" else "R")
    run(paused, ["--resume", str(checkpoint)])
    assert all((paused / name).read_bytes() == content for name, content in preserved.items())
    a = torch.load(continuous / "final.pt", weights_only=False)
    b = torch.load(paused / "final.pt", weights_only=False)
    assert a["schema"] == b["schema"] == training.SCHEMA
    assert a["step"] == b["step"] == 9 and a["readout_arm"] == b["readout_arm"] == arm
    assert training.tensor_hash(a["writer"].items()) == training.tensor_hash(b["writer"].items())
    assert torch.equal(a["rng"]["torch"], b["rng"]["torch"]) and a["rng"]["python"] == b["rng"]["python"]
    for pid, values in a["optimizer"]["state"].items():
        for name, value in values.items():
            assert torch.equal(value, b["optimizer"]["state"][pid][name])
    for key in a["ledger"]:
        if key != "selection":
            assert a["ledger"][key] == b["ledger"][key]
    assert a["ledger"]["selection"]["best_step"] == b["ledger"]["selection"]["best_step"] == 9
    assert json.loads((paused / "summary.json").read_text())["status"] == "complete"
    assert [r["step"] for r in training.read_jsonl(paused / "train.jsonl")] == list(range(1, 10))
    # A valid historical checkpoint cannot rewind an already advanced log.
    with pytest.raises(ValueError, match="unsafe rewind"):
        run(paused, ["--resume", str(checkpoint)])


def test_checkpoint_restore_rejects_changed_input_contract(tmp_path):
    runner = TinyRunner("X")
    optimizer = torch.optim.AdamW(runner.writer.parameters(), lr=3e-4)
    contract = {"arm": "X", "frozen": "original"}
    path = tmp_path / "state.pt"
    training.save_checkpoint(path, runner, optimizer, contract=contract, cursor=0, ledger={"attempted_updates": 0})
    with pytest.raises(ValueError, match="contract differs"):
        training.restore_checkpoint(path, runner, optimizer, {**contract, "frozen": "changed"})


@pytest.mark.parametrize("arm", ["R", "X"])
def test_real_tiny_qwen_runtime_memory_path_and_recomputation_gradients(arm):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from looped_delta_ngram.model.frozen_qwen import FrozenQwenPilot
    from looped_delta_ngram.memory.v6 import V6Config, V6Memory
    from looped_delta_ngram.memory.v4 import TokenNormalizer
    from looped_delta_ngram.memory.excess_attention import AttentionSumCapture
    from looped_delta_ngram.memory.bidirectional_attention import BidirectionalExcessAttentionPool
    from v6_runtime import V6Runner
    torch.manual_seed(19)
    config = Qwen3Config(vocab_size=256, hidden_size=16, intermediate_size=24,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        max_position_embeddings=1024, attention_dropout=0., bos_token_id=1, eos_token_id=0)
    config._attn_implementation = "sdpa"
    base = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
    results = []
    for recompute in (False, True):
        pilot = FrozenQwenPilot(copy.deepcopy(base), Tokenizer(), "cpu", qa_checkpointing=recompute)
        memory = V6Memory(V6Config(hidden_size=16, row_dim=16, writer_width=8, head_dim=2,
            seed=17, c_max=2., epsilon=.02, idf_enabled=False), TokenNormalizer(pilot.tokenizer))
        memory.W1.add_module("excess_pool", BidirectionalExcessAttentionPool(torch.zeros(128, 128), .1, .2))
        capture = AttentionSumCapture(pilot.base.model, expected_layers=2, expected_query_heads=4, expected_kv_heads=2)
        runner = V6Runner(pilot, memory, arm=arm, attention_capture=capture, cache_sources=4)
        try:
            assert not hasattr(pilot, "mem")
            # Exact empty-memory parity uses the same native forward boundary.
            ids = pilot.ids("The key is red.")
            with torch.no_grad():
                native, _ = pilot.run_base(pilot.embeddings(ids))
                empty, _ = pilot.run_base(pilot.embeddings(ids), residual=runner.native(runner.empty(), ids))
            assert torch.equal(native, empty)
            assert not pilot.base.model.layers[1]._forward_pre_hooks
            sample = world(blocks=["The key is red.", "The spare key is blue."])
            q = sample["questions"][0]
            state = runner.write_world(sample)
            assert runner.encoder_calls == 2 and runner.memory_encoder_calls == 1
            assert not runner.last_attention.requires_grad and runner.last_attention.ndim == 3
            loss = runner.question_loss(state, q)
            named = [(n, p) for n, p in runner.writer.named_parameters() if p.requires_grad]
            gradients = torch.autograd.grad(loss.loss_sum, [p for _, p in named], allow_unused=True)
            grads = {name: value for (name, _), value in zip(named, gradients)}
            assert grads["excess_pool.rho_forward"] is not None
            assert grads["excess_pool.rho_backward"] is not None
            assert all(torch.isfinite(g).all() for g in gradients if g is not None)
            assert all(p.grad is None and not p.requires_grad for p in pilot.base.parameters())
            assert not pilot.base.model.layers[1]._forward_pre_hooks
            results.append((float(loss.loss_sum.detach()), grads))
            # Ordinary cached generation keeps the memory read-only.
            generated = runner.generate_question(state.detach(), q["question"], limit=3)
            assert generated["memory_readonly"] and generated["provided_action_prefix"] == ""
        finally:
            runner.close()
        assert not pilot.base.model._forward_hooks and not pilot.base.model._forward_pre_hooks
    assert results[0][0] == results[1][0]
    for name in results[0][1]:
        a, b = results[0][1][name], results[1][1][name]
        if a is None or b is None:
            assert a is b is None
        else:
            torch.testing.assert_close(a, b, rtol=0, atol=0)
