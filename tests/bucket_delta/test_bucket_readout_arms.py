"""Arm-specific supervision and denominators over exactly shared examples."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import torch

from bucket_fixture import CharacterTokenizer
from looped_delta_ngram.qwen8b.bucket_delta.data import resolve_questions, target_tokens_for_arm
from looped_delta_ngram.common.text import DIRECT_INSTRUCTION, encode_target, question_prompt, target_text
from looped_delta_ngram.qwen8b.bucket_delta.training import load_run_config, train_update
from test_bucket_batch_training import mixed_batch, raw_batch


class ObjectiveRunner:
    """Independent scalar objective verifies the training denominator algebra."""
    def __init__(self, arm):
        self.readout_arm = arm
        self.memory = torch.nn.Linear(1, 1, bias=False)
        self.memory.weight.data.fill_(.5)
        base = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)
        self.backbone = SimpleNamespace(base=base, tokenizer=CharacterTokenizer())
        self.seen = []

    def qa_layout(self, question):
        t = self.backbone.tokenizer
        return encode_target(t, question_prompt(t, question["question"], arm=self.readout_arm),
                             target_text(question, arm=self.readout_arm), arm=self.readout_arm)

    def loss(self, record):
        ids = self.qa_layout(record["question"])["target_ids"]
        target = torch.tensor(ids, dtype=torch.float32) / 100
        self.seen.append(record["id"])
        return SimpleNamespace(loss_sum=((self.memory.weight[0, 0] - target) ** 2).sum(),
                               target_tokens=len(ids), metrics={})

    def reset_write_metrics(self):
        return None

    def write_metrics(self):
        return {}


def test_x_is_bare_canonical_answer_with_complete_eos_supervision():
    t = CharacterTokenizer()
    q = {"question": "How many?", "answer": "7.", "needs_recall": True, "recall": ["There are seven."]}
    prompt = question_prompt(t, q["question"], arm="X")
    assert prompt == DIRECT_INSTRUCTION + q["question"] + "\nassistant:"
    assert target_text(q, arm="X") == "7"
    encoded = encode_target(t, prompt, target_text(q, arm="X"), arm="X")
    assert encoded["target_ids"] == [ord("7"), t.eos_token_id]
    assert encoded["loss_denominator"] == 2 and encoded["loss_mask"] == [1, 1]
    assert "Recall:" not in prompt and "Answer:" not in prompt


@pytest.mark.parametrize("arm", ["R", "X"])
def test_training_uses_this_arms_full_batch_denominator_and_same_question_order(arm):
    record = mixed_batch()
    runners = {name: ObjectiveRunner(name) for name in ("R", "X")}
    record["target_tokens_by_arm"] = {name: sum(len(r.qa_layout(row["question"])["target_ids"])
        for row in resolve_questions(record)) for name, r in runners.items()}
    assert record["target_tokens_by_arm"]["R"] > record["target_tokens_by_arm"]["X"]
    actual = runners[arm]
    expected = deepcopy(actual)
    examples = list(resolve_questions(record))
    losses = [expected.loss(row) for row in examples]
    denominator = sum(value.target_tokens for value in losses)
    objective = sum(value.loss_sum for value in losses) * record["loss_weight"] / denominator
    objective.backward()
    expected_grad = expected.memory.weight.grad.clone()
    opt = torch.optim.SGD(actual.memory.parameters(), lr=.01)
    measured = train_update(actual, opt, record, gradient_clip=100)
    assert measured["target_tokens"] == record["target_tokens_by_arm"][arm] == denominator
    assert measured["readout_arm"] == arm and measured["question_exposures"] == 4
    assert measured["objective"] == pytest.approx(float(objective.detach()))
    torch.testing.assert_close(actual.memory.weight.grad, expected_grad)
    assert actual.seen == [row["id"] for row in examples]


def test_x_rejects_legacy_r_count_before_forward_and_optimizer_mutation():
    runner = ObjectiveRunner("X")
    record = mixed_batch()
    record["target_tokens"] = 100
    opt = torch.optim.AdamW(runner.memory.parameters(), lr=.01)
    before = runner.memory.weight.clone()
    with pytest.raises(ValueError, match="R target_tokens cannot be used for X"):
        train_update(runner, opt, record)
    assert not runner.seen and not opt.state
    torch.testing.assert_close(runner.memory.weight, before)


def test_count_labels_do_not_cross_arms_and_raw_count_is_shared():
    assert target_tokens_for_arm({"kind": "qa", "target_tokens": 9}, "R") == 9
    assert target_tokens_for_arm({"kind": "qa", "target_tokens": 2, "target_tokens_arm": "X"}, "X") == 2
    assert target_tokens_for_arm({"kind": "qa", "target_tokens_by_arm": {"R": 9, "X": 2}}, "X") == 2
    with pytest.raises(ValueError, match="readout arm"):
        target_tokens_for_arm({"kind": "qa", "readout_arm": "R"}, "X")
    record = raw_batch()
    record["target_tokens"] = 12
    assert target_tokens_for_arm(record, "R") == target_tokens_for_arm(record, "X") == 12


def config_file(tmp_path, **values):
    config = {"schema": "bucket_delta_run", "model_path": "model", "pool_calibration": "pool.pt",
              "frequencies": "freq.json", "schedule": "schedule.jsonl", "require_8b": False, **values}
    if not config["require_8b"] and "cap_calibration" not in config:
        config.setdefault("memory", {"cap_max": 32., "cap_frequency_scale": .32})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_arm_is_explicit_in_loaded_config_with_backward_compatible_r_default(tmp_path):
    assert load_run_config(config_file(tmp_path))["readout_arm"] == "R"
    assert load_run_config(config_file(tmp_path, readout_arm="X"))["readout_arm"] == "X"
    with pytest.raises(ValueError, match="arm"):
        load_run_config(config_file(tmp_path, readout_arm="invalid"))


def test_formal_config_requires_measured_caps_and_rejects_conflicting_explicit_values(tmp_path):
    with pytest.raises(ValueError, match="requires cap_calibration"):
        load_run_config(config_file(tmp_path, require_8b=True))
    cap = tmp_path / "cap.json"
    cap.write_text(json.dumps({"c_max": 40., "epsilon": .4}), encoding="utf-8")
    loaded = load_run_config(config_file(tmp_path, require_8b=True, cap_calibration=str(cap)))
    assert loaded["memory"]["cap_max"] == 40 and loaded["memory"]["cap_frequency_scale"] == .4
    with pytest.raises(ValueError, match="differs from bound calibration"):
        load_run_config(config_file(tmp_path, require_8b=True, cap_calibration=str(cap), memory={"cap_max": 32.}))
