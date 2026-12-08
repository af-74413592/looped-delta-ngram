import copy
import hashlib
from pathlib import Path

import pytest
import torch

from looped_delta_ngram.common import scoring
from looped_delta_ngram.qwen8b.bucket_delta.evaluation import evaluate_records, score_answer
from test_bucket_evaluation import FakeRunner, record


@pytest.mark.parametrize("text,strict,lenient", [
    ("Answer: Paris", True, True), ("Paris", False, True),
    ("Answer: Lyon\nAnswer: PARIS\nextra", False, True),
    ("Recall:\n fact\nAnswer: Paris", True, True),
    ("invented prefix\nAnswer: Paris", False, True),
    ("Answer: the city of Paris", False, False),
])
def test_historical_primary_scoring_and_eos(text, strict, lenient):
    score = score_answer(text, "Paris", completed=True)
    assert score["strict_answer_correct"] == strict
    assert score["lenient_answer_correct"] == lenient
    unfinished = score_answer(text, "Paris", completed=False)
    assert not unfinished["strict_answer_correct"] and not unfinished["lenient_answer_correct"]


def test_alias_extension_does_not_relabel_historical_primary_score():
    result = score_answer("Answer: NYC", "New York City", aliases=["NYC", "New York"])
    assert result["alias_lenient_answer_correct"] and result["alias_strict_answer_correct"]
    assert not result["lenient_answer_correct"] and not result["strict_answer_correct"]
    result = score_answer("NYC", "New York City", aliases=["NYC"], completed=False)
    assert not result["alias_lenient_answer_correct"]


def test_both_alias_field_names_are_explicitly_validated_and_combined():
    sample = record()
    sample["question"].update(answer="New York City", answer_aliases=["NYC"], aliases=["Paris"])
    rows, summary = evaluate_records(FakeRunner(), [sample])
    score = rows[0]["generation"]
    assert score["accepted_answers"] == ["New York City", "NYC", "Paris"]
    assert score["alias_lenient_answer_correct"] and not score["lenient_answer_correct"]
    sample["question"]["aliases"] = "Paris"
    runner = FakeRunner()
    with pytest.raises(ValueError, match="aliases"):
        evaluate_records(runner, [sample])
    assert runner.writes == 0


def test_registered_macro_equal_strata_and_not_micro_and_plan_complete():
    runner = FakeRunner()
    records = [record(str(i)) for i in range(4)]
    for i, sample in enumerate(records):
        sample["stratum"] = "a/memory" if i < 3 else "b/memory"
        sample["question"]["kind"] = "memory"
        if i == 3:
            sample["question"].update(answer="New York", answer_aliases=["Paris"])
    plan = {"items": [{"id": s["id"], "stratum": s["stratum"]} for s in records],
            "strata": ["a/memory", "b/memory"]}
    rows, summary = evaluate_records(runner, records, scoring_plan=plan)
    assert summary["scoring"]["lenient_macro"] == .5
    assert summary["scoring"]["alias_lenient_macro"] == 1
    assert summary["lenient_accuracy"] == .75
    with pytest.raises(ValueError, match="omitted"):
        evaluate_records(runner, records[:-1], scoring_plan=plan)


def test_no_registered_plan_has_no_primary_macro():
    sample = record()
    sample["stratum"] = "a/memory"
    sample["question"]["kind"] = "memory"
    _, summary = evaluate_records(FakeRunner(), [sample])
    assert summary["scoring"]["lenient_macro"] is None
    assert summary["scoring"]["normalized_em_macro"] is None
    assert summary["scoring"]["primary_metric"] == "normalized_em_macro"
    assert summary["scoring"]["checkpoint_policy"] == "fixed_endpoint"
    assert "selection_eligible" not in summary["scoring"]


def test_registered_teacher_forcing_checks_occurrences_but_has_no_macro():
    sample = record()
    sample["stratum"] = "a/memory"
    sample["question"]["kind"] = "memory"
    plan = {"items": [{"id": sample["id"], "stratum": sample["stratum"]}], "strata": ["a/memory"]}
    _, summary = evaluate_records(FakeRunner(), [sample], generate=False, scoring_plan=plan)
    assert summary["scoring"]["plan_occurrences_verified"]
    assert summary["scoring"]["lenient_macro"] is None
    assert summary["scoring"]["normalized_em_macro"] is None
    assert summary["scoring"]["primary_metric"] == "normalized_em_macro"
    assert summary["scoring"]["checkpoint_policy"] == "fixed_endpoint"
    assert "selection_eligible" not in summary["scoring"]


def test_probe_actual_prediction_position_and_prompt_only_hits():
    class PositionRunner(FakeRunner):
        def _forward(self, state, ids):
            output, read = super()._forward(state, ids)
            read.hits.fill_(False)
            read.hits[3] = bool(state)  # Entity in public prompt; no target hit.
            coordinate = torch.arange(len(ids)).float() / 1000
            read.diagnostics["query_norms"] = torch.stack((coordinate, 2 * coordinate), -1)
            return output, read
    runner = PositionRunner()
    rows, summary = evaluate_records(runner, [record()], generate=False)
    row, probe = rows[0], rows[0]["probes"][0]
    expected_position = len(runner.forwards[0][1]) - row["teacher_forced"]["target_tokens"] + probe["token_index"]
    assert probe["read"]["prediction_position"] == expected_position
    assert probe["read"]["query_head_norms"] == pytest.approx([expected_position / 1000, expected_position / 500])
    assert probe["read"]["query_joint_norm"] == pytest.approx(expected_position / 1000 * 5**.5)
    assert row["read"]["target"]["query_joint_norm_hit_mean"] is None
    assert row["read"]["prompt"]["query_joint_norm_hit_mean"] == pytest.approx(.003 * 5**.5)
    assert summary["read_by_scope"]["prompt"]["hit_positions"] == 1
    assert summary["read_by_scope"]["all"]["query_joint_norm_hit_mean"] == pytest.approx(.003 * 5**.5)


def test_write_diagnostics_reach_evaluation_without_accumulating_worlds():
    class Logged(FakeRunner):
        def reset_write_metrics(self):
            self.events = 0
        def write_sources(self, blocks):
            self.events += 17
            return super().write_sources(blocks)
        def write_metrics(self):
            return {"events": self.events, "beta_mean": [.5, .6]}
    rows, _ = evaluate_records(Logged(), [record("a"), record("b")], generate=False)
    assert [row["write"]["events"] for row in rows] == [17, 17]
    assert rows[0]["write"]["beta_mean"] == [.5, .6]
