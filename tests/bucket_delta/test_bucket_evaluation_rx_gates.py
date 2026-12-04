import copy

import pytest
import torch

from looped_delta_ngram.qwen8b.bucket_delta.evaluation import evaluate_records, score_answer
from bucket_cases import build_controlled_probe
from looped_delta_ngram.common.text import encode_target, target_text, question_prompt
from test_bucket_evaluation import FakeRunner, record


class XRunner(FakeRunner):
    readout_arm = "X"

    def generate(self, state, question, *, max_new_tokens):
        self.generations += 1
        return {"text": "PARIS", "token_ids": [3, 2], "stopped_on_eos": True}


def test_x_uses_bare_target_and_frozen_x_scoring_without_fake_recall_probe():
    sample = record()
    sample["question"]["kind"] = "memory"
    sample["stratum"] = "controlled_relation_time/memory"
    sample["probes_by_arm"] = {"R": sample["probes"], "X": []}
    runner = XRunner()
    rows, summary = evaluate_records(runner, [sample], expected_strata=[sample["stratum"]])
    target = target_text(sample["question"], arm="X")
    assert target == "Paris" and "Recall" not in target and "Answer:" not in target
    probe = rows[0]["probes"][0]
    assert probe["kind"] == "answer_first_token" and probe["target_char_start"] == 0
    assert rows[0]["recall_probe_status"] == "not_applicable_to_bare_answer_X"
    assert summary["readout_arm"] == summary["scoring"]["readout_arm"] == "X"
    assert summary["scoring"]["strict_macro"] == 1
    assert summary["scoring"]["lenient_macro"] == 1
    assert summary["query_norm_summary"]["recall_probe"]["positions"] == 0
    assert rows[0]["key_query_alignment"]["reason"] == "X_has_no_Recall_probe"
    assert rows[0]["teacher_forced"]["target_tokens"] == 6  # Five characters and EOS.


def test_x_does_not_reuse_legacy_r_character_annotations():
    rows, summary = evaluate_records(XRunner(), [record()], generate=False)
    assert rows[0]["probes"][0]["name"] == "answer_first_token"
    assert not summary["probes_by_measured_support_write"]
    sample = record()
    sample["probes_by_arm"] = {"X": sample["probes"]}
    with pytest.raises(ValueError, match="no Recall"):
        evaluate_records(XRunner(), [sample], generate=False)


def test_x_parser_is_not_wrapped_with_r_answer_prefix():
    direct = score_answer("Paris", "Paris", arm="X")
    prefixed = score_answer("Answer: Paris", "Paris", arm="X")
    assert direct["strict_answer_correct"] and direct["exact"]
    assert not prefixed["strict_answer_correct"] and not prefixed["exact"]
    assert prefixed["lenient_answer_correct"]  # The frozen lenient parser is shared.
    assert not score_answer("Paris", "Paris", arm="X", completed=False)["lenient_answer_correct"]


def test_explicit_eval_arm_cannot_disagree_with_runner():
    with pytest.raises(ValueError, match="agree"):
        evaluate_records(XRunner(), [record()], arm="R")


class NormRunner(FakeRunner):
    def _forward(self, state, ids):
        output, read = super()._forward(state, ids)
        read.hits.fill_(False)
        read.hits[3] = bool(state)
        norms = torch.tensor([[.2, .4]]).expand(len(ids), 2).clone()
        norms[3] = torch.tensor([.3, .4])
        read.diagnostics["query_norms"] = norms
        return output, read


def test_joint_perhead_norms_prompt_hits_target_probe_and_named_groups():
    sample = record()
    sample["question"].update(kind="memory", memory_role="retain", query={"time": 2022})
    sample["family"] = "controlled_relation_time"
    sample.update(build_controlled_probe(sample, {"family": "controlled_relation_time", "split": "val"}))
    rows, summary = evaluate_records(NormRunner(), [sample], generate=False)
    probe = rows[0]["probes"][0]
    assert probe["read"]["query_head_norms"] == pytest.approx([.2, .4])
    assert "read_gates" not in probe["read"]
    assert probe["read"]["query_joint_norm"] == pytest.approx(.2 ** .5)
    for group in ("year", "retain"):
        values = summary["query_norms_by_group"][group]
        assert values["prompt_hits"]["per_head_mean"] == pytest.approx([.3, .4])
        assert values["prompt_hits"]["joint_mean"] == pytest.approx(.5)
        assert values["full_target"]["per_head_mean"] == pytest.approx([.2, .4])
        assert values["recall_probe"]["per_head_mean"] == pytest.approx([.2, .4])
    assert summary["query_norms_by_kind"]["memory"]["questions"] == 1
    assert summary["query_norms_by_group"]["latest"]["questions"] == 0


@pytest.mark.parametrize("kind,family,expected", [("absent", "babi_qa1", {"absent", "babi"}),
    ("common", "babi_qa2", {"common", "babi"})])
def test_grouping_controls_uses_actual_metadata(kind, family, expected):
    sample = record()
    sample["question"].update(kind=kind, needs_recall=False, recall=[])
    sample.update(family=family, probes=[])
    rows, summary = evaluate_records(NormRunner(), [sample], generate=False)
    assert set(rows[0]["query_groups"]) == expected
    for group in expected:
        by_group = summary["query_norms_by_kind"] if group in ("absent", "common") else summary["query_norms_by_group"]
        assert by_group[group]["prompt_hits"]["positions"] == 1
