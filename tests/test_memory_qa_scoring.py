import copy
import itertools
from pathlib import Path
import sys

import pytest

from looped_delta_ngram.memory_qa_scoring import (
    V75_VALIDATION_COUNTS, V75_VALIDATION_STRATA, policy_contract, policy_sha256,
    score_output, score_row, summarize_outputs,
)


def row(identifier, kind, text, answer="Paris", completed=True):
    return {"id": identifier, "stratum": "family/" + kind,
            "reference": {"kind": kind, "answer": answer, "needs_recall": kind == "memory"},
            "generation": {"text": text, "completed": completed}}


def test_shared_lenient_reuses_historical_v7_parser_and_strict_diagnostics(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v7_readout
    texts = ["Paris", "Answer: Paris", "Recall:\nParis is recorded.\nAnswer: Paris",
             "Recall: Paris is recorded.\nAnswer: Paris", "Answer: wrong\nAnswer: Paris",
             "Answer: Paris\nextra commentary", "Recall:\nParis", "", "Answer:",
             "Answer: 7.", "7.", "Answer: U.S.", "Answer: 3.14.", "answer: Paris",
             "Recall:\r\n Paris\r\nAnswer:  PARIS  ", "  Answer: Paris\n",
             "Paris is recorded.\nAnswer: Paris"]
    keys = ("strict_answer_correct", "loose_completed_answer_correct", "field_answer_correct",
            "format_valid", "unique_final_answer", "loose_answer_field")
    for arm, text, completed, answer in itertools.product(("R", "X"), texts, (True, False), ("Paris", "7", "U.S.", "3.14")):
        actual = score_output(text, completed, answer, arm=arm)
        old = v7_readout.score_output(text, completed, answer, arm=arm, kind="common", needs_recall=False)
        assert {k: actual[k] for k in keys} == {k: old[k] for k in keys}
        other = score_output(text, completed, answer, arm="X" if arm == "R" else "R")
        assert actual["lenient_answer_correct"] == other["lenient_answer_correct"]


@pytest.mark.parametrize("text", [
    "Answer: wrong\nAnswer: Paris", "Answer: Paris\nextra commentary",
    "Recall: inline support\nAnswer: Paris",
    "Paris is recorded.\nAnswer: Paris",
])
def test_lenient_keeps_historical_duplicate_trailing_and_inline_recall_behavior(text):
    for arm in ("R", "X"):
        score = score_output(text, True, "Paris", arm=arm)
        assert score["lenient_answer_correct"]
        assert not score["strict_answer_correct"]
    if text.startswith("Answer: wrong"):
        assert score["duplicate_answer_lines"]
    if text.endswith("extra commentary"):
        assert score["trailing_text_after_answer"]


@pytest.mark.parametrize("text", [
    "Recall:  \nParis is recorded.\nAnswer: Paris",
    "Recall:\t \r\nParis is recorded.  \r\n\r\nAnswer:  \r\n\r\nParis",
    "Answer: \n\n  Paris",
])
def test_horizontal_header_padding_and_split_final_answer_are_valid(text):
    for arm in ("R", "X"):
        score = score_output(text, True, "Paris", arm=arm)
        assert score["strict_answer_correct"] is (arm == "R")
        assert score["answer_field"] == ("Paris" if arm == "R" else text.replace("\r\n", "\n"))
        assert score["loose_answer_field"] == "Paris"
        assert score["lenient_answer_correct"] and score["normalized_em"]
        assert not score["trailing_text_after_answer"]
        partial = score_output(text, False, "Paris", arm=arm)
        assert not any(partial[k] for k in ("strict_answer_correct", "lenient_answer_correct", "normalized_em"))


def test_split_answer_extracts_before_normalizing():
    text = "Recall:  \nThe milk was placed in the refrigerator.  \n\nAnswer:  \nIn the refrigerator."
    score = score_output(text, True, "In the refrigerator", arm="R")
    assert score["format_valid"] and score["unique_final_answer"]
    assert score["loose_answer_field"] == "In the refrigerator."
    assert not score["strict_answer_correct"] and not score["lenient_answer_correct"]
    assert score["normalized_em"]


@pytest.mark.parametrize(("text", "extracted", "duplicate", "trailing"), [
    ("Recall:  \n\nAnswer:\nParis", "Paris", False, False),
    ("Recall:  \nRecall: \t\nAnswer: Paris", "Paris", False, False),
    ("Recall: Paris\nAnswer:\nParis", "Paris", False, False),
    ("Answer:\nParis\nextra", "Paris", False, True),
    ("Answer:\nAnswer:\nParis", "Paris", True, False),
    ("Answer:\n\nRecall:\nParis", "", False, True),
    ("Recall:\nParis is recorded.\nAnswer:  \n", "", False, False),
])
def test_split_fields_keep_strict_grammar_and_last_field_diagnostics(text, extracted, duplicate, trailing):
    score = score_output(text, True, "Paris", arm="R")
    assert not score["strict_answer_correct"]
    assert score["loose_answer_field"] == extracted
    assert score["duplicate_answer_lines"] is duplicate
    assert score["trailing_text_after_answer"] is trailing
    assert score["lenient_answer_correct"] is (extracted == "Paris")


@pytest.mark.parametrize(("text", "answer", "correct"), [
    ("Answer:  +1,000.25.", "+1,000.25", True),
    ("Answer: .5e+2.", ".5e+2", True),
    ("Answer: NEW\t YORK", "new york", True),
    ("Answer: U.S.", "US", False),
    ("Answer: 7 meters.", "7 meters", False),
    ("Answer: 7.0", "7", False),
    ("Answer: The Paris", "Paris", False),
    ("Recall:\nParis\nAnswer: wrong", "Paris", False),
    ("Here is my Answer: Paris", "Paris", False),
])
def test_normalization_does_not_introduce_numeric_or_substring_equivalence(text, answer, correct):
    for arm in ("R", "X"):
        assert score_output(text, True, answer, arm=arm)["lenient_answer_correct"] is correct


def test_normal_termination_is_required_and_recall_does_not_supply_an_answer():
    for arm in ("R", "X"):
        assert not score_output("Answer: Paris", False, "Paris", arm=arm)["lenient_answer_correct"]
        assert not score_output("Recall:\nParis", True, "Paris", arm=arm)["lenient_answer_correct"]
    with pytest.raises(ValueError, match="boolean"):
        score_output("Paris", 1, "Paris", arm="X")
    r = row("a", "memory", "Paris")
    r["generation"]["finish_reason"] = "length"
    with pytest.raises(ValueError, match="conflicts"):
        score_row(r, arm="X")


@pytest.mark.parametrize(("text", "gold", "correct"), [
    ("Recall:\nA red door.\nAnswer: garden.", "garden", True),
    ("The\t BFG", "BFG", True),
    ("Answer: no\nAnswer: It's a U.S. park!\nextra", "its US park", True),
    ("An apple", "THE apple", True),
    ("Theodore", "odore", False),
    ("Sao-Paulo", "Sao Paulo", False),
    ("garden。", "garden", False),
    ("I think it is the garden.", "garden", False),
])
def test_normalized_em_on_completed_lenient_answer_field(text, gold, correct):
    from looped_delta_ngram.eval.scoring import hotpot_answer_scores
    for arm in ("R", "X"):
        score = score_output(text, True, gold, arm=arm)
        assert score["normalized_em"] is correct
        assert score["normalized_em"] == hotpot_answer_scores(score["loose_answer_field"], gold)["exact_match"]
        assert not score_output(text, False, gold, arm=arm)["normalized_em"]


def test_normalized_em_uses_primary_reference_and_equal_stratum_weighting():
    answers = [row("a", "common", "Answer: THE garden."), row("b", "memory", "Answer: A Paris!"),
               row("c", "memory", "Answer: garden", completed=False)]
    answers[0]["reference"]["answer_aliases"] = ["garden"]
    result = summarize_outputs(answers, arm="R", expected_strata=["family/memory", "family/common"])
    assert result["strict_macro"] == result["lenient_macro"] == 0
    assert result["groups"]["memory"]["normalized_em"] == {"correct": 1, "total": 2, "rate": .5}
    assert result["strata"]["family/common"]["normalized_em"]["correct"] == 0
    assert result["overall_diagnostic"]["normalized_em"]["rate"] == 1/3
    assert result["normalized_em_macro"] == .25
    assert result["selection_metric"] == "lenient_macro"
    assert summarize_outputs(answers[:1], arm="R", full_plan=False)["normalized_em_macro"] is None


def test_macro_weights_strata_not_all_questions_and_memory_is_headline():
    rows = [row("a", "memory", "Recall: fact\nAnswer: Paris"),
            row("b", "memory", "wrong"), row("c", "memory", "wrong"),
            row("d", "absent", "Answer: unknown", "unknown"),
            row("e", "common", "Recall: fact\nAnswer: Paris")]
    result = summarize_outputs(rows, arm="R", expected_strata=["family/memory", "family/absent", "family/common"])
    assert result["headline"]["group"] == "memory"
    assert result["headline"]["lenient"]["correct"] == 1
    assert result["headline"]["strict"]["correct"] == 0
    assert result["lenient_macro"] == pytest.approx((1/3 + 1 + 1)/3)
    assert result["overall_diagnostic"]["lenient"]["rate"] == 3/5
    assert result["strict_macro"] == pytest.approx(1/3)


def test_full_coverage_and_registered_denominators_fail_closed():
    rows = [row("a", "memory", "Paris")]
    with pytest.raises(ValueError, match="expected_strata"):
        summarize_outputs(rows, arm="X")
    with pytest.raises(ValueError, match="omitted"):
        summarize_outputs(rows, arm="X", expected_strata=["family/memory", "family/common"])
    with pytest.raises(ValueError, match="denominators"):
        summarize_outputs(rows, arm="X", expected_strata=["family/memory"],
                          expected_counts={"memory": 2, "unknown": 0, "common": 0})
    with pytest.raises(ValueError, match="duplicate"):
        summarize_outputs(rows * 2, arm="X", expected_strata=["family/memory"])
    partial = summarize_outputs(rows, arm="X", full_plan=False)
    assert partial["lenient_macro"] is None and not partial["selection_eligible"]


def test_plan_binding_no_mutation_and_policy_identity():
    rows = [row("a", "memory", "Paris")]
    plan = {"items": [{"id": "a", "stratum": "family/memory"}], "strata": ["family/memory"]}
    before = copy.deepcopy(rows)
    summary = summarize_outputs(rows, arm="X", plan=plan)
    assert rows == before
    assert summary["scoring_policy_sha256"] == policy_sha256()
    assert len(policy_contract()["implementation_sha256"]) == 64
    rows[0]["stratum"] = "other/memory"
    with pytest.raises(ValueError, match="registered plan"):
        summarize_outputs(rows, arm="X", plan=plan)


def test_v75_cohort_uses_ten_equal_weight_strata_and_separate_question_groups():
    rows = []
    for stratum in V75_VALIDATION_STRATA:
        family, kind = stratum.split("/")
        count = (40 if family == "hotpotqa" else
                 120 if family == "controlled_relation_time" and kind == "memory" else
                 40 if family == "controlled_relation_time" else
                 24 if kind == "memory" else 8)
        for index in range(count):
            # Only Hotpot is correct: item-weighted accuracy would be 40/320,
            # while the requested equal-stratum score is .1.
            record = row(f"{stratum}:{index}", kind,
                         "Paris" if family == "hotpotqa" else "wrong")
            record["stratum"] = stratum
            rows.append(record)
    summary = summarize_outputs(rows, arm="X", expected_strata=V75_VALIDATION_STRATA,
                                expected_counts=V75_VALIDATION_COUNTS)
    assert len(summary["macro_strata"]) == 10
    assert {key: value["total"] for key, value in summary["groups"].items()} == {
        "memory": 208, "unknown": 56, "common": 56}
    assert summary["headline"]["total"] == 208
    assert summary["lenient_macro"] == .1
    assert summary["strict_macro"] == .1
    assert summary["overall_diagnostic"]["lenient"]["rate"] == 40/320


def test_empty_and_incomplete_registered_cohorts_cannot_select():
    plan = {"items": [{"id": "a", "stratum": "family/memory"},
                      {"id": "b", "stratum": "family/memory"}],
            "strata": ["family/memory"]}
    with pytest.raises(ValueError, match="omitted an occurrence"):
        summarize_outputs([row("a", "memory", "Paris")], arm="X", plan=plan)
    partial = summarize_outputs([], arm="X", plan=plan, full_plan=False)
    assert partial["strict_macro"] is None and partial["lenient_macro"] is None
    assert partial["strata"]["family/memory"]["lenient"]["rate"] is None
    assert not partial["selection_eligible"]


def test_scoring_import_has_no_model_runtime_dependencies(tmp_path):
    import subprocess
    source = Path(__file__).resolve().parents[1] / "src"
    command = ("import sys; sys.path.insert(0, " + repr(str(source)) + "); "
               "from looped_delta_ngram.memory_qa_scoring import score_output; "
               "assert score_output('Paris', True, 'Paris', arm='X')['lenient_answer_correct']; "
               "assert not {'torch', 'transformers'} & set(sys.modules)")
    subprocess.run([sys.executable, "-I", "-c", command], check=True, cwd=tmp_path)
