"""Regressions for the actual V7 punctuation and source-prefix failures."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_v6_readout as v6
from v7_readout import score_output, summarize_outputs


def test_numeric_sentence_period_is_shared_by_gold_and_prediction_without_mutating_v6():
    for prediction, gold in (("180", "180."), ("180.", "180"), ("3.14.", "3.14")):
        score = score_output(prediction, True, gold, arm="X", kind="common", needs_recall=False)
        assert score["strict_answer_correct"]
        assert not score["original_v6_score"]["strict_answer_correct"]
        assert score["answer_field"] == prediction
        assert not v6.score_output(prediction, True, gold, arm="X", kind="common", needs_recall=False)["strict_answer_correct"]
    for prediction, gold in (("3.14", "314"), ("U.S.", "US"), ("180 meters.", "180 meters")):
        assert not score_output(prediction, True, gold, arm="X", kind="common", needs_recall=False)["strict_answer_correct"]


def test_two_prefixed_recall_lines_keep_literal_support_diagnostics():
    supports = ["Mira lives in Vale.", "Vale is north of Leto."]
    text = "Recall:\n Mira lives in Vale.\n Vale is north of Leto.\nAnswer: Leto"
    score = score_output(text, True, "Leto", arm="R", kind="memory", needs_recall=True, support=supports)
    assert score["strict_answer_correct"] and score["recall_body_exact"]
    assert score["recall_support_ordered_exact"]
    assert not score["original_v6_score"]["recall_body_exact"]
    doubled = text.replace("\n Vale", "\n  Vale")
    assert not score_output(doubled, True, "Leto", arm="R", kind="memory", needs_recall=True, support=supports)["recall_body_exact"]
    doubled_first = text.replace("\n Mira", "\n  Mira")
    assert not score_output(doubled_first, True, "Leto", arm="R", kind="memory", needs_recall=True, support=supports)["recall_body_exact"]


def test_numeric_normalization_does_not_hide_invalid_r_format_or_missing_eos():
    for text, completed in (("Answer: 180\nAnswer: 180", True), ("Answer: 180.", False)):
        score = score_output(text, completed, "180", arm="R", kind="common", needs_recall=False)
        assert not score["strict_answer_correct"]


def test_nested_summary_rescoring_keeps_the_v7_numeric_rule():
    item = {"id": "occurrence", "world_id": "world", "question_id": "question",
            "stratum": "common", "family": "closed_book_retention", "group_id": "group"}
    plan = {"items": [item], "strata": ["common"], "split": "val"}
    row = {**item, "readout_arm": "X", "reference": {"answer": "180.", "kind": "common", "needs_recall": False, "recall": []},
           "generation": {"text": "180", "completed": True, "token_ids": [1], "read_hits": 0, "read_positions": 1}}
    result = summarize_outputs([row], plan=plan, full_plan=True, arm="X")
    assert result["overall"]["strict_answer_correct"]["correct"] == 1
    assert result["original_v6_metrics"]["overall"]["strict_answer_correct"]["correct"] == 0
