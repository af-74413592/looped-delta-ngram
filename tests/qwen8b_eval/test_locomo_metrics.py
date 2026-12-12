"""Model-free R parser, LoCoMo metric, and paired bootstrap controls."""
import os

import pytest

from looped_delta_ngram.qwen8b.evaluation import locomo_data as ld, locomo_metrics as rm


pytest.importorskip("nltk")
pytest.importorskip("regex")

TAGS = ("self", "empty", "donor")


def sample(probe, text, tag="self", truncated=False):
    row = {k: probe[k] for k in ("id", "category", "conversation_id")}
    row.update(text=text, condition=tag, completed=not truncated, stopped_on_eos=not truncated,
               truncated=truncated, stop_token_id=None if truncated else 151645, prompt_sha256="sample")
    if probe["category"] != 5:
        row.update(nll_sum=6., target_tokens=3, nll=2., answer_nll_sum=2., answer_tokens=1, answer_nll=2.)
    return row


def question(i, ref="Paris"):
    return dict(id=str(i), conversation_id="c", category=4 if ref else 5, refs=[ref] if ref else [])


@pytest.mark.parametrize("text,primary,strict", [
    ("Paris", 0, 0), ("Recall: Paris", 0, 0), ("Recall:\nParis\nAnswer:", 0, 0),
    ("Answer: Paris", 1, 1), ("Recall:  \nCity\nAnswer:\n\nParis", 1, 1),
    ("Recall:\n\nAnswer: Paris", 1, 0), ("Answer: Paris\nAnswer: Rome", 0, 0),
    ("Answer: Rome\nAnswer: Paris", 1, 0), ("Answer: Paris\nMore", 1, 0),
])
def test_final_field_only(text, primary, strict):
    probe = question(0)
    result = rm._score(sample(probe, text), probe)
    assert result["score"] == primary and result["strict_score"] == strict
    assert rm._score(sample(probe, text, truncated=True), probe)["score"] == 0


def test_recall_boundaries_and_denominators():
    probes = [question(i, ref) for i, ref in enumerate(("New York", "York", "York", "York", "York", "York"))]
    texts = ["Recall:\nNEW\n  york!\nAnswer: Rome", "Recall:\nYorkshire\nAnswer: York",
             "Recall:\nCity\nAnswer: York\nAnswer: Rome", "Answer: York",
             "Recall:\nYork.\nAnswer: Rome", "Recall:\nCity Answer: York"]
    rows = [sample(q, t) for q, t in zip(probes, texts)]
    summary, scored = rm.summarize(rows, [{"questions": probes}], ["self"], replicates=3)
    assert [r["recall_hit"] for r in scored] == [True, False, False, False, True, False]
    assert [r["recall_literal_hit"] for r in scored] == [False, True, False, False, True, False]
    stats = summary["diagnostics"]["self"]["main"]
    assert (stats["n"], stats["recall_header"], stats["valid_recall_answer"]) == (6, 5, 3)
    assert stats["recall_hit_rate"] == 2/6 and stats["recall_hit_given_header_rate"] == 2/5
    assert stats["recall_literal_hit_rate"] == 2/6 and stats["recall_literal_hit_given_header_rate"] == 2/5
    assert summary["metrics"]["main_f1"]["conditions"]["self"]["score_percent"] == pytest.approx(100/3)


def test_cat5_union_excludes_bare_recall_and_truncation():
    texts = ["Answer: UnKnOwN", "Answer: No information available.", "Answer: not mentioned",
             "unknown", "Recall:\nnot mentioned\nAnswer: Monday", "Answer: unknown"]
    probes = [question(i, "") for i in range(len(texts))]
    rows = [sample(q, t, truncated=i == 5) for i, (q, t) in enumerate(zip(probes, texts))]
    summary, scored = rm.summarize(rows, [{"questions": probes}], ["self"], replicates=5)
    assert [r["score"] for r in scored] == [1, 1, 1, 0, 0, 0]
    assert summary["nll"] == {} and "main_f1" not in summary["metrics"]
    for metric, n in (("adversarial", 3), ("r_unknown", 1), ("official_abstention", 2)):
        assert summary["metrics"][metric]["conditions"]["self"]["score_percent"] == pytest.approx(100*n/6)
    assert summary["diagnostics"]["self"]["adversarial"]["truncated"] == 1


def test_nll_and_pair_guards():
    probes = [question(0), question(1)]
    rows = [sample(q, "Answer: York", tag) for q in probes for tag in TAGS]
    rows[0].update(target_tokens=6, nll_sum=24., nll=4., answer_tokens=4, answer_nll_sum=16., answer_nll=4.)
    data = [{"questions": probes}]
    summary, _ = rm.summarize(rows, data, TAGS, replicates=5)
    assert summary["nll"]["self"] == dict(n=2, target_tokens=9, token_nll=30/9, question_nll=3.,
                                         answer_tokens=5, answer_token_nll=18/5, answer_question_nll=3.)
    assert summary["diagnostics"]["self"]["main"]["recall_hit_given_header_rate"] is None
    for bad in [rows[:-1], rows + rows[:1], [dict(rows[0], prompt_sha256="different")] + rows[1:],
                [dict(rows[0], answer_nll_sum=float("nan"))] + rows[1:]]:
        with pytest.raises(ValueError):
            rm.summarize(bad, data, TAGS, replicates=2)


def test_full_three_condition_control():
    if not os.environ.get("LOCOMO_DATA"):
        pytest.skip("set LOCOMO_DATA to locomo10.json")
    data = ld.load_locomo(os.environ["LOCOMO_DATA"])
    rows = []
    for conv in data:
        for q in conv["questions"]:
            for tag in TAGS:
                text = "Answer: " + (q["refs"][0] if q["refs"] else "unknown") if tag == "self" else ""
                rows.append(sample(q, text, tag))
    summary, scored = rm.summarize(rows, data, TAGS)
    assert len(scored) == 3*1986 and summary["bootstrap"]["replicates"] == 10000
    assert summary["bootstrap"]["cluster_count"] == 10
    for tag in TAGS:
        diag = summary["diagnostics"][tag]
        assert diag["main"]["n"] == summary["nll"][tag]["n"] == 1540
        assert diag["adversarial"]["n"] == 446
    for tag in ("empty", "donor"):
        diff = summary["metrics"]["adversarial"]["paired_differences"]["self-" + tag]
        assert diff["cluster_bootstrap_95ci_percent"] == [100., 100.]


@pytest.mark.parametrize("cat,pred,ref,want", [
    (1, "red, green", "red, yellow, green", 2 / 3),
    (2, "the 2nd of May", "2nd of May", 1.0),
    (3, "running", "runs; walking", 1.0),
    (4, "red red and blue", "red blue", 0.8),
    (5, "Not Mentioned in the talk", "", 1.0),
    (5, "There is NO INFORMATION AVAILABLE.", "", 1.0),
    (5, "unknown", "", 0.0),
])
def test_scoring(cat, pred, ref, want):
    assert ld.score_prediction(pred, {"category": cat, "refs": [ref]}) == pytest.approx(want)


def test_paired_guard():
    row = dict(id="one", conversation_id="c1", category=1, score=0.2, condition="self")
    for other in [row, dict(row, category=2, condition="empty"), dict(row, conversation_id="c2", condition="empty"),
                  dict(row, id="two", condition="donor"), dict(row, condition="donor", score=float("nan"))]:
        with pytest.raises(ValueError):
            ld.summarize([row, other])
    with pytest.raises(ValueError):
        ld.summarize([row], conditions=["self", "empty"])
    result = ld.summarize([row], replicates=2)
    assert result["metrics"]["main_f1"]["conditions"]["self"]["cluster_bootstrap_95ci_percent"] is None
