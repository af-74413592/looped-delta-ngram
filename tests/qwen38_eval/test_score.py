"""Check the CPU score join and atomic publication with synthetic, already verified records."""
import gzip
import json
from types import SimpleNamespace

import pytest

from looped_delta_ngram.evaluation import chain, endpoints, locomo_data
from looped_delta_ngram.qwen8b.evaluation import probe_data as shared_pd
from looped_delta_ngram.evaluation.journal import read, sha
from looped_delta_ngram.evaluation.readout import CONDITIONS
from looped_delta_ngram.qwen38.evaluation import score as cpu

JOB = "d" * 64
STOPS = [248044, 248046]


def _plan(monkeypatch, suites, labels, answers, observations):
    plan = SimpleNamespace(root=None, digest="c"*64, meta=dict(suites=suites, tokenizer=dict(stop_ids=STOPS)),
                           load=lambda name: labels if name == "labels" else pytest.fail(name))

    def verified(source, export, generations, selected):
        assert source is plan and set(selected) <= set(suites)
        return {"job_sha256": JOB, "native": "fixture"}, observations, answers

    monkeypatch.setattr(cpu, "verified_results", verified)
    return plan


def _answer(q, text, eos=STOPS[0]):
    return dict(task_id=q["id"], prompt_sha256=endpoints.sha_text(q["question"]),
                rendered_prompt_sha256=endpoints.sha_text("rendered " + q["question"]), completion=text,
                completed=eos is not None, stopped_on_eos=eos is not None, stop_token_id=eos,
                truncated=eos is None, stop_string=None, token_ids=[2], generated_tokens=1, prompt_tokens=4)


def _drift():
    groups = {**shared_pd.COUNTS, **{task: 64 for task in chain.TASKS}}
    learned = {task: i for i, task in enumerate(chain.TASKS, 1)}
    return [dict(stage=i, group=k, metrics=dict(n=n), state_content_sha256=str(i)*64,
                 reference_stage=learned[k] if 0 < learned.get(k, 0) <= i else 0)
            for i in range(8) for k, n in groups.items()]


def test_drift_alone_never_needs_generations_and_checks_baseline(tmp_path, monkeypatch):
    records = _drift()
    plan = _plan(monkeypatch, ["drift", "chain"], {}, {}, {"drift": records})
    dest = tmp_path / "scores"
    result = cpu.score(plan, tmp_path / "native", None, dest, suites=["drift"])
    assert result == read(dest / "summary.json")
    assert sum(r["metrics"]["n"] for r in result["results"]["drift"]) == 5120
    assert result["files"]["drift/summary.json"] == sha(dest / "drift/summary.json")
    records[-1]["reference_stage"] = 0
    with pytest.raises(ValueError, match="drift reference"):
        cpu.score(plan, tmp_path / "native", None, tmp_path / "bad", suites=["drift"])
    assert not (tmp_path / "bad").exists()


def test_no_grade_writes_inside_an_input(tmp_path, monkeypatch):
    plan = _plan(monkeypatch, ["drift"], {}, {}, {"drift": _drift()})
    with pytest.raises(ValueError, match="independent"):
        cpu.score(plan, tmp_path, None, tmp_path / "inside-export")
    assert not (tmp_path / "inside-export").exists()


def test_full_chain_exact_normalized_and_truncated(tmp_path, monkeypatch):
    labels = []
    for name in chain.TASKS:
        task = {"task": name}
        for split in ("seen", "test"):
            task[split] = [dict(id=f"{name}/{split}/{i}", task=name, set=split, question=f"Item {i}?",
                                references=["Paris"]) for i in range(64)]
        labels.append(task)
    answers = {}
    for stage in range(chain.STAGES):
        probes = chain.stage_probes(labels, stage)
        rows = [_answer(q, "Recall: France\nAnswer: Paris") for q in probes]
        rows[0] = _answer(probes[0], "Answer: paris.", STOPS[1])
        rows[1] = _answer(probes[1], "Answer: Paris", None)
        answers[f"chain/F{stage}"] = rows
    assert sum(map(len, answers.values())) == 6208
    plan = _plan(monkeypatch, ["chain"], {"chain": labels}, answers, {})
    dest = tmp_path / "scores"
    result = cpu.score(plan, tmp_path / "native", tmp_path / "gen", dest)
    assert result["job_sha256"] == JOB and result["plan_sha256"] == plan.digest
    for path, expected in result["files"].items():
        assert sha(dest / path) == expected
    chain_summary = result["results"]["chain"]
    assert len(chain_summary["seen_before_after_final"]) == 7
    assert chain_summary["triangle"]["test_exact"][7]["total"] == 446
    assert chain_summary["triangle"]["test_normalized_em"][7]["total"] == 447
    stage = read(dest / "chain/F1/summary.json")
    assert stage["scores"]["pre"]["total"]["n"] == 64
    assert stage["scores"]["test"]["total"]["truncated"] == 1
    with pytest.raises(FileExistsError):
        cpu.score(plan, tmp_path / "native", tmp_path / "gen", dest)
    answers["chain/F7"].reverse()
    with pytest.raises(ValueError, match="answer order"):
        cpu.score(plan, tmp_path / "native", tmp_path / "gen", tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_native_R_categories_and_loss_pairing(tmp_path, monkeypatch):
    pytest.importorskip("nltk")
    pytest.importorskip("regex")
    worlds = {a: dict(id=a, donor_id=b, questions=[]) for pair in locomo_data.PAIRS for a, b in (pair, pair[::-1])}
    names = list(worlds)
    i = 0
    for cat, n in locomo_data.COUNTS.items():
        for _ in range(n):
            cid = names[i % len(names)]
            worlds[cid]["questions"].append(dict(id=str(i), question=f"Question {i}?", category=cat,
                                                 conversation_id=cid, refs=["Paris"] if cat != 5 else []))
            i += 1
    answers, losses = {}, {}
    for tag in CONDITIONS:
        for cid, conv in worlds.items():
            key = f"locomo/{tag}/{cid}"
            answers[key], losses[key] = [], []
            for q in conv["questions"]:
                text = "Answer: unknown" if q["category"] == 5 else "Recall: Paris\nAnswer: Paris"
                answers[key].append(_answer(q, text))
                if q["category"] != 5:
                    v = 1. if tag == "self" else 2.
                    losses[key].append(dict(id=q["id"], nll_sum=v*4, target_tokens=4, nll=v,
                                            answer_nll=v, answer_tokens=2, answer_nll_sum=2*v))
    plan = _plan(monkeypatch, ["locomo"], {"locomo": list(worlds.values())}, answers, {"nll": losses})
    dest = tmp_path / "scores"
    result = cpu.score(plan, tmp_path / "native", tmp_path / "gen", dest)
    native = result["results"]["locomo"]
    assert native["nll_pairs"]["self-empty"]["self_lower"] == 1540
    assert native["answer_nll_pairs"]["self-donor"]["token_weighted_delta"] == -1.
    assert native["diagnostics"]["donor"]["main"]["recall_hit"] == 1540
    assert native["diagnostics"]["self"]["adversarial"]["unknown"] == 446
    assert native["metrics"]["main_f1"]["conditions"]["self"]["score_percent"] == 100.
    assert read(dest / "locomo/summary.json")["native_R"] == native
    with gzip.open(dest / "locomo/questions.jsonl.gz", "rt", encoding="utf-8") as inp:
        rows = [json.loads(line) for line in inp]
    assert len(rows) == 5958 and all("nll" not in r for r in rows if r["category"] == 5)
    assert all(r["source"] == worlds[r["conversation_id"]]["donor_id"]
               for r in rows if r["condition"] == "donor")
    losses[f"locomo/donor/{names[-1]}"].pop()
    with pytest.raises(ValueError, match="loss alignment"):
        cpu.score(plan, tmp_path / "native", tmp_path / "gen", tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_endpoint_layout_and_partial_scoring(tmp_path, monkeypatch):
    suites = ["math", "code"]
    answers = {f"answers/F{s}/{kind}": [s] for kind in suites for s in (0, 7)}
    plan = _plan(monkeypatch, suites, {}, answers, {})

    def simulated(pair, data, kind, dest, *, stop_ids, job_sha256, runtime, validation):
        assert pair == {0: [0], 7: [7]} and stop_ids == STOPS and job_sha256 == JOB
        for name in ("F0", "F7"):
            (dest / kind / name).mkdir(parents=True)
            (dest / kind / name / "summary.json").write_bytes(b"{}")
        report = dict(results={kind: dict(score=42)}, status="completed_with_unresolved"
                      if kind == "math" else "completed")
        if kind == "math":
            report["math_pilot"] = {"F0": {"passed": True}, "F7": {"passed": False}}
        (dest / "paired.json").write_bytes(json.dumps(report).encode())
        return report

    monkeypatch.setattr(cpu.endpoints, "score", simulated)
    dest = tmp_path / "grades"
    report = cpu.score(plan, tmp_path / "native", tmp_path / "gen", dest, data=tmp_path, runtime=tmp_path, validation=tmp_path)
    assert report["status"] == "completed_with_unresolved"
    assert read(dest / "summary.json")["math_pilot"] == read(dest / "math/paired.json")["math_pilot"]
    assert not report["math_pilot"]["F7"]["passed"]
    for kind in suites:
        assert read(dest / kind / "paired.json")["results"][kind] == report["results"][kind]
        assert read(dest / kind / "F7/summary.json") == {}


@pytest.mark.parametrize("suites, expected", [([], "distinct"), (["math", "math"], "distinct"),
                                              (["locomo"], "distinct"), (["chain"], "generations")])
def test_rejects_invalid_suites_before_reading_outputs(tmp_path, monkeypatch, suites, expected):
    plan = _plan(monkeypatch, ["chain", "math"], {}, {}, {})
    with pytest.raises(ValueError, match=expected):
        cpu.score(plan, tmp_path / "native", None, tmp_path / "out", suites=suites)
