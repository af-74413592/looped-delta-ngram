"""CPU grading for a sealed Qwen3.8 snapshot export and its optional generations."""
from collections import Counter
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

from ...evaluation import chain, endpoints, locomo_data, locomo_metrics
from ...evaluation.drift import reference_stage
from ...evaluation.journal import hash_value, require, sha
from ...evaluation.prepare_inputs import TASKS, canonical
from ...evaluation.readout import CONDITIONS, source_world
from ...evaluation.storage import publish_json
from ...qwen8b.evaluation import probe_data
from .pipeline import output_lock, verified_results
from .plan import SUITES


def _answers(answers, key, probes, stop_ids):
    """Join to the immutable public questions before consulting their references."""
    rows = answers[key]
    require([r["task_id"] for r in rows] == [p["id"] for p in probes], "wrong answer order: " + key)
    for row, probe in zip(rows, probes, strict=True):
        require(row["prompt_sha256"] == endpoints.sha_text(probe["question"]), "wrong question: " + key)
        complete = row["stop_token_id"] in stop_ids
        require(row["stop_string"] is None and row["completed"] is complete
                and row["stopped_on_eos"] is complete and row["truncated"] is (not complete)
                and (complete or row["stop_token_id"] is None), "invalid R stop: " + key)
        yield row, probe


def _chain(root, tasks, answers, stops, job):
    require(tuple(t["task"] for t in tasks) == TASKS
            and all(len(t["test"]) == len(t["seen"]) == 64 for t in tasks), "wrong chain population")
    summaries = []
    for stage in range(chain.STAGES):
        folder = root / f"F{stage}"
        folder.mkdir(parents=True)
        key = f"chain/F{stage}"
        probes = chain.stage_probes(tasks, stage)
        rows = []
        for row, q in _answers(answers, key, probes, stops):
            generation = dict(text=row["completion"], completed=row["completed"])
            rows.append(dict(id=q["id"], task=q["task"], set=q["set"], stage=stage,
                             question=q["question"], references=q["references"], **generation,
                             **{k: row[k] for k in ("token_ids", "generated_tokens", "prompt_tokens", "stop_token_id")},
                             **chain.score("R", generation, q["references"])))
        path = folder / "predictions.jsonl"
        with path.open("wb") as stream:
            for item in rows:
                stream.write(canonical(item) + b"\n")
        summary = dict(stage=stage, job_sha256=job, n=len(rows), scores=chain.summarize(rows),
                       predictions_sha256=sha(path), source_rows_sha256=hash_value(answers[key]))
        publish_json(folder / "summary.json", summary)
        summaries.append(summary)
    final = chain.retention_summary(summaries)
    publish_json(root / "final_summary.json", dict(final, job_sha256=job, summary_sha256=[
        sha(root / f"F{i}" / "summary.json") for i in range(chain.STAGES)]))
    return final


def _locomo(root, conversations, answers, losses, stops, job):
    donors = {a: b for pair in locomo_data.PAIRS for a, b in (pair, pair[::-1])}
    require(len(conversations) == len(donors)
            and {c["id"]: c["donor_id"] for c in conversations} == donors, "wrong donor mapping")
    probes = {q["id"]: q for conv in conversations for q in conv["questions"]}
    require(Counter(q["category"] for q in probes.values()) == locomo_data.COUNTS, "wrong LoCoMo population")
    expected = {f"locomo/{tag}/{cid}" for tag in CONDITIONS for cid in donors}
    require(set(losses) == expected, "missing or extra LoCoMo loss groups")
    rows = []
    for tag in CONDITIONS:
        for conv in conversations:
            key = f"locomo/{tag}/{conv['id']}"
            questions = conv["questions"]
            require([r["id"] for r in losses[key]] == [q["id"] for q in questions if q["category"] != 5],
                    "incorrect LoCoMo loss alignment: " + key)
            nll = {r["id"]: r for r in losses[key]}
            for row, q in _answers(answers, key, questions, stops):
                item = dict(id=q["id"], category=q["category"], conversation_id=conv["id"], condition=tag,
                            source=source_world(conv, tag), text=row["completion"],
                            prompt_sha256=row["rendered_prompt_sha256"],
                            **{k: row[k] for k in ("completed", "stopped_on_eos", "truncated", "stop_token_id",
                                                   "generated_tokens")})
                if q["category"] != 5:
                    loss = nll[q["id"]]
                    require(0 < loss["answer_tokens"] < loss["target_tokens"]
                            and loss["answer_nll_sum"] <= loss["nll_sum"], "invalid answer span: " + key)
                    item.update({k: loss[k] for k in ("target_tokens", "nll_sum", "nll", "answer_tokens",
                                                       "answer_nll_sum", "answer_nll")})
                rows.append(item)
    native, paired = locomo_metrics.summarize(rows, conversations, CONDITIONS)
    for field in ("nll", "answer_nll"):
        native[field + "_pairs"] = locomo_metrics.nll_pairs(rows, CONDITIONS, field)
    root.mkdir()
    with gzip.GzipFile(filename=str(root / "questions.jsonl.gz"), mode="wb", mtime=0) as stream:
        for row, flags in zip(rows, paired, strict=True):
            probe = probes[row["id"]]
            stream.write(canonical({**row, **flags, "question": probe["question"], "refs": probe["refs"]}) + b"\n")
    publish_json(root / "paired.json", paired)
    publish_json(root / "summary.json", dict(job_sha256=job, native_R=native, conditions=list(CONDITIONS),
                 paired_sha256=sha(root / "paired.json"), questions_sha256=sha(root / "questions.jsonl.gz")))
    return native


def _drift(root, records, job):
    groups = {**probe_data.COUNTS, **{t: 64 for t in TASKS}}
    learned = {t: i for i, t in enumerate(TASKS, 1)}
    expected = {(stage, group) for stage in range(chain.STAGES) for group in groups}
    require(len(records) == len(expected) and {(r["stage"], r["group"]) for r in records} == expected,
            "incomplete drift results")
    digests = {}
    for row in records:
        stage, name = row["stage"], row["group"]
        digest = row["state_content_sha256"]
        require(row["metrics"]["n"] == groups[name] and digests.setdefault(stage, digest) == digest
                and row["reference_stage"] == reference_stage(stage, learned.get(name, 0)),
                "inconsistent drift reference, state or population")
    root.mkdir()
    publish_json(root / "summary.json", dict(job_sha256=job, records=records))
    return records


def score(plan, export, generations, output, *, suites=None, data=None, runtime=None, validation=None):
    """Verify requested inputs, score in a private directory and publish the complete result once."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    chosen = list(plan.meta["suites"] if suites is None else suites)
    require(chosen and len(set(chosen)) == len(chosen) and set(chosen) <= set(plan.meta["suites"]) <= set(SUITES),
            "expected distinct suites present in the plan")
    if set(chosen) - {"drift"}:
        require(generations is not None, "answer grading requires generations")
    if {"math", "code"}.intersection(chosen):
        require(data is not None, "endpoint grading requires retention data")
    if "code" in chosen:
        require(runtime is not None and validation is not None, "code grading requires WASI runtime and validation")

    with output_lock(output, plan.root, export, generations), TemporaryDirectory(dir=output.parent) as temp:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        provenance, observations, answers = verified_results(plan, export, generations, chosen)
        labels = plan.load("labels") if {"chain", "locomo"}.intersection(chosen) else {}
        stops, job = plan.meta["tokenizer"]["stop_ids"], provenance["job_sha256"]
        root = Path(temp) / "score"
        root.mkdir()
        results = {}
        diagnostics = {}
        status = "completed"
        for kind in chosen:
            target = root / kind
            if kind == "chain":
                results[kind] = _chain(target, labels[kind], answers, stops, job)
            elif kind == "locomo":
                results[kind] = _locomo(target, labels[kind], answers, observations["nll"], stops, job)
            elif kind == "drift":
                results[kind] = _drift(target, observations["drift"], job)
            else:
                pair = {i: answers[f"answers/F{i}/{kind}"] for i in (0, 7)}
                stage = Path(temp) / kind
                report = endpoints.score(pair, data, kind, stage, stop_ids=stops, job_sha256=job,
                                         runtime=runtime, validation=validation)
                (stage / kind).rename(target)
                (stage / "paired.json").rename(target / "paired.json")
                results[kind] = report["results"][kind]
                if kind == "math":
                    diagnostics["math_pilot"] = report["math_pilot"]
                if report["status"] != "completed":
                    status = report["status"]
        files = {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
        summary = dict(job_sha256=job, plan_sha256=plan.digest, provenance=provenance, suites=chosen,
                       status=status, results=results, files=files, **diagnostics)
        publish_json(root / "summary.json", summary)
        root.rename(output)
    return summary
