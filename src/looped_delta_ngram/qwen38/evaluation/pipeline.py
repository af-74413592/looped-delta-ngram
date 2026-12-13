"""Bind exports, generation batches and CPU scores without passing labels to decoding."""
from contextlib import ExitStack
from itertools import groupby
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ...evaluation import endpoints, grading, storage
from ...evaluation.drift import reference_stage
from ...evaluation.journal import Journal, hash_value, read, require, sha
from ...evaluation.prepare_inputs import TASKS
from .plan import FORMAT, tokenizer_binding


def output_lock(path, *sources):
    path = path.resolve()
    require(all(not path.is_relative_to(p.resolve()) and not p.resolve().is_relative_to(path)
                for p in sources if p is not None), "use independent input and output directories")
    path.parent.mkdir(parents=True, exist_ok=True)
    return storage.lock(path.parent / ("." + path.name + ".lock"))


def _journal(path, plan, phases):
    identity = read(path / "job.json")
    require(identity["format"] == FORMAT and identity["phase"] in phases and
            identity["plan_sha256"] == plan.digest, "wrong job or data plan")
    return Journal(path, identity, storage), identity


def _export(plan, path):
    journal, identity = _journal(path, plan, ("native", "vllm"))
    if identity["phase"] == "vllm":
        require(identity["source"]["backend"] == "vllm" and identity["source"]["tp"] in (1, 2, 4, 8),
                "unexpected live export topology")
    completed = journal.get("complete")
    states = completed["states"]
    require(list(states) == plan.states and not identity["source"]["expert_fallback"], "unexpected state list")
    for state, entry in states.items():
        key = f"states/{state}"
        # Decoding needs only the fixed snapshots. Full native continuations
        # and reference tensors are verified by their respective consumers.
        require(sha(path / key / "receipt.json") == entry["receipt_sha256"]
                and sha(path / key / "result.json") == entry["result_sha256"], "changed native state record")
        meta = read(path / key / "result.json")
        require(meta["snapshot_identity"] == dict(job_sha256=journal.job, state=state,
                state_content_sha256=entry["state_content_sha256"])
                and meta["snapshot_file_sha256"] == entry["snapshot_file_sha256"], "wrong snapshot identity")
    return journal, identity["source"], states


def _check_model(source, plan, model, verification):
    from ..mean_slot.runtime import verified_model, load_tokenizer
    info = verified_model(model, verification)
    for key in ("repo", "revision", "config_sha256", "index_sha256", "tokenizer_sha256", "tokenizer_config_sha256"):
        require(info[key] == source["model"][key], f"decoder backbone differs on {key}")
    tok = load_tokenizer(dict(model_path=model))
    require(tokenizer_binding(tok, model) == plan.meta["tokenizer"], "wrong decoder tokenizer")
    return info


def _validate(rows, questions, kind, protocol):
    require(len(rows) == len(questions), "incomplete generation batch")
    bindings = {field: {q["id"]: q[field] for q in questions}
                for field in ("rendered_prompt_sha256", "input_ids_sha256")}
    for row, q in zip(rows, questions):
        require(len(q["ids"]) == row["prompt_tokens"] and hash_value(q["ids"]) == q["input_ids_sha256"],
                "prompt token mismatch")
        grading.validate_row(row, dict(kind=kind, id=q["id"], prompt_sha256=q["prompt_sha256"]),
                             dict(generation={kind: protocol}, **bindings))


def _parts(job, batch_size):
    questions = job["questions"]
    i = 0
    while i < len(questions):
        # Pilot is fixed independently of the vLLM scheduling limit.
        n = endpoints.PILOT_SIZE if i == 0 and job["kind"] == "math" else batch_size
        yield f"{job['key']}/parts/{i:05d}", questions[i:i+n]
        i += n


def _read_group(journal, plan, job, batch_size, snapshot, engine=None):
    kind = job["kind"]
    protocol = plan.meta["protocols"][kind]
    digest = snapshot["snapshot_file_sha256"]
    output = []
    for key, questions in _parts(job, batch_size):
        if engine is not None and not journal.done(key):
            requests = [q["ids"] for q in questions]
            batch = engine.generate(requests, budget=protocol["max_new_tokens"],
                                    stop_ids=protocol["stop_token_ids"], stop_strings=protocol["stop_strings"])
            require(engine.active["snapshot_file_sha256"] == digest, "snapshot changed during generation")
            rows = []
            for q, result in zip(questions, batch, strict=True):
                hashes = {k: q[k] for k in ("prompt_sha256", "rendered_prompt_sha256", "input_ids_sha256")}
                rows.append(dict(task_id=q["id"], completion=result.pop("text"), **hashes, **result))
            _validate(rows, questions, kind, protocol)
            if not output and kind == "math":
                print(json.dumps(dict(state=job["state"], math_pilot=endpoints.pilot_diagnostics(rows))), flush=True)
                # Only a fresh F0 pilot can block generation. Leave failed pilots uncommitted
                # so a retry can regenerate them, and preserve poor F7 results for scoring.
                if job["state"] == "F0":
                    endpoints.check_pilot(rows)
            journal.commit(key, dict(state=job["state"], snapshot_file_sha256=digest, rows=rows))
        part = journal.get(key)
        require(part["state"] == job["state"] and part["snapshot_file_sha256"] == digest,
                "answer batch belongs to another memory")
        rows = part["rows"]
        _validate(rows, questions, kind, protocol)
        output.extend(rows)
    return output


def generate(plan, export, output, *, model, verification, fork, tp=None, batch_size=32,
             max_length=2048, gpu_memory_utilization=.9):
    from .engine import SnapshotEngine

    jobs = plan.requests()
    require(jobs, "drift-only jobs need no generation")
    require(type(batch_size) is int and batch_size > 0 and max_length >= plan.meta["max_generate"],
            "invalid batch or insufficient context for the complete plan")
    native, source, states = _export(plan, export)
    if tp is None:
        tp = source.get("tp", 4)
    model_info = _check_model(source, plan, model, verification)
    identity = dict(format=FORMAT, phase="generate", plan_sha256=plan.digest, source_job=native.job,
                    export_sha256=hash_value(states), model=model_info, fork_sha256=sha(fork / "fork_manifest.json"),
                    tp=tp, batch_size=batch_size, max_length=max_length, gpu_memory_utilization=gpu_memory_utilization)
    with output_lock(output, plan.root, export), ExitStack() as stack:
        journal = Journal(output, identity, storage)
        engine = None
        records = {}
        for state, groups in groupby(jobs, key=lambda j: j["state"]):
            groups = list(groups)
            file = export / "states" / state / "snapshot.pt"
            digest = states[state]["snapshot_file_sha256"]
            needs_decode = any(not journal.done(key) for j in groups for key, _ in _parts(j, batch_size))
            if needs_decode:
                if engine is None:
                    work = Path(stack.enter_context(TemporaryDirectory(dir=output)))
                    engine = stack.enter_context(SnapshotEngine(
                        model=model, fork=fork, initial=file, initial_sha256=digest, work=work, tp=tp,
                        max_length=max_length, batch_size=batch_size, gpu_memory_utilization=gpu_memory_utilization))
                else:
                    engine.activate(file, expected_sha256=digest)
                require(engine.active["snapshot_file_sha256"] == digest and
                        engine.active["snapshot_identity"] == dict(job_sha256=native.job, state=state,
                            state_content_sha256=states[state]["state_content_sha256"]), "unexpected active memory")
            for j in groups:
                result = _read_group(journal, plan, j, batch_size, states[state], engine if needs_decode else None)
                records[j["key"]] = dict(count=len(result), rows_sha256=hash_value(result), state=state)
        if not journal.done("complete"):
            journal.commit("complete", records)
        require(journal.get("complete") == records, "generation report mismatch")
        return records


def _observations(native, states, suites, jobs):
    result = dict(drift=[], nll={})
    if "drift" in suites:
        for stage in range(8):
            state = f"F{stage}"
            for group in ("math", "code", *TASKS):
                item = native.get(f"drift/{state}/{group}")
                learned = TASKS.index(group)+1 if group in TASKS else 0
                require(item["stage"] == stage and item["group"] == group and
                        item["reference_stage"] == reference_stage(stage, learned) and
                        item["state_content_sha256"] == states[state]["state_content_sha256"],
                        "drift memory or reference mismatch")
                result["drift"].append({k: v for k, v in item.items() if k != "rows"})
    if "locomo" in suites:
        for j in jobs:
            if j["kind"] == "locomo":
                item = native.get("nll/" + j["key"])
                require(item["state"] == j["state"] and item["state_content_sha256"] ==
                        states[j["state"]]["state_content_sha256"], "LoCoMo NLL memory mismatch")
                result["nll"][j["key"]] = item["rows"]
    return result


def verified_results(plan, export, generations, suites):
    """Check the source, state and question bindings again during CPU scoring."""
    native, source, states = _export(plan, export)
    jobs = [j for j in plan.requests() if j["kind"] in suites]
    observations = _observations(native, states, suites, jobs)
    provenance = dict(plan_sha256=plan.digest, source_job=native.job, checkpoint_sha256=source["checkpoint_sha256"],
                      step=source["step"], export_sha256=hash_value(states), suites=list(suites))
    answers = {}
    if jobs:
        require(generations is not None, "generation directory required")
        decoded, identity = _journal(generations, plan, ("generate",))
        require(identity["source_job"] == native.job and identity["export_sha256"] == hash_value(states),
                "generation and native export differ")
        complete = decoded.get("complete")
        provenance.update(generation_job=decoded.job, generation_sha256=hash_value(complete))
        for j in jobs:
            rows = _read_group(decoded, plan, j, identity["batch_size"], states[j["state"]])
            require(complete[j["key"]] == dict(count=len(rows), rows_sha256=hash_value(rows), state=j["state"]),
                    "completed answers differ")
            answers[j["key"]] = rows
    provenance["job_sha256"] = hash_value(provenance)
    return provenance, observations, answers
