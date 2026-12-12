"""Qwen3-8B LoCoMo questions. No model predictions or references in the R prompt."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch

from ...common.text import RECALL_INSTRUCTION, question_prompt, encode_target
from .compat.locomo import PROTOCOL_NAME
from .journal import checked, guard, hash_value, read, require, sha
from .locomo_data import DATA_SHA256, DONOR_SHA256, load_locomo
from .locomo_metrics import nll_pairs, summarize
from .prompts import STOP, END, sha_text

PIN = "77508f7a4da999a54b1632176bc82eb2b37b17a21d2b03425324914b2d9d18cc"
CONDITIONS = ("self", "empty", "donor")
BUDGET = 256
PROTOCOL = dict(name=PROTOCOL_NAME, arm="R", instruction=RECALL_INSTRUCTION,
                template="common.text.question_prompt", enable_thinking=False, do_sample=False,
                max_new_tokens=BUDGET, stop_token_ids=list(STOP.values()), stop_strings=[],
                require_eos=True, conditions=list(CONDITIONS),
                nll="direct Answer: <reference>, excluding EOS. Also report answer-only tokens.")


def render(tok, qid, question):
    prompt = question_prompt(tok, question, arm="R")
    require(prompt == "<|im_start|>user\n" + RECALL_INSTRUCTION + question + "<|im_end|>\n" + END,
            "unexpected R chat template")
    ids = tok.encode(prompt, add_special_tokens=False)
    require(ids.count(STOP["<|im_end|>"]) == 1 and STOP["<|endoftext|>"] not in ids,
            "unexpected stop token inside the question")
    return dict(id=qid, ids=ids, prompt_sha256=sha_text(question), rendered_prompt_sha256=sha_text(prompt),
                input_ids_sha256=hash_value(ids))


def prompt_set(tok, conversations):
    require(tok.eos_token_id == STOP["<|im_end|>"]
            and all(tok.encode(symbol, add_special_tokens=False) == [token] for symbol, token in STOP.items()),
            "unexpected Qwen stop ID")
    prompts = {q["id"]: render(tok, q["id"], q["question"]) for c in conversations for q in c["questions"]}
    require(len(prompts) == 1986 and hash_value(prompts) == PIN, "wrong R prompts")
    return prompts


def generate(f, state, p, cid, category, condition):
    require(condition in CONDITIONS, "unregistered condition")
    out = f.answer(state, p, budget=BUDGET)
    return dict(id=out.pop("task_id"), text=out.pop("completion"), category=category,
                conversation_id=cid, condition=condition, question_sha256=out.pop("prompt_sha256"),
                prompt_sha256=out.pop("rendered_prompt_sha256"), **out)


def target(tok, question, ref, prompt_ids):
    text = question_prompt(tok, question, arm="R")
    prefix = "Answer: "
    data = encode_target(tok, text, prefix + ref, arm="R")
    ids = data["target_ids"][:-1]
    start = next(i for i, (left, right) in enumerate(data["target_offsets"]) if right > len(prefix))
    require(data["prompt_ids"] == prompt_ids and data["target_ids"][-1] == tok.eos_token_id
            and 0 < start < len(ids), "wrong R answer span")
    return ids, start


def nll(f, state, prompt, q):
    if q["category"] == 5:
        return {}
    ids, start = target(f.tokenizer, q["question"], q["refs"][0], prompt["ids"])
    out = f.probe(state, prompt["ids"], ids, positions=())
    losses = out["token_nll"][start:]
    require(len(losses) == len(ids) - start and math.isfinite(sum(losses)), "bad reference NLL")
    return dict(nll_sum=out["nll_sum"], target_tokens=len(ids), nll=out["nll"],
                answer_nll_sum=sum(losses), answer_tokens=len(losses), answer_nll=sum(losses)/len(losses))


def validate_row(row, q, condition, p, tok):
    ids = row["token_ids"]
    require(row["id"] == q["id"] and row["conversation_id"] == q["conversation_id"]
            and row["category"] == q["category"] and row["condition"] == condition
            and row["question_sha256"] == p["prompt_sha256"]
            and row["input_ids_sha256"] == p["input_ids_sha256"]
            and row["prompt_sha256"] == p["rendered_prompt_sha256"]
            and row["prompt_tokens"] == len(p["ids"]), "wrong R question")
    require(isinstance(ids, list) and all(type(i) is int and i >= 0 for i in ids)
            and len(ids) == row["generated_tokens"] <= BUDGET
            and not set(ids).intersection(STOP.values())
            and tok.decode(ids, skip_special_tokens=True) == row["text"], "token mismatch")
    capped = len(ids) == BUDGET
    require(row["truncated"] is capped and row["completed"] is (not capped)
            and row["stopped_on_eos"] is (not capped)
            and (row["stop_token_id"] is None if capped else row["stop_token_id"] in STOP.values())
            and row["stop_string"] is None, "bad R stop")
    for name in ("target_tokens", "answer_tokens", "nll_sum", "nll", "answer_nll", "answer_nll_sum"):
        require((name in row) == (q["category"] != 5), "NLL on wrong population")


@torch.no_grad()
def write_world(adapter, text):
    chunks = adapter.source_chunks(text)
    if adapter.method == "mean_slot":
        adapter.pruned_rows = 0
        return adapter.write(adapter.empty(), text), len(chunks)
    # Release each write's batch storage immediately, including within a
    # long conversation, without introducing decode/re-tokenize boundaries.
    from .fast_paths import compact_bucket_write, bucket_storage_stats
    state = adapter.empty()
    for ids in chunks:
        state = compact_bucket_write(state, adapter.runner.write_block(state, ids))
    stats = bucket_storage_stats(state)
    require(stats["logical_bytes"] == stats["storage_bytes"], "retained payload storage")
    return state, len(chunks)


# This binds the rendered sessions, question order, canonical answers and donor
# assignments after loading. In-memory edits must not produce a registered run.
_CORPUS = "ebdd4144a65e9ba59c1e097fa491b9d19bc021835fecb826e29708c1125933ad"


def _check_job(root, data, conditions):
    require(conditions and len(set(conditions)) == len(conditions) and set(conditions) <= set(CONDITIONS),
            "expected distinct R memory conditions")
    require(hash_value(data) == _CORPUS, "changed LoCoMo population")
    job = read(root / "job.json")
    source = job["source_run"]
    require(source["method"] in ("mean_slot", "bucket_delta") and source["arm"] == "R"
            and source["chain_run_id"], "wrong R source")
    require(job.get("locomo_protocol") == PROTOCOL and job.get("prompts_sha256") == PIN
            and job.get("locomo") == DATA_SHA256 and job.get("donor") == DONOR_SHA256,
            "wrong native R job")
    return job


def _source(conv, tag):
    return {"self": conv["id"], "empty": None, "donor": conv["donor_id"]}[tag]


def _write_worlds(adapter, journal, data):
    for conv in data:
        key = "worlds/" + conv["id"]
        if journal.done(key):
            continue
        state, blocks = write_world(adapter, conv["rendered"])
        target = journal.root / key / "state.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = adapter.save(state, target)
        stats = adapter.statistics(state)
        writes = stats["commits"]["D1"] if adapter.method == "mean_slot" else stats["write_blocks"]
        require(writes == blocks, "incorrect conversation block count")
        journal.commit(key, dict(id=conv["id"], blocks=blocks, state_sha256=digest, stats=stats,
                                 source_sha256=sha_text(conv["rendered"])), files=["state.pt"])
        del state


def _states(root, data, conditions, empty):
    """Verify the initial state and the files before any restore or grading."""
    require(re.fullmatch("[0-9a-f]{64}", empty), "invalid empty memory digest")
    states = {None: empty}
    if set(conditions) & {"self", "donor"}:
        blocks = 0
        for conv in data:
            cid = conv["id"]
            key = "worlds/" + cid
            world = checked(root, key)
            receipt = read(root / key / "receipt.json")
            digest = world["state_sha256"]
            require(set(receipt["files"]) == {"result.json", "state.pt"} and world["id"] == cid
                    and world["source_sha256"] == sha_text(conv["rendered"])
                    and re.fullmatch("[0-9a-f]{64}", digest) and digest != empty,
                    "wrong conversation memory")
            blocks += world["blocks"]
            states[cid] = digest
        require(blocks == 1623, "unexpected conversation block count")
    return states


def _check_rows(entry, source, digest, questions, tag, prompts, tokenizer):
    require(entry["source"] == source and entry["state_sha256"] == digest, "wrong world")
    require(len(entry["rows"]) == len(questions), "wrong R question count")
    for row, q in zip(entry["rows"], questions, strict=True):
        validate_row(row, q, tag, prompts[q["id"]], tokenizer)
    return entry["rows"]


def collect(adapter, f, journal, states, conv, tag, prompts):
    """Resume at a committed 16-question boundary on one frozen snapshot."""
    cid, questions = conv["id"], conv["questions"]
    source = _source(conv, tag)
    digest = states[source]
    key = f"locomo/{tag}/{cid}"
    if journal.done(key):
        _check_rows(journal.get(key), source, digest, questions, tag, prompts, f.tokenizer)
    else:
        state = adapter.load(journal.root / "worlds" / source / "state.pt") if source else adapter.empty()
        guard(adapter, state, digest)
        rows = []
        for i in range(0, len(questions), 16):
            part = questions[i:i + 16]
            unit = f"{key}/parts/{i:05d}"
            if not journal.done(unit):
                block = []
                for q in part:
                    p = prompts[q["id"]]
                    row = generate(f, state, p, cid, q["category"], tag)
                    row.update(nll(f, state, p, q))
                    validate_row(row, q, tag, p, f.tokenizer)
                    block.append(row)
                guard(adapter, state, digest)
                journal.commit(unit, dict(source=source, state_sha256=digest, rows=block))
            rows.extend(_check_rows(journal.get(unit), source, digest, part, tag, prompts, f.tokenizer))
        guard(adapter, state, digest)
        journal.commit(key, dict(source=source, state_sha256=digest, rows=rows))
    return dict(key=key, n=len(questions), source=source)


def run_locomo(adapter, f, journal, conversations, conditions=CONDITIONS):
    """Write ten independent worlds and read each question under the requested conditions."""
    tags = tuple(conditions)
    job = _check_job(journal.root, conversations, tags)
    require(adapter.method == job["source_run"]["method"] and adapter.arm == "R", "wrong R adapter")
    prompts = prompt_set(f.tokenizer, conversations)
    empty = job["state_content_sha256"]["F0"]
    guard(adapter, adapter.empty(), empty)
    if set(tags) & {"self", "donor"}:
        _write_worlds(adapter, journal, conversations)
    states = _states(journal.root, conversations, tags, empty)
    return [collect(adapter, f, journal, states, conv, tag, prompts)
            for tag in tags for conv in conversations]


def _spans(tokenizer, probes, prompts):
    spans = {}
    for uid, q in probes.items():
        if q["category"] == 5:
            require(not q["refs"], "adversarial target")
            continue
        ids, start = target(tokenizer, q["question"], q["refs"][0], prompts[uid]["ids"])
        spans[uid] = (len(ids), len(ids) - start)
    require(len(spans) == 1540 and tuple(map(sum, zip(*spans.values()))) == (13580, 10427),
            "wrong R reference population")
    return spans


def _grade(root, conversations, tokenizer, tags):
    job_hash = sha(root / "job.json")
    job = _check_job(root, conversations, tags)
    source = job["source_run"]
    states = _states(root, conversations, tags, job["state_content_sha256"]["F0"])
    prompts = prompt_set(tokenizer, conversations)
    probes = {q["id"]: q for c in conversations for q in c["questions"]}
    spans = _spans(tokenizer, probes, prompts)
    rows, sources = [], {}
    for tag in tags:
        for conv in conversations:
            cid = conv["id"]
            src = _source(conv, tag)
            sources[tag, cid] = src
            entry = checked(root, f"locomo/{tag}/{cid}")
            rows.extend(_check_rows(entry, src, states[src], conv["questions"], tag, prompts, tokenizer))
    for row in rows:
        if row["category"] != 5:
            require((row["target_tokens"], row["answer_tokens"]) == spans[row["id"]], "wrong R reference span")
    native, scores = summarize(rows, conversations, tags)
    for field in ("nll", "answer_nll"):
        native[field + "_pairs"] = nll_pairs(rows, tags, field)
    summary = dict(method=source["method"], source=source["chain_run_id"], conditions=list(tags),
                   native_R=native, job_sha256=job_hash)
    require(sha(root / "job.json") == job_hash, "native R job changed during scoring")
    return summary, scores, rows, probes, sources


def grade_locomo(root, conversations, tokenizer, conditions=CONDITIONS):
    """Return a verified native R summary and per-question scores without writing files."""
    summary, scores, *_ = _grade(Path(root), conversations, tokenizer, tuple(conditions))
    return summary, scores


def _question_record(row, flags, probes, sources):
    q = probes[row["id"]]
    return dict(**flags, source=sources[row["condition"], row["conversation_id"]],
                question=q["question"], refs=q["refs"], text=row["text"],
                stop_token_id=row["stop_token_id"], generated_tokens=row["generated_tokens"],
                direct_nll=row.get("nll"), answer_nll=row.get("answer_nll"))


def _verification(folder, summary, rows):
    counts = Counter(str(row["stop_token_id"]) for row in rows)
    return dict(method=summary["method"], n=len(rows), eos=dict(counts),
                summary=sha(folder / "summary.json"), pairs=summary["paired_sha256"],
                questions=sha(folder / "questions.jsonl.gz"))


def export_locomo(root, dest, conversations, tokenizer, conditions=CONDITIONS):
    """Verify the journal and atomically publish a new, self-contained score directory."""
    from .chain import publish_json

    root, dest = Path(root), Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    summary, scores, rows, probes, sources = _grade(root, conversations, tokenizer, tuple(conditions))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as scratch:
        folder = Path(scratch) / "grades"
        folder.mkdir()
        questions = folder / "questions.jsonl.gz"
        with gzip.GzipFile(filename=str(questions), mode="wb", mtime=0) as stream:
            for row, flags in zip(rows, scores, strict=True):
                info = _question_record(row, flags, probes, sources)
                stream.write((json.dumps(info, ensure_ascii=False, allow_nan=False) + "\n").encode())
        publish_json(folder / "paired.json", scores)
        summary["paired_sha256"] = sha(folder / "paired.json")
        publish_json(folder / "summary.json", summary)
        verification = _verification(folder, summary, rows)
        publish_json(folder / "verification.json", verification)
        require(sha(root / "job.json") == summary["job_sha256"], "native R job changed during export")
        folder.rename(dest)
    return verification


def export_or_verify(root, dest, conversations, tokenizer):
    """Resume a completed three-condition run only if every exported row still agrees."""
    root, dest = Path(root), Path(dest)
    if not dest.exists():
        return export_locomo(root, dest, conversations, tokenizer)
    require(dest.is_dir() and all((dest / name).is_file() for name in
            ("verification.json", "summary.json", "paired.json", "questions.jsonl.gz")),
            "incomplete LoCoMo export")
    receipt = read(dest / "verification.json")
    saved = read(dest / "summary.json")
    require(saved["job_sha256"] == sha(root / "job.json") and saved["conditions"] == list(CONDITIONS)
            and receipt["method"] == saved["method"] and receipt["n"] == 5958,
            "wrong LoCoMo export identity")
    for key, filename in (("summary", "summary.json"), ("pairs", "paired.json"),
                          ("questions", "questions.jsonl.gz")):
        require(receipt[key] == sha(dest / filename), "LoCoMo export digest differs: " + filename)

    summary, scores, rows, probes, sources = _grade(root, conversations, tokenizer, CONDITIONS)
    summary["paired_sha256"] = receipt["pairs"]
    require(hash_value(saved) == hash_value(summary)
            and hash_value(receipt) == hash_value(_verification(dest, summary, rows)),
            "LoCoMo summary differs from the journal")
    require(hash_value(read(dest / "paired.json")) == hash_value(scores),
            "LoCoMo paired scores differ from the journal")
    with gzip.open(dest / "questions.jsonl.gz", "rb") as stream:
        for line, row, flags in zip(stream, rows, scores, strict=True):
            expected = _question_record(row, flags, probes, sources)
            require(hash_value(json.loads(line)) == hash_value(expected), "LoCoMo question differs from the journal")
    require(sha(root / "job.json") == summary["job_sha256"], "native R job changed during verification")
    return receipt


def main(argv=None):
    import argparse
    from transformers import AutoTokenizer

    cli = argparse.ArgumentParser(description="Verify and grade a native R LoCoMo evaluation journal on CPU.")
    cli.add_argument("--root", type=Path, required=True, help="Method directory containing job.json")
    cli.add_argument("--out", type=Path, required=True, help="New score directory")
    cli.add_argument("--locomo", type=Path, required=True, help="Original locomo10.json")
    cli.add_argument("--tokenizer", type=Path, required=True, help="Local Qwen3 tokenizer directory")
    cli.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=CONDITIONS)
    args = cli.parse_args(argv)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    result = export_locomo(args.root, args.out, load_locomo(args.locomo), tokenizer, args.conditions)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
