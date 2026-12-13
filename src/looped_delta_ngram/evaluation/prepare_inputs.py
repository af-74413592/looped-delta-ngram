"""Build the shared seven-task source and probe manifest. No model, no GPU.

Sources: the released seven-task component (papers 1 and 2), in the original
Swift training-file order. Each training row becomes one source block,
``prompt + " " + target``, i.e. one write. Questions are the released prompts
without their final "\\nAnswer:" cue; the 8B question template adds its own
answer format. Held-out probes are never written. The seen-support probes are
paper 2's seen64 list (sha256(source_row_id) ascending, first 64 per task).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

from ..qwen8b.evaluation.compat.chain_format import INPUT_SCHEMA as SCHEMA, SEEN_PROTOCOL

TASKS = ("sme", "nav", "hye", "afb", "sqi", "mkd", "amh")
TRAIN_PER_TASK, PROBES_PER_TASK = 5000, 64
ANSWER_CUE = "\nAnswer:"
SEEN_SELECTION = "sha256(source_row_id UTF-8), ascending; first64 per task"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def question_text(prompt: str) -> str:
    if not prompt.endswith(ANSWER_CUE):
        raise ValueError("released prompts end with the Answer cue")
    question = prompt[:-len(ANSWER_CUE)]
    if not question.strip() or "Answer:" in question:
        raise ValueError("question text must be nonempty and carry no answer cue")
    return question


def _lemma(text: str) -> str:
    """Use the actual prompt, even when validating a rendered input without raw metadata."""
    _, marker, tail = text.partition("\nLemma: ")
    lemma, sep, _ = tail.partition("\nFeatures: ")
    if not marker or not sep or not lemma.strip() or "\n" in lemma or "\nLemma: " in tail:
        raise ValueError("missing or ambiguous lemma in task prompt")
    return unicodedata.normalize("NFC", lemma.strip())


def _seen_order(task: str) -> list[tuple[int, str]]:
    # The paper-2 IDs refer to Swift file offsets, not SIGMORPHON source row IDs.
    rows = [(i, f"{task}:export-row:{i}") for i in range(TRAIN_PER_TASK)]
    return sorted(rows, key=lambda pair: (hashlib.sha256(pair[1].encode()).digest(), pair[1]))[:PROBES_PER_TASK]


def _validate_content(content: dict) -> None:
    if (content.get("task_order") != list(TASKS)
            or [t["task"] for t in content["tasks"]] != list(TASKS)
            or content.get("seen_selection") != SEEN_SELECTION
            or content["bindings"].get("seen64_protocol") != SEEN_PROTOCOL):
        raise ValueError("chain task order or seen64 protocol differs")
    probe_ids = set()
    for record in content["tasks"]:
        task, sources = record["task"], record["sources"]
        if (len(sources) != TRAIN_PER_TASK or len({r["row_id"] for r in sources}) != TRAIN_PER_TASK
                or any(type(r["index"]) is not int or r["index"] != i for i, r in enumerate(sources))):
            raise ValueError("invalid training population or order: " + task)
        train_lemmas = {_lemma(row["text"]) for row in sources}
        for group in ("test", "seen"):
            if len(record[group]) != PROBES_PER_TASK:
                raise ValueError(f"unexpected {group} population: " + task)
            for probe in record[group]:
                if (probe["id"] in probe_ids or probe["set"] != group or probe["task"] != task
                        or not probe["id"].startswith(group + ":") or "Answer:" in probe["question"]):
                    raise ValueError("duplicate or invalid probe: " + probe["id"])
                probe_ids.add(probe["id"])
                refs = probe["references"]
                if (not isinstance(refs, list) or probe["target"] not in refs
                        or any(not isinstance(r, str) or not r.strip() for r in refs)):
                    raise ValueError("invalid references for " + probe["id"])
                if group == "test" and _lemma(probe["question"]) in train_lemmas:
                    raise ValueError("held-out lemma overlaps training: " + probe["id"])
        for probe, (index, export_id) in zip(record["seen"], _seen_order(task), strict=True):
            source = sources[index]
            if (probe["id"] != "seen:" + export_id or type(probe["source_index"]) is not int
                    or probe["source_index"] != index or probe["row_id"] != source["row_id"]
                    or probe["references"] != [probe["target"]]
                    or probe["question"] + ANSWER_CUE + " " + probe["target"] != source["text"]):
                raise ValueError("seen64 selection, source or answer differs: " + task)


def build(dataset: Path, seen_path: Path) -> dict:
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if tuple(manifest["task_order"]) != TASKS:
        raise ValueError("released task order differs")
    bound = {}

    def checked(relative: str) -> Path:
        path = dataset / relative
        digest = file_sha256(path)
        if manifest["files"][relative]["sha256"] != digest:
            raise ValueError("dataset file differs from its release manifest: " + relative)
        bound[relative] = digest
        return path

    order = json.loads(checked("provenance/ordered_row_ids.json").read_text(encoding="utf-8"))
    exported = read_jsonl(checked("evaluation/task_probes64.jsonl"))
    seen = json.loads(seen_path.read_text(encoding="utf-8"))
    if (seen.get("selection_uses_outcomes") is not False or seen.get("task_order") != list(TASKS)
            or seen.get("protocol") != SEEN_PROTOCOL or seen.get("selection") != SEEN_SELECTION
            or seen.get("template") != "qwen3_8" or seen.get("enable_thinking") is not False
            or [r["task"] for r in seen["records"]] != [t for t in TASKS for _ in range(PROBES_PER_TASK)]):
        raise ValueError("unexpected seen64 selection")
    tasks = []
    for task in TASKS:
        train = read_jsonl(checked(f"raw/{task}/train.jsonl"))
        swift = read_jsonl(checked(f"swift_train/{task}.jsonl"))
        probes = read_jsonl(checked(f"raw/{task}/probe.jsonl"))
        if (len(train), len(swift), len(probes)) != (TRAIN_PER_TASK, TRAIN_PER_TASK, PROBES_PER_TASK):
            raise ValueError("unexpected task size: " + task)
        if [row["row_id"] for row in train] != order[task]["train"]:
            raise ValueError("training rows are not in provenance order: " + task)
        if [row["row_id"] for row in probes] != order[task]["probe"]:
            raise ValueError("probe rows are not in provenance order: " + task)
        if any(row["language"] != task or _lemma(row["prompt"]) != unicodedata.normalize("NFC", row["lemma"])
               for row in train + probes):
            raise ValueError("language or lemma differs from the released prompt: " + task)
        for row, message in zip(train, swift):
            user, assistant = message["messages"]
            if (user["role"], assistant["role"]) != ("user", "assistant"):
                raise ValueError("unexpected Swift message roles")
            if user["content"] != row["prompt"] or assistant["content"] != row["target"]:
                raise ValueError("raw and Swift training representations differ: " + task)
        sources = [{"index": i, "row_id": row["row_id"], "text": row["prompt"] + " " + row["target"]}
                   for i, row in enumerate(train)]
        export = [row for row in exported if row["task"] == task]
        if [(e["task_id"], e["prompt"], e["target"], e["references"]) for e in export] != [
                (p["row_id"], p["prompt"], p["target"], p["references"]) for p in probes]:
            raise ValueError("probe export differs from raw probes: " + task)
        test = [{"id": "test:" + p["row_id"], "set": "test", "task": task, "question": question_text(p["prompt"]),
                 "references": list(p["references"]), "target": p["target"]} for p in probes]
        support = [record for record in seen["records"] if record["task"] == task]
        selected = _seen_order(task)
        origin = seen["sources"][task]
        if (origin["raw_sha256"] != bound[f"swift_train/{task}.jsonl"]
                or origin["selected_row_ids"] != [export_id for _, export_id in selected]):
            raise ValueError("seen64 training file or selected rows differ: " + task)
        seen_rows = []
        for record, (index, export_id) in zip(support, selected, strict=True):
            row = train[index]
            if (type(record["source_row_index"]) is not int or record["source_row_index"] != index
                    or record["source_row_id"] != export_id or record["task_id"] != "seen64:" + export_id
                    or record["source_record_sha256"] != hashlib.sha256(canonical(swift[index])).hexdigest()
                    or record["prompt"] != row["prompt"] or record["completion"] != row["target"]
                    or record["answers"] != [row["target"]]):
                raise ValueError("seen64 row does not match the selected training row: " + export_id)
            seen_rows.append({"id": "seen:" + record["source_row_id"], "set": "seen", "task": task,
                              "question": question_text(record["prompt"]),
                              "references": list(record["answers"]), "target": row["target"],
                              "source_index": index, "row_id": row["row_id"]})
        tasks.append({"task": task, "sources": sources, "test": test, "seen": seen_rows})
    content = {
        "schema": SCHEMA, "task_order": list(TASKS),
        "source_rendering": "prompt + ' ' + target; one block (one write) per training row; Swift file order",
        "question_rendering": "released prompt without the final '\\nAnswer:' cue; the 8B template adds the format",
        "held_out_rule": "test probes are read-only queries and are never written",
        "seen_selection": seen["selection"],
        "bindings": {"dataset_files": bound, "dataset_manifest_sha256": file_sha256(dataset / "manifest.json"),
                     "seen64_sha256": file_sha256(seen_path), "seen64_protocol": seen["protocol"]},
        "tasks": tasks,
    }
    _validate_content(content)
    return {"content": content, "content_sha256": hashlib.sha256(canonical(content)).hexdigest()}


def load_inputs(path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload["content"].get("schema") != SCHEMA:
        raise ValueError("unexpected chain input schema")
    if hashlib.sha256(canonical(payload["content"])).hexdigest() != payload["content_sha256"]:
        raise ValueError("chain input content hash differs")
    _validate_content(payload["content"])
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, help="seven_tasks component directory")
    parser.add_argument("--seen", required=True, help="paper 2 seen64.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    payload = build(Path(args.dataset), Path(args.seen))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    tasks = payload["content"]["tasks"]
    print(json.dumps({"output": str(output), "content_sha256": payload["content_sha256"],
                      "file_sha256": file_sha256(output),
                      "sources": sum(len(t["sources"]) for t in tasks),
                      "test": sum(len(t["test"]) for t in tasks),
                      "seen": sum(len(t["seen"]) for t in tasks)}))


if __name__ == "__main__":
    main()
