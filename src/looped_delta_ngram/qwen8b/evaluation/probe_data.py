"""Pinned MATH-128 and HumanEval-64 records. Keep references out of decoding.

For NLL, encode the stored question and reference separately with no delimiter
or appended EOS. Chat math generation instead renders the problem in a new prompt.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from .compat.retention import CODE_SALT, GRADING_FOLDER, MATH_SALT, PROBE_FOLDER, PROTOCOL

PROBE_DIR = Path("data") / PROBE_FOLDER
GRADING_DIR = Path("data") / GRADING_FOLDER
MANIFEST_SHA256 = "8763650b20acb71dded34c67c2e9d4502d84add2dd53df0080e3f8fecb9b060d"
RECORDS_SHA256 = "bf2baa38735562f62407e798954cf132c50b49ee21a110e8df0a19f907f39d68"
GRADING_MANIFESTS = {
    "math": ("math500", "answers.json", "660102b5fd8b4b837cf6eb3848e6657878ff3770f43196a55a60c8e2503702ed"),
    "code": ("humaneval", "problems.json", "64535b13f4fdf5ee2fb3cce0bc315e6f91565cfaeb75b65a6b4a9f8f4c15baaf"),
}
COUNTS = {"math": 128, "code": 64}
MAX_NEW_TOKENS = {"math": 1024, "code": 256}
STOP_STRINGS = {"math": (),
                "code": ("\nclass", "\ndef", "\n#", "\n@", "\nif", "\nprint")}
MATH_PROMPT = ("Solve the following mathematics problem. Show your reasoning, then end with "
               "your final answer in \\boxed{{...}}.\n\nProblem:\n{problem}\n\nSolution:\n")


def _sha(blob):
    return hashlib.sha256(blob).hexdigest()


def _require(ok, error):
    if not ok:
        raise ValueError(error)


def _verified(path, sha):
    payload = path.read_bytes()
    _require(_sha(payload) == sha, f"SHA-256 mismatch for {path}")
    return payload


def _records(data_dir):
    directory = PROBE_DIR if data_dir is None else Path(data_dir)
    meta = json.loads(_verified(directory / "manifest.json", MANIFEST_SHA256))
    _require(meta["protocol"] == PROTOCOL and meta["version"] == 2 and
             meta["files"]["records.jsonl"] == RECORDS_SHA256, "wrong reference protocol")
    raw = _verified(directory / "records.jsonl", RECORDS_SHA256)
    rows = [json.loads(line) for line in raw.splitlines()]
    expected = [(kind, uid) for kind in COUNTS for uid in meta["task_ids"][kind]]
    _require(all(len(meta["task_ids"][k]) == n for k, n in COUNTS.items())
             and len(set(uid for _, uid in expected)) == len(expected)
             and [(r["domain"], r["task_id"]) for r in rows] == expected, "population or order mismatch")
    for r in rows:
        for name, field in (("prompt", "prompt_sha256"), ("completion", "reference_sha256")):
            _require(r[name] and _sha(r[name].encode("utf-8")) == r[field], f"invalid {name}: {r['task_id']}")
    return rows, meta


def load_probes(data_dir=None):
    """Return raw text, preserving all whitespace. No grading keys or tests."""
    rows, _ = _records(data_dir)
    return [dict(id=r["task_id"], task_id=r["task_id"], kind=r["domain"], question=r["prompt"],
                 reference=r["completion"], prompt_sha256=r["prompt_sha256"],
                 reference_sha256=r["reference_sha256"]) for r in rows]


def _selected(kind, prompts):
    if kind == "code":
        _require(set(prompts) == {f"HumanEval/{n}" for n in range(164)}, "wrong HumanEval population")
        return sorted(prompts, key=lambda uid: _sha((CODE_SALT + uid).encode()))[:64]
    # Hamilton proportional allocation, then deterministic sampling within each stratum.
    strata = defaultdict(list)
    for uid, item in prompts.items():
        strata[item["subject"], item["level"]].append(uid)
    total = len(prompts)
    count = COUNTS["math"]
    quotas = {k: count * len(v) // total for k, v in strata.items()}
    order = sorted(strata, key=lambda k: (-(count * len(strata[k]) % total), k))
    for k in order[:count - sum(quotas.values())]:
        quotas[k] += 1
    return sorted(uid for k, group in strata.items()
                  for uid in sorted(group, key=lambda uid: _sha((MATH_SALT + uid).encode()))[:quotas[k]])


def _grading(kind, data_dir):
    _require(kind in COUNTS, "expected math or code")
    subdir, keys, pin = GRADING_MANIFESTS[kind]
    root = (GRADING_DIR if data_dir is None else Path(data_dir)) / subdir
    meta = json.loads(_verified(root / "manifest.json", pin))

    def indexed(name):
        records = json.loads(_verified(root / name, meta["files"][name]))
        by_id = {r["task_id"]: r for r in records}
        _require(len(by_id) == len(records) == meta["task_count"], f"invalid ID count in {name}")
        return by_id

    prompts, grades = indexed("prompts.json"), indexed(keys)
    _require(prompts.keys() == grades.keys(), "grading ID mismatch")
    chosen = _selected(kind, prompts)
    return {uid: grades[uid] for uid in chosen}, prompts, meta


def load_grading(kind, data_dir=None):
    """Project official grading keys to the locked IDs. No candidate code is evaluated here."""
    return _grading(kind, data_dir)[0]


def _check_code(text, name):
    # Parse only trusted, pinned official material. Never import or run a solution or test.
    _require(any(isinstance(node, ast.FunctionDef) and node.name == name for node in ast.parse(text).body),
             f"missing declared function {name}")


def audit(data_dir=None, grading_dir=None):
    """Cross-check the NLL, expanded generation, raw prompts, and official scoring populations."""
    rows, manifest = _records(data_dir)
    report = {"protocol": PROTOCOL, "manifest_sha256": MANIFEST_SHA256, "records_sha256": RECORDS_SHA256,
              "model_loaded": False, "code_executed": False, "groups": {}}
    for kind, count in COUNTS.items():
        grades, raw, meta = _grading(kind, grading_dir)
        selected = [r for r in rows if r["domain"] == kind]
        ids = [r["task_id"] for r in selected]
        _require(ids == list(grades) and len(ids) == count, f"{kind} selection or order mismatch")
        source = manifest["sources"][kind]
        hash_key = "source_sha256" if kind == "math" else "source_gzip_sha256"
        _require(all(meta[key] == source[key] for key in ("source_revision", hash_key)), "source mismatch")
        for r in selected:
            uid = r["task_id"]
            p, g = raw[uid], grades[uid]
            if kind == "math":
                _require(MATH_PROMPT.format(problem=p["problem"]) == r["prompt"], f"prompt differs: {uid}")
                _require("\\boxed{" + g["answer"] + "}" in r["completion"], f"official box differs: {uid}")
            else:
                _require(p["prompt"] == g["prompt"] == r["prompt"], f"prompt differs: {uid}")
                _check_code(r["prompt"] + r["completion"], g["entry_point"])
                _check_code(g["test"], "check")
        group = {"count": count, "ordered_ids_sha256": _sha("\n".join(ids).encode()),
                 "selection_matches": True, "raw_prompts_verified": count,
                 "reference_check": "official_box_present" if kind == "math" else "static_ast_entry_point_and_check",
                 "grading_manifest_sha256": GRADING_MANIFESTS[kind][2], "grading_files_sha256": meta["files"],
                 "source_revision": source["source_revision"], "max_new_tokens": MAX_NEW_TOKENS[kind],
                 "stop_strings": list(STOP_STRINGS[kind])}
        report["groups"][kind] = group
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="root of the two retention directories")
    parser.add_argument("--data-dir", type=Path, help="override the reference probe directory")
    parser.add_argument("--grading-dir", type=Path, help="override the grading keys directory")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = audit(args.data_dir or args.data / PROBE_FOLDER, args.grading_dir or args.data / GRADING_FOLDER)
    result = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(result + "\n")
    else:
        print(result)


if __name__ == "__main__":
    main()
