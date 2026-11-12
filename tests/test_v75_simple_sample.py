"""CPU-only provenance, group isolation and unchanged readout supervision."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_v75_simple_sample as sample


def fixture_source(path, *, reverse=False, mutate=None):
    path.mkdir()
    manifest = {"status": "complete", "files": {
        "worlds.jsonl": {"sha256": "declared-worlds-not-opened"},
        "test.jsonl": {"sha256": "test-deliberately-not-created"}}}
    original = {}
    for split in ("train", "val"):
        rows = []
        for family in sample.FAMILIES:
            for index in range(4):
                group = f"{split}:{family}:{index}"
                for variant in sample.VARIANTS:
                    absent = variant == "absent"
                    color = "blue" if variant == "counterfactual" else "red"
                    fact = f"Alice has a {color} key."
                    row = {"schema": sample.WORLD_SCHEMA, "id": group + ":" + variant,
                        "group_id": group, "split": split, "family": family,
                        "difficulty": sample.FAMILIES.index(family), "variant": variant,
                        "blocks": ["Bob has a red key." if absent else fact],
                        "questions": [{"id": group + ":q0", "question": "What color is Alice's key?",
                            "answer": "unknown" if absent else color, "recall": [] if absent else [fact],
                            "kind": "absent" if absent else "memory", "needs_recall": not absent}],
                        "metadata": {"source": "synthetic", "literal_unicode": "caf\u00e9"}}
                    rows.append(row)
        if mutate:
            rows = mutate(split, rows)
        if reverse:
            rows.reverse()
        payload = b"".join((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8") for row in rows)
        (path / (split + ".jsonl")).write_bytes(payload)
        manifest["files"][split + ".jsonl"] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        original[split] = {row["id"]: row for row in rows}
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return original


def test_complete_groups_deterministic_and_source_records_unchanged(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    originals = fixture_source(first)
    fixture_source(second, reverse=True)
    outputs = [tmp_path / "out1", tmp_path / "out2"]
    manifests = [sample.prepare(source, out, train_groups=2, val_groups=1)
                 for source, out in zip((first, second), outputs)]
    result = manifests[0]
    assert result["data_role"] == "independent_diagnostic_sample"
    assert result["formal_training"] is False and result["training_schedule_created"] is False
    assert result["test_opened"] is False and result["source_worlds_opened"] is False
    assert result["counts"]["train"]["mother_groups"] == 10
    assert result["counts"]["val"]["mother_groups"] == 5
    assert result["source_worlds_sha256_declared"] == "declared-worlds-not-opened"
    selected = {}
    for split, amount in (("train", 2), ("val", 1)):
        assert (outputs[0] / (split + ".jsonl")).read_bytes() == (outputs[1] / (split + ".jsonl")).read_bytes()
        rows = [json.loads(line) for line in (outputs[0] / (split + ".jsonl")).read_bytes().splitlines()]
        assert len(rows) == len(sample.FAMILIES) * amount * 3
        selected[split] = {row["group_id"] for row in rows}
        for row in rows:
            assert row == originals[split][row["id"]]
        for family in sample.FAMILIES:
            candidates = {row["group_id"] for row in originals[split].values() if row["family"] == family}
            expected = sorted(candidates, key=lambda group: (sample.selection_hash(17, split, family, group), group))[:amount]
            assert {row["group_id"] for row in rows if row["family"] == family} == set(expected)
            for group in expected:
                assert {row["variant"] for row in rows if row["group_id"] == group} == set(sample.VARIANTS)
    assert selected["train"].isdisjoint(selected["val"])


def test_corrupt_source_rejected_before_any_output(tmp_path):
    source, out = tmp_path / "source", tmp_path / "out"
    fixture_source(source)
    path = source / "train.jsonl"
    path.write_bytes(path.read_bytes().replace(b"red", b"tan"))
    with pytest.raises(ValueError, match="hash differs"):
        sample.prepare(source, out, train_groups=1, val_groups=1)
    assert not out.exists()


@pytest.mark.parametrize("error", ["missing_variant", "duplicate_variant", "cross_split", "test_row"])
def test_invalid_group_provenance_rejected(tmp_path, error):
    def mutate(split, rows):
        if error == "missing_variant" and split == "train":
            return rows[1:]
        if error == "duplicate_variant" and split == "train":
            return rows + [rows[0]]
        if error == "cross_split" and split == "val":
            for row in rows:
                row["group_id"] = row["group_id"].replace("val:", "train:")
        if error == "test_row" and split == "train":
            rows[0]["split"] = "test"
        return rows
    source, out = tmp_path / "source", tmp_path / "out"
    fixture_source(source, mutate=mutate)
    with pytest.raises(ValueError):
        sample.prepare(source, out, train_groups=1, val_groups=1)
    assert not out.exists()


def test_small_sample_can_supply_v7_readout_targets_without_schema_rewrite(tmp_path):
    from v7_text_contract import target_text
    from v7_readout import score_output
    source, out = tmp_path / "source", tmp_path / "out"
    fixture_source(source)
    sample.prepare(source, out, train_groups=1, val_groups=1)
    for row in map(json.loads, (out / "val.jsonl").read_text(encoding="utf-8").splitlines()):
        for question in row["questions"]:
            for arm in ("R", "X"):
                target = target_text(question, arm=arm)
                score = score_output(target, True, question["answer"], arm=arm,
                    kind=question["kind"], needs_recall=question["needs_recall"],
                    support=question["recall"], family=row["family"])
                assert score["strict_answer_correct"]
