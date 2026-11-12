"""Verify one-pass legacy batching, held-out isolation and immutable labels."""
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_v75_simple_component as component
import prepare_v75_simple_sample as sample


def source(tmp_path):
    root = tmp_path / "sample"
    root.mkdir()
    worlds, groups = [], []
    for family in sample.FAMILIES:
        per_world = 12 if family == "multi_attribute" else 4
        for index in range(4):
            group = f"train:{family}:g{index}"
            ids = []
            for variant in sample.VARIANTS:
                identifier = group + ":" + variant
                ids.append(identifier)
                absent = variant == "absent"
                questions = [{"id": group + ":q" + str(q), "question": "What color is the key?",
                    "answer": "unknown" if absent else "red", "recall": [] if absent else ["A red key."],
                    "kind": "absent" if absent else "memory", "needs_recall": not absent}
                    for q in range(per_world // 4 if absent else per_world)]
                worlds.append({"schema": sample.WORLD_SCHEMA, "id": identifier, "group_id": group,
                    "split": "train", "family": family, "difficulty": sample.FAMILIES.index(family),
                    "variant": variant, "blocks": ["A blue key." if absent else "A red key."],
                    "questions": questions, "metadata": {"source": "synthetic"}})
            groups.append({"family": family, "group_id": group, "world_ids": ids})
    payload = b"".join((json.dumps(world) + "\n").encode() for world in worlds)
    (root / "train.jsonl").write_bytes(payload)
    manifest = {"schema": sample.SCHEMA, "status": "complete",
        "data_role": "independent_diagnostic_sample", "formal_training": False, "test_opened": False,
        "files": {"train.jsonl": {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}},
        "selected_groups": {"train": groups, "val": [{"group_id": "heldout:val"}]},
        "counts": {"train": {"worlds": len(worlds), "questions": sum(len(w["questions"]) for w in worlds)}}}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root, worlds


def test_full_once_batches_distinct_mothers_original_labels_and_no_val_reads(tmp_path):
    root, worlds = source(tmp_path)
    before = copy.deepcopy(worlds)
    built = component.prepare(root, tmp_path / "component.json")
    assert built["schema"] == "v75_extra_train_component_v1"
    assert built["worlds"] == before
    assert built["kind"] == "simple"
    assert not (root / "val.jsonl").exists()  # No validation payload is required or opened.
    indexed = {(w["id"], q["id"]): (w, q) for w in worlds for q in w["questions"]}
    seen, shapes = Counter(), Counter()
    for batch in built["batches"]:
        refs = [(ref["world_id"], ref["question_id"]) for ref in batch]
        pairs = [indexed[ref] for ref in refs]
        assert len({w["group_id"] for w, q in pairs}) == 4
        assert len({w["family"] for w, q in pairs}) == 1
        kinds = Counter(q["kind"] for w, q in pairs)
        assert kinds in ({"memory": 4}, {"memory": 3, "absent": 1})
        shapes[tuple(sorted(kinds.items()))] += 1
        seen.update(refs)
    assert seen == Counter({ref: 1 for ref in indexed})
    assert len(built["batches"]) == 63
    assert built["provenance"]["counts"]["updates_by_shape"] == {"3M1A": 28, "4M": 35}
    assert built["provenance"]["validation_used_for_training"] is False
    assert component.make_batches(list(reversed(worlds))) == built["batches"]


def test_cannot_satisfy_counts_by_repeating_or_relabeling(tmp_path):
    _, worlds = source(tmp_path)
    worlds[0]["questions"].pop()
    before = copy.deepcopy(worlds)
    with pytest.raises(ValueError, match="without repeats or relabeling"):
        component.make_batches(worlds)
    assert worlds == before


def test_hash_mismatch_rejected_before_component_output(tmp_path):
    root, _ = source(tmp_path)
    path = root / "train.jsonl"
    path.write_bytes(path.read_bytes().replace(b"red", b"tan"))
    out = tmp_path / "component.json"
    with pytest.raises(ValueError, match="TRAIN bytes differ"):
        component.prepare(root, out)
    assert not out.exists()


def test_parent_group_overlap_and_nontrain_payload_rejected(tmp_path):
    root, _ = source(tmp_path)
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["selected_groups"]["val"][0]["group_id"] = manifest["selected_groups"]["train"][0]["group_id"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="crosses TRAIN and VAL"):
        component.prepare(root, tmp_path / "component.json")


def test_existing_output_is_never_replaced(tmp_path):
    root, _ = source(tmp_path)
    out = tmp_path / "component.json"
    out.write_text("keep")
    with pytest.raises(FileExistsError):
        component.prepare(root, out)
    assert out.read_text() == "keep"
