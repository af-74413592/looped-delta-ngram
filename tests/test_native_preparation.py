"""Native retokenization, immutable inputs and all-step collective admission."""
import copy
import gzip
import hashlib
import json

import numpy as np
import pytest

from looped_delta_ngram.compat.native_inputs import (
    archived_source_texts, attach_archived_text, normalized_original_text, recover_source_text)
from looped_delta_ngram.compat import native_inputs
from looped_delta_ngram.qwen38.mean_slot import prepare as prep
from looped_delta_ngram.qwen38.mean_slot.data import (
    FrozenTokenizedData, StreamRecipe, TokenizedQA, TokenizedRaw, TokenizedUpdateStream)
from looped_delta_ngram.qwen38.mean_slot.schedule import QueryBlock, WriteBlock


class NativeTokenizer:
    eos_token_id = 2000
    unk_token_id = None
    chat_template = "native-test-chat"

    def get_vocab(self):
        return {**{chr(index): index + 1 for index in range(1300)}, "<|im_end|>": self.eos_token_id}

    def convert_tokens_to_ids(self, token):
        assert token == "<|im_end|>"
        return self.eos_token_id

    def encode(self, text, *, add_special_tokens=False):
        return [self.eos_token_id] if text == "<|im_end|>" else [ord(char) + 1 for char in text]

    def decode(self, ids, *, skip_special_tokens=False):
        return "".join("<|im_end|>" if index == self.eos_token_id else chr(index - 1) for index in ids)

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": self.encode(text), "offset_mapping": [(index, index + 1) for index in range(len(text))]}

    def apply_chat_template(self, messages, **kwargs):
        return "USER:" + messages[0]["content"] + "\nASSISTANT:"


def _world(identifier, split, count, family="babi_qa1"):
    return {"id": identifier, "group_id": identifier + "-group", "split": split, "family": family,
        "blocks": ["s" * count], "questions": [{"id": identifier + "-q", "question": "Where?",
            "answer": "here", "needs_recall": True, "recall": ["It is here."], "kind": "memory"}]}


def _plan(worlds):
    return {"items": [{"id": world["id"] + "-item", "world_id": world["id"],
        "question_id": world["questions"][0]["id"], "world_sha256": prep.canonical(world),
        "question_sha256": prep.canonical(world["questions"][0])} for world in worlds]}


def fixture_bundle():
    families = ("babi_qa1", "controlled_relation_time", "hotpotqa")
    train = [_world("train-" + str(index), "train", length, families[index % 3])
             for index, length in enumerate([4] * 7 + [129] * 5 + [257] * 4)]
    val = [_world("val-" + str(index), "val", 4 + 128 * (index % 3)) for index in range(16)]
    test = [_world("test-" + str(index), "test", 4 + 128 * (index % 3)) for index in range(7)]
    refs = [{"world_id": world["id"], "question_id": world["questions"][0]["id"]} for world in train]
    documents = []
    for split, count, base in (("train", 9, 1000), ("val", 24, 500)):
        for index in range(count):
            surface = chr(base + index) * 2048
            digest = hashlib.sha256(surface.encode()).hexdigest()
            documents.append({"id": "doc-" + split + str(index), "group_id": "raw-" + split + str(index),
                "source": "books", "split": split, "text": surface,
                "text_sha256": digest, "normalized_text_sha256": digest})
    return {"worlds": train + val + test, "qa_entries": [{"questions": refs[i:i + 4]} for i in range(0, len(refs), 4)],
        "validation_plan": _plan(val), "test_plan": _plan(test),
        "drift_plan": {"worlds": [{"world_id": world["id"], "world_sha256": prep.canonical(world)} for world in val]},
        "documents": lambda: iter(documents), "entities": ["Protected Person"], "max_windows_per_document": 4,
        "raw_validation_groups": ["raw-val" + str(i) for i in range(24)], "receipt": {"dataset_sha256": "a" * 64}}


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    bundle = fixture_bundle()
    monkeypatch.setattr(prep, "read_frozen_bundle", lambda config: bundle)
    result = prep.prepare({"planned_endpoint_updates": 23}, tmp_path, tokenizer=NativeTokenizer())
    return tmp_path, result


def test_default_recipe_bytes_and_hash_are_unchanged():
    expected = {"schema": "qwen38_tokenized_stream_recipe", "seed": 17, "order": "fixed", "exhaustion": "cycle",
        "raw_prefix_tokens": 128, "qa_trajectories_per_update": 4, "qa_updates_per_raw": 4, "shuffle_algorithm": "sha256_sort"}
    recipe = StreamRecipe(seed=17, order="fixed", exhaustion="cycle", raw_prefix_tokens=128)
    assert recipe.state_dict() == expected
    assert recipe.sha256 == "b8e13bd90ac7784926bdbbc732414c2881f47752caa09a84379cf7bd52918374"


def test_every_registered_frozen_family_maps_to_the_original_course_category():
    # Counts copied from the registered frozen QA manifest's updates_by_family;
    # its SHA256 is pinned by the compatibility reader, not selected by a model.
    updates = {"babi_qa1": 12164, "babi_qa2": 12224, "broad_color": 45,
        "controlled_relation_time": 9349, "hotpotqa": 4605, "latest_value": 45,
        "many_fact": 45, "multi_attribute": 135, "simple_color": 45}
    grouped = {category: sum(count for family, count in updates.items()
        if prep._family({"family": family}) == category) for category in ("babi", "controlled", "hotpot")}
    assert sum(updates.values()) == 38657
    assert grouped == {"babi": 24388, "controlled": 9664, "hotpot": 4605}


@pytest.mark.parametrize("invalid", [True, False, 0, -1, 1., "1", None])
def test_recipe_rejects_nonpositive_or_noninteger_owner_count(invalid):
    with pytest.raises(ValueError, match="positive integer"):
        StreamRecipe(seed=17, order="fixed", exhaustion="cycle", raw_prefix_tokens=128, qa_trajectories_per_update=invalid)


def test_single_qa_owner_cursor_and_exact_restore():
    data = FrozenTokenizedData(tuple(TokenizedQA(str(i), "world", ((1, 2),), (3,), (4,)) for i in range(3)),
                               (TokenizedRaw("raw", tuple(range(2048))),))
    recipe = StreamRecipe(seed=17, order="fixed", exhaustion="cycle", raw_prefix_tokens=128, qa_trajectories_per_update=1)
    stream = TokenizedUpdateStream(data, recipe)
    for _ in range(7):
        assert len(stream.peek().trajectories) == 1
        stream.commit()
    state = stream.state_dict()
    assert state["qa_cursor"] == {"records_consumed": 6, "epoch": 2, "offset": 0}
    assert state["raw_cursor"] == {"records_consumed": 1, "epoch": 1, "offset": 0}
    restored = TokenizedUpdateStream.from_state_dict(data, recipe, state)
    for _ in range(14):
        assert restored.peek() == stream.peek()
        restored.commit()
        stream.commit()
    assert restored.state_dict() == stream.state_dict()


def test_native_preparation_buckets_tail_budget_and_exact_replay(prepared):
    root, manifest = prepared
    assert manifest["qa"]["original_questions"] == 16
    assert manifest["qa"]["retained_questions"] == 12
    assert {key: value["dropped"] for key, value in manifest["qa"]["buckets"].items()} == {"1": 3, "2": 1, "3": 0}
    assert manifest["collective_alignment"]["steps"] == 23
    assert manifest["collective_alignment"]["updates_by_kind"] == {"qa": 19, "raw": 4}
    assert manifest["replay_by_rank"]["qa"]["complete_passes"] == 6
    assert manifest["qa"]["planned_prefixes"]["qa_steps"] == 19
    assert manifest["qa"]["planned_prefixes"]["question_exposures"] == 76
    assert sum(manifest["qa"]["planned_prefixes"]["family_exposures"].values()) == 76
    assert manifest["qa"]["planned_prefixes"]["includes_all_cyclic_replays"] is True
    assert manifest["replay_by_rank"]["raw"]["complete_passes"] == 2
    assert manifest["raw"]["train_fragments"] == 8
    assert len(manifest["raw"]["discarded_rank_tail_ids"]) == 1
    ranks = [prep.load_prepared(root, rank) for rank in range(4)]
    for _ in range(23):
        plans = [rank.stream.peek() for rank in ranks]
        assert all(prep.plan_signature(plan) == prep.plan_signature(plans[0]) for plan in plans)
        if plans[0].kind == "raw":
            assert len({plan.trajectories[0].world_id for plan in plans}) == 4
            for plan in plans:
                operations = plan.trajectories[0].operations
                assert sum(isinstance(op, WriteBlock) for op in operations) == 12
                assert sum(isinstance(op, QueryBlock) for op in operations) == 3
                assert plan.target_count == 1536
        for rank in ranks:
            rank.stream.commit()


def test_native_evaluation_and_drift_outputs(prepared):
    root, manifest = prepared
    val = prep.load_evaluation_records(root, "VAL320")
    test = prep.load_evaluation_records(root, "TEST3095")
    assert len(val) == 16 and len(test) == 7
    assert all(row["target_ids"][-1] == NativeTokenizer.eos_token_id for row in val + test)
    assert all(row["reference"]["answer"] == "here" for row in val + test)
    assert all(0 < len(block) <= 128 for row in val + test for block in row["source_blocks"])
    records = prep.load_drift_records(root)
    assert len(records) == 16
    assert sum(len(record["segments"]) for record in records) == 256
    assert sum(len(segment["token_ids"]) for record in records for segment in record["segments"]) == 32768
    pool = np.load(root / "validation.npy", allow_pickle=False)
    assert pool.dtype == np.int32 and pool.shape == (384, 128)
    assert pool.min() >= 501
    raw = prep.load_raw_validation_records(root)
    assert len(raw) == len({row["group_id"] for row in raw}) == 24
    assert all(len(row["token_ids"]) == 2048 for row in raw)


def test_preparation_is_deterministic_immutable_and_detects_tampering(prepared, monkeypatch):
    root, result = prepared
    monkeypatch.setattr(prep, "read_frozen_bundle", lambda config: fixture_bundle())
    assert prep.prepare({"planned_endpoint_updates": 23}, root, tokenizer=NativeTokenizer()) == result
    with pytest.raises(ValueError, match="immutable"):
        prep.prepare({"planned_endpoint_updates": 24}, root, tokenizer=NativeTokenizer())
    with (root / "rank_0.json.gz").open("ab") as stream:
        stream.write(b"broken")
    with pytest.raises(ValueError, match="SHA256"):
        prep.load_prepared(root, 0)


@pytest.mark.parametrize("nested", [False, True])
def test_prepare_rejects_mother_and_dependency_group_leakage(tmp_path, monkeypatch, nested):
    bundle = fixture_bundle()
    train, val = bundle["worlds"][0], next(world for world in bundle["worlds"] if world["split"] == "val")
    if nested:
        train["metadata"] = {"dependency_group_ids": [val["group_id"]]}
    else:
        train["group_id"] = val["group_id"]
    monkeypatch.setattr(prep, "read_frozen_bundle", lambda config: bundle)
    with pytest.raises(ValueError, match="leak"):
        prep.prepare({"planned_endpoint_updates": 23}, tmp_path, tokenizer=NativeTokenizer())


def test_collective_check_reaches_every_planned_step(prepared):
    root, manifest = prepared
    ranks = [prep.load_prepared(root, rank) for rank in range(4)]
    datasets = [rank.data for rank in ranks]
    original = datasets[3].qa[-1]
    changed = TokenizedQA(original.id, original.world_id, original.source_blocks + ((7,),), original.prompt_ids, original.target_ids)
    datasets[3] = FrozenTokenizedData((*datasets[3].qa[:-1], changed), datasets[3].raw)
    with pytest.raises(ValueError, match="wave signatures differ at step 3"):
        prep.verify_collective_alignment(datasets, ranks[0].recipe, 23)


def test_source_reconstruction_checks_both_text_hashes_and_round_trip():
    original = "  Original. \r\n Second line. \r\n"
    class Decoder:
        def decode(self, ids, **kwargs):
            return original
        def encode(self, text, **kwargs):
            return type("Encoded", (), {"ids": [4, 9]})()
    row = {"token_ids": [4, 9], "metadata": {
        "text_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "normalized_text_sha256": hashlib.sha256(normalized_original_text(original).encode()).hexdigest()}}
    assert recover_source_text(row, Decoder()) == original
    with pytest.raises(ValueError, match="explicitly enable"):
        recover_source_text(row)
    wrong = copy.deepcopy(row)
    wrong["metadata"]["normalized_text_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA256"):
        recover_source_text(wrong, Decoder())
    wrong = copy.deepcopy(row)
    wrong["token_ids"] = [4, 10]
    with pytest.raises(ValueError, match="lossless"):
        recover_source_text(wrong, Decoder())
    assert recover_source_text({**row, "text": original}) == original


def _frozen_test_files(tmp_path, monkeypatch):
    items = [{"id": f"test-{i}::question-{i}", "world_id": f"test-{i}", "question_id": f"question-{i}",
              "group_id": f"group-{i // 3}", "family": "babi_qa1", "kind": "memory",
              "world_sha256": prep.canonical([i, "world"]), "question_sha256": prep.canonical([i, "question"])}
             for i in range(3097)]
    plan = {"split": "test", "items": items}
    plan["plan_sha256"] = prep.canonical(plan)
    sample = {"items": [{"ordinal": i, **{key: items[i][key] for key in
        ("world_id", "question_id", "group_id", "family", "kind")}} for i in range(2, 3097)]}
    sample["membership_sha256"] = prep.canonical(sample["items"])
    plan_path, sample_path = tmp_path / "original_test_plan.json", tmp_path / "sample.json"
    plan_path.write_text(json.dumps(plan), encoding="utf8")
    sample_path.write_text(json.dumps(sample), encoding="utf8")
    monkeypatch.setattr(native_inputs, "TEST_SOURCE_PLAN_SHA256", native_inputs._sha(plan_path))
    monkeypatch.setattr(native_inputs, "TEST_MEMBERSHIP_SHA256", sample["membership_sha256"])
    return plan_path, sample_path, plan, sample


def test_frozen_test_membership_selects_original_items_in_order_and_binds_both_sources(tmp_path, monkeypatch):
    plan_path, sample_path, original, sample = _frozen_test_files(tmp_path, monkeypatch)
    result, receipt = native_inputs.read_test_plan(plan_path, sample_path)
    assert result["items"] == original["items"][2:]
    assert result["source_ordinals"] == list(range(2, 3097))
    assert result["membership_sha256"] == sample["membership_sha256"]
    assert receipt["test_plan_sha256"] == native_inputs._sha(plan_path)
    assert receipt["test_sample_sha256"] == native_inputs._sha(sample_path)
    assert receipt["test_source_plan_sha256"] == receipt["test_plan_sha256"]
    enriched = tmp_path / "enriched.json"
    enriched.write_text(json.dumps(result), encoding="utf8")
    reread, enriched_receipt = native_inputs.read_test_plan(enriched)
    assert reread == result
    assert enriched_receipt["test_sample_sha256"] == receipt["test_sample_sha256"]
    with pytest.raises(ValueError, match="requires.*test_sample"):
        native_inputs.read_test_plan(plan_path)


@pytest.mark.parametrize("corruption", ["member", "order", "source", "wrong_ordinal", "missing_hash"])
def test_frozen_test_membership_rejects_changed_or_unbound_source(tmp_path, monkeypatch, corruption):
    plan_path, sample_path, plan, sample = _frozen_test_files(tmp_path, monkeypatch)
    if corruption == "member":
        sample["items"][0]["world_id"] = "unregistered"
        sample["membership_sha256"] = prep.canonical(sample["items"])
    elif corruption == "order":
        sample["items"][0], sample["items"][1] = sample["items"][1], sample["items"][0]
        sample["membership_sha256"] = prep.canonical(sample["items"])
    elif corruption == "source":
        plan["items"][2]["world_sha256"] = "0" * 64
    elif corruption == "wrong_ordinal":
        sample["items"][0]["ordinal"] = 0
        sample["membership_sha256"] = prep.canonical(sample["items"])
        monkeypatch.setattr(native_inputs, "TEST_MEMBERSHIP_SHA256", sample["membership_sha256"])
    else:
        del plan["items"][2]["question_sha256"]
    plan["plan_sha256"] = prep.canonical({k: v for k, v in plan.items() if k != "plan_sha256"})
    plan_path.write_text(json.dumps(plan), encoding="utf8")
    sample_path.write_text(json.dumps(sample), encoding="utf8")
    if corruption == "missing_hash":
        monkeypatch.setattr(native_inputs, "TEST_SOURCE_PLAN_SHA256", native_inputs._sha(plan_path))
    with pytest.raises(ValueError, match="frozen"):
        native_inputs.read_test_plan(plan_path, sample_path)


def test_registered_val_drift_fixture_preserves_all_original_worlds(tmp_path, monkeypatch):
    worlds = [_world(f"drift-{i}", "val", 128) for i in range(16)]
    plan = {"source_test_plan": None, "source_world_split": "val", "worlds": [
        {"world_id": world["id"], "world_sha256": prep.canonical(world)} for world in worlds]}
    plan["plan_sha256"] = prep.canonical(plan)
    fixture = {"plan": plan, "drift_worlds": worlds}
    path = tmp_path / "val_fixture.json.gz"
    content = gzip.compress(json.dumps(fixture).encode(), mtime=0)
    path.write_bytes(content)
    monkeypatch.setattr(native_inputs, "DRIFT_FIXTURE_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(native_inputs, "DRIFT_PLAN_SHA256", plan["plan_sha256"])
    loaded, actual, receipt = native_inputs.read_drift_plan({"drift_fixture": path})
    assert (loaded, actual) == (plan, worlds)
    assert receipt["drift_fixture_sha256"] == native_inputs._sha(path)
    assert receipt["drift_plan_content_sha256"] == plan["plan_sha256"]
    with pytest.raises(ValueError, match="cannot be combined"):
        native_inputs.read_drift_plan({"drift_fixture": path, "drift_plan": "other.json"})
    fixture["drift_worlds"][0]["blocks"] = ["changed source"]
    path.write_bytes(gzip.compress(json.dumps(fixture).encode(), mtime=0))
    with pytest.raises(ValueError, match="fixture SHA256"):
        native_inputs.read_drift_plan({"drift_fixture": path})
    monkeypatch.setattr(native_inputs, "DRIFT_FIXTURE_SHA256", native_inputs._sha(path))
    with pytest.raises(ValueError, match="world hashes"):
        native_inputs.read_drift_plan({"drift_fixture": path})


def test_offline_signature_is_exact_topology_collective_payload(prepared, monkeypatch):
    from looped_delta_ngram.qwen38.mean_slot import distributed
    root, _ = prepared
    rank = prep.load_prepared(root, 0)
    monkeypatch.setattr(distributed.DistributedTopology, "validate", lambda self: self)
    captured = []
    def gather(peers, local, **kwargs):
        captured.append(local[2])
        peers[:] = [local] * 4
    monkeypatch.setattr(distributed.dist, "all_gather_object", gather)
    topology = distributed.DistributedTopology(expert_parallel_size=4)
    for _ in range(7):
        plan = rank.stream.peek()
        topology.validate_plan(plan, object())
        assert captured[-1] == prep.plan_signature(plan)
        rank.stream.commit()


def test_native_raw_entity_exclusions_apply_after_retokenization(tmp_path, monkeypatch):
    bundle = fixture_bundle()
    documents = list(bundle["documents"]())
    documents[0]["text"] = "Protected Person" + " " * 2032
    bundle["documents"] = lambda: iter(documents)
    monkeypatch.setattr(prep, "read_frozen_bundle", lambda config: bundle)
    receipt = prep.prepare({"planned_endpoint_updates": 10}, tmp_path, tokenizer=NativeTokenizer())
    assert receipt["raw"]["rejections"]["protected_entity_window"] == 1
    assert receipt["raw"]["train_fragments"] == 8
    assert "raw-train0" in receipt["protected_groups"]["train"]


def test_native_raw_shifted_fallback_preserves_frozen_group_without_relaxing_entities():
    bundle = fixture_bundle()
    documents = list(bundle["documents"]())
    validation = next(item for item in documents if item["split"] == "val")
    # Both original 2048-token windows contain a protected entity. The middle
    # remains a contiguous, eligible native fragment of the same original book.
    entity = "Protected Person"
    validation["text"] = entity + "." * (4096 - 2 * len(entity)) + entity
    validation["text_sha256"] = validation["normalized_text_sha256"] = hashlib.sha256(validation["text"].encode()).hexdigest()
    bundle["documents"] = lambda: iter(documents)
    groups = {split: set() for split in ("train", "val", "test")}
    tokenizer = NativeTokenizer()
    train, val, receipt = prep._raw_records(bundle, tokenizer, groups)
    assert len(val) == 24 and len(train) == 8
    assert receipt["shifted_fallback_documents"] == 1
    assert receipt["window_policy"]["fallback_stride"] == 128
    provenance = next(row for row in receipt["documents"] if row["id"] == validation["id"])
    assert provenance["window_selection"] == "shifted_fallback"
    assert provenance["primary_candidates"] == 2 and provenance["shifted_candidates"] > 0
    starts = provenance["selected_native_token_starts"]
    assert starts and all(start % 128 == 0 and start % 2048 != 0 for start in starts)
    assert all(abs(left - right) >= 2048 for i, left in enumerate(starts) for right in starts[i + 1:])
    selected = next(row for row in val if row["group_id"] == validation["group_id"])
    assert len(selected["token_ids"]) == 2048
    assert entity.casefold() not in prep._normalize_entities(tokenizer.decode(selected["token_ids"]))
    assert (train, val, receipt) == prep._raw_records(bundle, tokenizer, groups)
    assert all(row["window_selection"] == "primary_stride" for row in receipt["documents"] if row["id"] != validation["id"])


def test_native_raw_shifted_fallback_still_rejects_fully_protected_validation_document():
    bundle = fixture_bundle()
    documents = list(bundle["documents"]())
    validation = next(item for item in documents if item["split"] == "val")
    validation["text"] = ("Protected Person. " * 300)[:4096]
    bundle["documents"] = lambda: iter(documents)
    with pytest.raises(ValueError, match="twenty-four"):
        prep._raw_records(bundle, NativeTokenizer(), {split: set() for split in ("train", "val", "test")})


def test_raw_exact_native_overlap_and_missing_validation_group_are_rejected(tmp_path, monkeypatch):
    for change, expected in (("overlap", "exact token windows overlap"), ("short", "twenty-four")):
        bundle = fixture_bundle()
        documents = list(bundle["documents"]())
        validation = next(item for item in documents if item["split"] == "val")
        validation["text"] = documents[0]["text"] if change == "overlap" else "short"
        bundle["documents"] = lambda: iter(documents)
        monkeypatch.setattr(prep, "read_frozen_bundle", lambda config: bundle)
        with pytest.raises(ValueError, match=expected):
            prep.prepare({"planned_endpoint_updates": 10}, tmp_path / change, tokenizer=NativeTokenizer())


def test_original_archive_preserves_text_lost_by_old_tokenizer_normalization(tmp_path):
    original = "Cafe\u0301 original source."
    composed = "Caf\u00e9 original source."
    class NormalizingDecoder:
        def decode(self, ids, **kwargs):
            return composed
        def encode(self, text, **kwargs):
            return type("Encoded", (), {"ids": [7, 8]})()
    metadata = {"text_sha256": hashlib.sha256(original.encode()).hexdigest(),
                "normalized_text_sha256": hashlib.sha256(original.encode()).hexdigest(),
                "source_shard": "source.gz", "source_line": 9, "source_shard_sha256": "a" * 64}
    pinned = {"id": "admitted-book", "token_ids": [7, 8], "metadata": metadata}
    with pytest.raises(ValueError, match="SHA256 differs"):
        recover_source_text(pinned, NormalizingDecoder())
    path = tmp_path / "selected_texts.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf8") as stream:
        stream.write(json.dumps({"id": pinned["id"], "text": original, "metadata": metadata}) + "\n")
    archive = archived_source_texts(path, {pinned["id"]})
    restored = attach_archived_text(pinned, archive[pinned["id"]])
    assert recover_source_text(restored, NormalizingDecoder()) == original
    changed = copy.deepcopy(archive[pinned["id"]])
    changed["text"] = composed
    with pytest.raises(ValueError, match="SHA256 differs"):
        attach_archived_text(pinned, changed)
    changed = copy.deepcopy(archive[pinned["id"]])
    changed["metadata"]["source_line"] = 10
    with pytest.raises(ValueError, match="provenance"):
        attach_archived_text(pinned, changed)
    with pytest.raises(ValueError, match="omits"):
        archived_source_texts(path, {"unavailable"})
