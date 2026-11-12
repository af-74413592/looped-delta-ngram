"""Preserve official bAbI prefixes and existing V5 counterfactual TRAIN facts.

Gold, Recall and source text are copied from the selected stored supervision.
Symbolic state is only an independent validity check, never a replacement
source of training labels. Original and stored counterfactual questions are
separate facts; paraphrases and pressure variants do not create new facts.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import random
import re

from v7_question_contract import TRAIN_TEMPLATES, render_babi_question


SCHEMA = "v7_babi_official_prefix_fact_v1"
COUNTERFACTUAL_SCHEMA = "v7_babi_stored_counterfactual_prefix_fact_v1"
_PLACES = frozenset(("bathroom", "bedroom", "garden", "hallway", "kitchen", "office"))
_MOVE = re.compile(r"(\w+) (?:moved|journeyed|travelled|went|went back) to the (\w+)\.")
_TAKE = re.compile(r"(\w+) (?:took|got|grabbed|picked up) the (\w+)(?: there)?\.")
_DROP = re.compile(r"(\w+) (?:left|discarded|dropped|put down) the (\w+)(?: there)?\.")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _sentences(blocks):
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("bAbI facts require nonempty public source blocks")
    result = []
    for block_index, block in enumerate(blocks):
        if not isinstance(block, str) or not block.strip():
            raise ValueError("bAbI source blocks must be nonempty strings")
        for text in block.splitlines():
            if text.strip():
                result.append({"index": len(result), "block_index": block_index, "text": text})
    return result


def _fact(answer, indices):
    return {"answer": answer, "support_sentence_indices": sorted(set(indices))}


def _run(sentences):
    people, objects, carried, interactions = {}, {}, {}, Counter()
    for index, sentence in enumerate(sentences):
        text = sentence.strip()
        move, take, drop = _MOVE.fullmatch(text), _TAKE.fullmatch(text), _DROP.fullmatch(text)
        if move:
            person, place = move.groups()
            people[person] = _fact(place, [index])
            for obj, (holder, acquisition) in carried.items():
                if holder == person:
                    # The acquisition proves which object follows this move.
                    objects[obj] = _fact(place, [acquisition, index])
            interactions["move"] += 1
        elif take or drop:
            person, obj = (take or drop).groups()
            if take:
                carried[obj] = (person, index)
                interactions["take"] += 1
            else:
                carried.pop(obj, None)
                interactions["drop"] += 1
            if person in people:
                # A take/drop occurs at the actor's current known location.
                objects[obj] = _fact(people[person]["answer"],
                    [*people[person]["support_sentence_indices"], index])
            elif obj in objects:
                # Taking/dropping does not move an object to a different room.
                # In the real QA2 source an actor can first appear in a pickup.
                # Retain the established location and its proof until a move;
                # do not hallucinate a location for that actor.
                objects[obj] = _fact(objects[obj]["answer"],
                    [*objects[obj]["support_sentence_indices"], index])
        else:
            # Actual QA1/QA2 contains these move/take/drop forms, no transfers.
            # Broader bAbI grammars require an explicit, separately tested rule.
            raise ValueError("unrecognized bAbI public event: " + sentence)
    return {"people": people, "objects": objects,
        "carried_by": {obj: holder for obj, (holder, _) in carried.items()},
        "event_counts": dict(interactions)}


def derive_babi_state(blocks):
    """Return all provable current locations and exact sentence/block indices.

    Unknown locations are omitted, not replaced with generated facts. Every
    returned proof is replayed using only its source sentences and must derive
    the same location. Source strings and caller-owned values are unchanged.
    """
    sentences = _sentences(blocks)
    state = _run([row["text"] for row in sentences])
    for category in ("people", "objects"):
        for entity, fact in state[category].items():
            support = [sentences[i]["text"] for i in fact["support_sentence_indices"]]
            replay = _run(support)[category].get(entity)
            if replay is None or replay["answer"] != fact["answer"]:
                raise ValueError("bAbI support-only replay failed for " + entity)
            fact["recall"] = support
            fact["support_block_indices"] = sorted({sentences[i]["block_index"]
                for i in fact["support_sentence_indices"]})
    return {"schema": SCHEMA, "sentences": sentences, **state}


def babi_pair_metadata(source):
    """Identify a stored original/counterfactual pair without changing questions.

    V5 gives both members the same story group and official question ID; only
    the source-world ID suffix and stored source/gold differ. This metadata is
    stable across F variants and paraphrases and may be added to old originals
    without changing any existing question identity or wording.
    """
    metadata = source.get("metadata", {})
    group, qid = source.get("group_id"), metadata.get("source_question_id")
    variant = source.get("variant", "base")
    memory = [q for q in source.get("questions", []) if q.get("kind") == "memory"]
    if (source.get("family") not in ("babi_qa1", "babi_qa2")
            or variant not in ("base", "counterfactual")
            or not isinstance(group, str) or not group
            or not isinstance(qid, str) or not qid
            or len(memory) != 1
            or (memory[0].get("id") != qid and
                memory[0].get("babi_fact_proof", {}).get("original_official_question_id") != qid)):
        raise ValueError("bAbI pair requires a stored original/counterfactual question prefix")
    identity = {"source_group_id": group, "original_official_question_id": qid}
    return {"babi_pair_id": "v7:babi-pair:" + _digest(identity),
        "babi_pair_role": "original" if variant == "base" else "counterfactual",
        "paired_source_memory_id": qid + (":counterfactual" if variant == "base" else ":base")}


def official_babi_fact(original, *, seed=17):
    """Copy an official prefix or its stored V5 counterfactual TRAIN member.

    ``fact_identity`` equals ``semantic_group_id`` and identifies the official
    question within its story and source variant. Original outputs retain
    their prior byte content. Counterfactual gold/Recall come directly from
    the existing V5 row, never from applying its permutation or replaying it.
    ``semantic_support_fact_id`` is a separate diagnostic grouping and never
    removes questions from the pool.
    """
    import copy

    family, split, group = original["family"], original["split"], original["group_id"]
    if family not in ("babi_qa1", "babi_qa2") or split not in ("train", "val", "test"):
        raise ValueError("bAbI facts require an original QA1/QA2 task and fixed split")
    if not isinstance(group, str) or not group or type(seed) is not int:
        raise ValueError("bAbI facts require a source group and integer seed")
    variant = original.get("variant", "base")
    if variant not in ("base", "counterfactual"):
        raise ValueError("bAbI fact requires a stored base or counterfactual question prefix")
    if len(original.get("questions", [])) != 1 or original["questions"][0].get("kind") != "memory":
        raise ValueError("official bAbI prefix must contain exactly one original memory question")
    question = copy.deepcopy(original["questions"][0])
    sentences = _sentences(original["blocks"])
    category, target_kind = ("people", "person") if family == "babi_qa1" else ("objects", "object")
    metadata = original.get("metadata", {})
    if variant == "counterfactual":
        permutation = metadata.get("whole_story_permutation")
        if (split != "train" or metadata.get("official_split") != "train"
                or metadata.get("source") != "official_babi_v1.2_en10k"
                or metadata.get("source_story_group_id") != group
                or metadata.get("original_official_question") is not False
                or metadata.get("permutation_scope") != "all story locations; people, objects and question unchanged"
                or not isinstance(permutation, dict) or set(permutation) != _PLACES
                or any(not isinstance(value, str) for value in permutation.values())
                or set(permutation.values()) != _PLACES
                or any(key == value for key, value in permutation.items())):
            raise ValueError("counterfactual fact requires existing V5 TRAIN whole-story permutation provenance")
    elif metadata.get("original_official_question") is False:
        raise ValueError("derived bAbI questions are not official prefix facts")
    official_id = metadata.get("source_question_id", question["id"])
    if official_id != question["id"]:
        raise ValueError("official source question ID does not match the original question")
    pattern = r"Where is (\w+)\?" if family == "babi_qa1" else r"Where is the (\w+)\?"
    match = re.fullmatch(pattern, question["question"].strip())
    if match is None:
        raise ValueError("expected original official bAbI question grammar")
    entity = match.group(1)
    numbers = metadata.get("source_line_numbers", [])
    if (len(numbers) != len(sentences)
            or any(type(n) is not int or n < 1 for n in numbers)
            or numbers != sorted(set(numbers))):
        raise ValueError("bAbI source line provenance must align with every sentence")
    source_story_id = metadata.get("source_story_id")
    if not source_story_id or not official_id.startswith(source_story_id + ":q"):
        raise ValueError("official question must retain its original story identity")
    question_line = int(official_id.rsplit(":q", 1)[1])
    if metadata.get("source_question_line", question_line) != question_line or any(n >= question_line for n in numbers):
        raise ValueError("source prefix includes facts at or after the official question")
    support_ids = metadata.get("support_source_ids", [])
    all_ids = [f"{source_story_id}:s{number}" for number in numbers]
    if not support_ids or len(set(support_ids)) != len(support_ids) or not set(support_ids) <= set(all_ids):
        raise ValueError("official support must identify distinct arrived source sentences")
    indices = sorted(all_ids.index(identifier) for identifier in support_ids)
    support_ids = [all_ids[index] for index in indices]
    support = [sentences[index]["text"] for index in indices]
    if question.get("recall") != support:
        raise ValueError("official Recall differs from its exact source-line support")
    answer = question["answer"]
    if question.get("original_gold", answer) != answer:
        raise ValueError("original official gold differs from answer")
    state = _run([row["text"] for row in sentences])
    if state[category].get(entity, {}).get("answer", "unknown") != answer:
        raise ValueError("symbolic prefix state disagrees with official gold")
    if _run(support)[category].get(entity, {}).get("answer", "unknown") != answer:
        raise ValueError("official support-only replay disagrees with gold")
    identity = {"source_group_id": group, "original_official_question_id": official_id}
    pair_identity = identity.copy()
    if variant == "counterfactual":
        identity["source_variant"] = variant
    semantic = ("v7:babi-counterfactual-fact:" if variant == "counterfactual"
        else "v7:babi-official-fact:") + _digest(identity)
    support_identity = {"source_group_id": group, "target_kind": target_kind,
        "entity": entity, "answer": answer, "official_support_source_ids": support_ids}
    if variant == "counterfactual":
        support_identity["source_variant"] = variant
    query = {"entity": entity, "relation": "location", "time": "latest", "target_kind": target_kind}
    # Locations alone change in the stored pair, so use the original identity
    # to retain exactly the same deterministic question surface on both sides.
    surface_seed = _digest([SCHEMA, "surface", seed, split, pair_identity])
    rng = random.Random(int(surface_seed, 16))
    text, surface = render_babi_question(query, task=family, split=split,
        template_id=rng.choice(TRAIN_TEMPLATES), scoped=bool(rng.getrandbits(1)))
    question.update(id=semantic + ":question", original_question=question["question"],
        question=text, original_gold=answer, query=query, needs_recall=True,
        support_block_indices=sorted({sentences[i]["block_index"] for i in indices}),
        support_sentence_indices=indices, support_source_ids=support_ids,
        support_event_ids=support_ids, semantic_group_id=semantic, fact_identity=semantic,
        fact_identity_components=identity,
        semantic_support_fact_id="v7:babi-support-fact:" + _digest(support_identity),
        semantic_support_fact_components=support_identity, question_surface=surface,
        gold_provenance="original official question answer and support; symbolic replay is validation only",
        babi_fact_proof={"schema": SCHEMA, "source_sentences_sha256": _digest([r["text"] for r in sentences]),
            "original_official_question_id": official_id, "official_gold_and_recall_preserved": True,
            "prefix_replay_verified": True, "support_only_replay_verified": True,
            "independent_surface_seed": surface_seed})
    if variant == "counterfactual":
        question["gold_provenance"] = "stored V5 counterfactual answer and support; symbolic replay is validation only"
        proof = question["babi_fact_proof"]
        proof["schema"] = COUNTERFACTUAL_SCHEMA
        del proof["official_gold_and_recall_preserved"]
        proof.update(stored_counterfactual_gold_and_recall_preserved=True,
            source_variant=variant, permutation_applied_for_label_construction=False,
            stored_permutation_sha256=_digest(metadata["whole_story_permutation"]))
    return question


def audit_babi_story(story):
    """Check every original question prefix against its independent official gold.

    Unlike extraction this audit deliberately reads original supervision for
    comparison. It also verifies every derived fact's support-only replay at
    every prefix and checks official support-only answer reconstruction.
    """
    family = story["task"]
    if family not in ("babi_qa1", "babi_qa2"):
        raise ValueError("story audit accepts QA1/QA2 only")
    category = "people" if family == "babi_qa1" else "objects"
    pattern = r"Where is (\w+)\?" if family == "babi_qa1" else r"Where is the (\w+)\?"
    source = {row["id"]: row["text"] for row in story["sources"]}
    arrived, arrived_ids, questions, facts = [], set(), 0, 0
    for event in story["events"]:
        if event["kind"] == "source":
            arrived.append(source[event["source_id"]])
            arrived_ids.add(event["source_id"])
            continue
        if event["kind"] != "question":
            raise ValueError("unrecognized bAbI story event")
        match = re.fullmatch(pattern, event["text"].strip())
        if match is None:
            raise ValueError("unrecognized official bAbI question")
        gold = story["supervision"][event["question_id"]]
        state = derive_babi_state(arrived)
        actual = state[category].get(match.group(1), {}).get("answer", "unknown")
        if actual != gold["answer"]:
            raise ValueError("symbolic answer disagrees with official gold: " + event["question_id"])
        ids = gold["support_source_ids"]
        if not ids or not set(ids) <= arrived_ids:
            raise ValueError("official support must have arrived before its question")
        proof = _run([source[i] for i in ids])[category].get(match.group(1), {}).get("answer", "unknown")
        if proof != gold["answer"]:
            raise ValueError("official support-only replay disagrees with gold: " + event["question_id"])
        questions += 1
        facts += len(state[category])
    return {"story_id": story["id"], "official_questions_verified": questions,
        "derived_fact_proofs_verified": facts, "existing_gold_used_for_construction": False}
