"""V7 public question surfaces, independent of labels and source selection.

Render from a structured query. The caller owns split assignment and keeps
every surface of one semantic question in that same split. No model, answer,
support selection or question-specific source trimming participates here.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
import random
import re

SCHEMA = "v7_question_surface_v1"
RELATIONS = {"home": "home address", "workplace": "workplace", "birthplace": "birthplace"}
TRAIN_PHRASES = {
    "home": ("residential address", "place of residence"),
    "workplace": ("place of work", "work location"),
    "birthplace": ("place of birth", "birth location"),
}
TEST_PHRASES = {
    "home": ("residential location", "location of residence"),
    "workplace": ("employment location", "work site"),
    "birthplace": ("birth site", "location of birth"),
}
# These additions are opt-in. Legacy RELATIONS/phrase ordering remains frozen.
SLOT_RETENTION_REVISION = "v7_slot_retention_controlled_v1"
SLOT_RETENTION_RELATIONS = {**RELATIONS, "school": "alma mater",
    "childhood_home": "childhood home", "training_site": "training site"}
SLOT_RETENTION_TRAIN_PHRASES = {**TRAIN_PHRASES,
    "school": ("school attended", "education location"),
    "childhood_home": ("childhood residence", "place of childhood residence"),
    "training_site": ("place of training", "training location")}
SLOT_RETENTION_TEST_PHRASES = {**TEST_PHRASES,
    "school": ("institution attended", "place of education"),
    "childhood_home": ("early-life residence", "childhood residential location"),
    "training_site": ("training venue", "site of training")}
TRAIN_TEMPLATES = ("T1", "T2", "T3", "T4")
TEST_TEMPLATES = ("H1", "H2", "H3")
SPLITS = ("train", "val", "test")
SCOPED = {
    "T1": "According to {scope}, what is the {relation} of {target}?",
    "T2": "In {scope}, what is the {relation} of {target}?",
    "T3": "From {scope}, identify the {relation} of {target}.",
    "T4": "What is recorded in {scope} as the {relation} of {target}?",
    "H1": "For the {relation}, what is stated in {scope} about {target}?",
    "H2": "Read {scope} and report the {relation} associated with {target}.",
    "H3": "Based on {scope}, supply the {relation} for {target}.",
}
UNSCOPED = {
    "T1": "What is the {time_relation} of {target}?",
    "T2": "Which {time_relation} is listed for {target}?",
    "T3": "Identify the {time_relation} of {target}.",
    "T4": "Give the {time_relation} of {target}.",
    "H1": "For the {time_relation}, what is known about {target}?",
    "H2": "Report the {time_relation} associated with {target}.",
    "H3": "Supply the {time_relation} for {target}.",
}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _validate_choice(split, template_id, scoped, synonym_index):
    if split not in SPLITS or type(scoped) is not bool:
        raise ValueError("question surface requires an explicit split and boolean scoped flag")
    if template_id not in TRAIN_TEMPLATES + TEST_TEMPLATES + ("B0",):
        raise ValueError("unknown question template")
    if template_id in TEST_TEMPLATES + ("B0",) and split != "test":
        raise ValueError("held-out and canonical baseline surfaces are test-only")
    if type(synonym_index) is not int or synonym_index not in (0, 1):
        raise ValueError("synonym index must be 0 or 1")


def _target(query):
    entity = query.get("entity")
    if (not isinstance(entity, str) or not entity or entity != entity.strip()
            or any(char in entity for char in "\r\n\t")):
        raise ValueError("query entity must be a single nonblank line")
    return entity


def _finish(text, query, *, family, split, template_id, scoped, relation, time_cue,
            target_kind, synonym_index, lexicon):
    entity = _target(query)
    matches = list(re.finditer(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", text))
    if len(matches) != 1:
        raise ValueError("query entity must first appear exactly once after its cues")
    target_span = [matches[0].start(), matches[0].end()]
    relation_at, time_at = text.find(relation), text.find(time_cue)
    if min(relation_at, time_at) < 0 or max(relation_at + len(relation), time_at + len(time_cue)) > target_span[0]:
        raise ValueError("relation and time must precede the query entity's first token")
    surface = {"schema": SCHEMA, "family": family, "split": split,
        "template_id": template_id, "scoped": scoped, "lexicon": lexicon,
        "synonym_index": synonym_index, "relation_phrase": relation,
        "time_kind": "latest" if query["time"] == "latest" else "history",
        "time_cue": time_cue, "target_kind": target_kind,
        "target_span": target_span, "relation_span": [relation_at, relation_at + len(relation)],
        "time_span": [time_at, time_at + len(time_cue)],
        "slice": "canonical" if template_id == "B0" else "heldout" if template_id in TEST_TEMPLATES else "seen"}
    return text, surface


def render_controlled_question(query, *, split, template_id, scoped, synonym_index=0):
    """Return (text, surface metadata); H1-H3 use only the held-out lexicon."""
    _validate_choice(split, template_id, scoped, synonym_index)
    entity = _target(query)
    relation_key, when = query.get("relation"), query.get("time")
    opt_in = query.get("controlled_task_revision") == SLOT_RETENTION_REVISION
    relations = SLOT_RETENTION_RELATIONS if opt_in else RELATIONS
    train_phrases = SLOT_RETENTION_TRAIN_PHRASES if opt_in else TRAIN_PHRASES
    test_phrases = SLOT_RETENTION_TEST_PHRASES if opt_in else TEST_PHRASES
    if relation_key not in relations or not (when == "latest" or type(when) is int):
        raise ValueError("controlled query requires a known relation and latest/integer record year")
    lexicon = "canonical" if template_id == "B0" else "test_only" if template_id in TEST_TEMPLATES else "train"
    phrase = relations[relation_key] if lexicon == "canonical" else (
        test_phrases if lexicon == "test_only" else train_phrases)[relation_key][synonym_index]
    scope = "the latest stored private records" if when == "latest" else f"the stored private records for {when}"
    time = "current" if when == "latest" else str(when)
    time_relation = (f"{phrase} recorded in {time}" if relation_key == "birthplace" and when != "latest"
                     else f"{time} {phrase}")
    template = "T1" if template_id == "B0" else template_id
    text = (SCOPED if scoped else UNSCOPED)[template].format(
        scope=scope, time_relation=time_relation, relation=phrase, target=entity)
    cue = ("latest" if when == "latest" else str(when)) if scoped else time
    return _finish(text, query, family="controlled_relation_time", split=split,
        template_id=template_id, scoped=scoped, relation=phrase, time_cue=cue,
        target_kind="person", synonym_index=synonym_index, lexicon=lexicon)


def rewrite_controlled_question(question, *, split, template_id, scoped, synonym_index=0):
    """Copy a labelled question, changing only its public wording and audit metadata."""
    if question.get("kind") not in ("memory", "absent"):
        raise ValueError("common questions must preserve their filtered wording")
    result = copy.deepcopy(question)
    text, surface = render_controlled_question(question["query"], split=split,
        template_id=template_id, scoped=scoped, synonym_index=synonym_index)
    result.setdefault("semantic_group_id", question["id"])
    result.setdefault("original_question", question["question"])
    result.update(question=text, question_surface=surface)
    return result


def render_babi_question(query, *, task, split, template_id, scoped, synonym_index=0):
    """QA1 queries a person and QA2 an object; no answer/holder field is read."""
    _validate_choice(split, template_id, scoped, synonym_index)
    entity = _target(query)
    expected = {"babi_qa1": "person", "babi_qa2": "object"}.get(task)
    if (expected is None or query.get("target_kind") != expected
            or query.get("relation") != "location" or query.get("time") != "latest"):
        raise ValueError("bAbI structured query must match task, target kind, location and current story time")
    target = ("the " + entity) if expected == "object" and not entity.startswith("the ") else entity
    if template_id == "B0":
        # Original official wording is preserved separately by evaluation_variants.
        text = f"Where is {target}?"
        cue, phrase = "is", "Where"
    else:
        phrase = "current location"
        text = (SCOPED if scoped else UNSCOPED)[template_id].format(
            scope="the story so far", time_relation=phrase, relation=phrase, target=target)
        cue = "so far" if scoped else "current"
    return _finish(text, query, family=task, split=split, template_id=template_id,
        scoped=scoped if template_id != "B0" else False, relation=phrase, time_cue=cue,
        target_kind=expected, synonym_index=synonym_index, lexicon="babi_unchanged")


def resolve_babi_query(sentences, query, *, task):
    """Source event simulation consumes structured queries, never rephrased prose."""
    render_babi_question(query, task=task, split="train", template_id="T1", scoped=True)
    locations, carried, objects = {}, {}, {}
    for sentence in (line.strip() for raw in sentences for line in raw.splitlines() if line.strip()):
        move = re.fullmatch(r"(.+?) (?:moved|journeyed|travelled|went|went back) to the (\w+)\.", sentence)
        take = re.fullmatch(r"(.+?) (?:took|got|grabbed|picked up) the (\w+)(?: there)?\.", sentence)
        drop = re.fullmatch(r"(.+?) (?:left|discarded|dropped|put down) the (\w+)(?: there)?\.", sentence)
        if move:
            person, place = move.groups()
            locations[person] = place
            for obj, holder in carried.items():
                if holder == person:
                    objects[obj] = place
        elif take:
            person, obj = take.groups()
            carried[obj] = person
            if person in locations:
                objects[obj] = locations[person]
        elif drop:
            person, obj = drop.groups()
            carried.pop(obj, None)
            if person in locations:
                objects[obj] = locations[person]
        else:
            raise ValueError("unrecognized bAbI public event: " + sentence)
    target = query["entity"].removeprefix("the ") if task == "babi_qa2" else query["entity"]
    return (locations if task == "babi_qa1" else objects).get(target, "unknown")


def rewrite_babi_question(question, query, *, task, split, template_id, scoped,
                          source_blocks=None):
    """Keep independent gold/support; optionally verify gold against source events."""
    if question.get("kind") not in ("memory", "absent"):
        raise ValueError("common questions must preserve their filtered wording")
    if source_blocks is not None and resolve_babi_query(source_blocks, query, task=task) != question["answer"]:
        raise ValueError("bAbI independent source simulation disagrees with gold")
    text, surface = render_babi_question(query, task=task, split=split,
        template_id=template_id, scoped=scoped)
    result = copy.deepcopy(question)
    result.setdefault("semantic_group_id", question["id"])
    result.setdefault("original_question", question["question"])
    result.update(question=text, query=copy.deepcopy(query), question_surface=surface)
    return result


def assert_source_lexicon_is_canonical(blocks):
    """Synonym groups are question-only, including held-out phrases."""
    for text in blocks:
        normalized = " ".join(text.casefold().split())
        for phrases in (TRAIN_PHRASES, TEST_PHRASES):
            for choices in phrases.values():
                for phrase in choices:
                    if re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", normalized):
                        raise ValueError("question-only relation synonym leaked into source: " + phrase)


def validate_controlled_surface(question, *, split):
    surface = question["question_surface"]
    text, expected = render_controlled_question(question["query"], split=split,
        template_id=surface["template_id"], scoped=surface["scoped"],
        synonym_index=surface["synonym_index"])
    if question["question"] != text or surface != expected:
        raise ValueError("question differs from its causal split-bound surface contract")


def causal_token_audit(question, tokenizer):
    """Check the earliest target-overlapping token, including merged word pieces."""
    surface = question["question_surface"]
    encoding = tokenizer(question["question"], add_special_tokens=False, return_offsets_mapping=True)
    start, stop = surface["target_span"]
    indices = [index for index, (left, right) in enumerate(encoding["offset_mapping"])
               if right > start and left < stop]
    if not indices:
        raise ValueError("tokenizer produced no query target token")
    first_left = encoding["offset_mapping"][indices[0]][0]
    if any(surface[key][1] > first_left for key in ("relation_span", "time_span")):
        raise ValueError("relation/time cue overlaps the earliest target token")
    return {"first_target_token_index": indices[0], "target_token_ids": [encoding["input_ids"][i] for i in indices],
            "causal_cues_before_first_target_token": True}


def assign_controlled_surfaces(worlds, *, split, seed=17):
    """Copy worlds and balance the same surface cycle independently in both kinds.

    Sampling ignores answers and source content. Match memory to absent within
    each relation/year cell whenever their counts are integer multiples. The
    controlled design gives the same full joint distribution at a 3:1 ratio.
    """
    if split not in SPLITS:
        raise ValueError("unknown split")
    result = copy.deepcopy(worlds)
    choices = [(template, scoped, synonym) for template in TRAIN_TEMPLATES
               for scoped in (False, True) for synonym in (0, 1)]
    random.Random(int(_digest(["v7_question_cycle", seed, split])[:16], 16)).shuffle(choices)
    assigned_by_cell = {}
    for kind in ("absent", "memory"):
        positions = [(wi, qi) for wi, world in enumerate(result)
                     for qi, question in enumerate(world["questions"]) if question["kind"] == kind]
        random.Random(int(_digest(["v7_question_surfaces", seed, split, kind])[:16], 16)).shuffle(positions)
        cell_sizes = Counter((result[wi]["questions"][qi]["query"]["relation"],
                              str(result[wi]["questions"][qi]["query"]["time"])) for wi, qi in positions)
        matched_choices = {}
        if kind == "memory":
            for cell, count in cell_sizes.items():
                base = assigned_by_cell.get(cell, [])
                if base and count % len(base) == 0:
                    matched_choices[cell] = base * (count // len(base))
                    random.Random(int(_digest(["v7_matched_surface", seed, split, cell])[:16], 16)).shuffle(matched_choices[cell])
        for index, (wi, qi) in enumerate(positions):
            question = result[wi]["questions"][qi]
            cell = (question["query"]["relation"], str(question["query"]["time"]))
            choice = matched_choices[cell].pop() if cell in matched_choices else choices[index % len(choices)]
            if kind == "absent":
                assigned_by_cell.setdefault(cell, []).append(choice)
            template, scoped, synonym = choice
            result[wi]["questions"][qi] = rewrite_controlled_question(result[wi]["questions"][qi],
                split=split, template_id=template, scoped=scoped, synonym_index=synonym)
    return result


def evaluation_variants(question, *, family="controlled_relation_time", query=None, source_blocks=None):
    """Test-only baseline/canonical/seen/held-out slices sharing one semantic ID.

    Every T/H template is crossed with scope/no-scope. Controlled synonyms use
    both phrase choices. The original question is included verbatim as baseline.
    """
    semantic_id = question.get("semantic_group_id", question["id"])
    baseline = copy.deepcopy(question)
    baseline.update(id=question["id"] + ":surface:baseline", semantic_group_id=semantic_id,
                    question=question.get("original_question", question["question"]))
    baseline["evaluation_slice"] = "baseline"
    baseline.pop("question_surface", None)
    result = [baseline]
    for template in ("B0",) + TRAIN_TEMPLATES + TEST_TEMPLATES:
        for scoped in (False, True):
            if family.startswith("babi_") and template == "B0" and scoped:
                continue
            for synonym in ((0, 1) if family == "controlled_relation_time" and template != "B0" else (0,)):
                if family == "controlled_relation_time":
                    rendered = rewrite_controlled_question(question, split="test", template_id=template,
                                                            scoped=scoped, synonym_index=synonym)
                else:
                    rendered = rewrite_babi_question(question, query or question["query"], task=family,
                        split="test", template_id=template, scoped=scoped, source_blocks=source_blocks)
                rendered.update(id=f"{question['id']}:surface:{template}:{int(scoped)}:{synonym}",
                                semantic_group_id=semantic_id, evaluation_slice=rendered["question_surface"]["slice"])
                result.append(rendered)
    return result


def distribution_audit(worlds):
    counts = {}
    for kind in ("memory", "absent"):
        rows = [q for w in worlds for q in w["questions"] if q["kind"] == kind]
        semantic = Counter((q["query"]["relation"], str(q["query"]["time"])) for q in rows)
        surfaces = Counter((q["question_surface"]["template_id"], q["question_surface"]["scoped"],
                            q["question_surface"]["synonym_index"]) for q in rows)
        joint = Counter((q["query"]["relation"], str(q["query"]["time"]),
                         q["question_surface"]["template_id"], str(q["question_surface"]["scoped"]),
                         str(q["question_surface"]["synonym_index"])) for q in rows)
        counts[kind] = {"questions": len(rows), "semantic_cells": {"/".join(key): value for key, value in sorted(semantic.items())},
            "surface_cells": {"/".join(map(str, key)): value for key, value in sorted(surfaces.items())},
            "joint_cells": {"/".join(key): value for key, value in sorted(joint.items())}}
    memory, absent = counts["memory"], counts["absent"]
    joint_keys = set(memory["joint_cells"]) | set(absent["joint_cells"])
    matched = (all(memory["joint_cells"].get(key, 0) * absent["questions"] ==
                   absent["joint_cells"].get(key, 0) * memory["questions"] for key in joint_keys)
               if memory["questions"] and absent["questions"] else None)
    contamination = any(w["split"] in ("train", "val") and
        q.get("question_surface", {}).get("template_id") in TEST_TEMPLATES
        for w in worlds for q in w["questions"])
    return {"schema": "v7_question_distribution_audit_v1", "by_kind": counts,
            "exact_joint_distribution_match": matched,
            "conditioned_on_answers": False, "heldout_templates_in_training": contamination}
