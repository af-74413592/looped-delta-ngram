"""Build V7 filler sentences strictly from the existing natural40M token pool.

Only same-document, exactly adjacent segments already present in pool.npy are
joined. A conservative frozen punctuation rule drops incomplete run edges.
No validation/drift token file, question, gold, filter output, model or network
is read. New filler splits are document-group splits within the old train pool.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "v7_natural_40m_sentence_pool_v1"
SPLITS = ("train", "val", "test")
BOUNDARY_RULE = "observed_punctuation_next_capital_v1"
QUALITY_RULE = "conservative_clause_anchor_and_no_bibliography_v2"
TOKENIZER_JSON_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
POOL_TOKENIZER_IDENTITY = "sha256:a16266e484609c26c2ef6872be35e69733d4d80b6942fe588afc0109538dc337"
WORDS = re.compile(r"\w+", re.UNICODE)
ENGLISH_WORDS = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
ENDINGS = re.compile(r'''[.!?]+["'\u201d\u2019)\]]*''')
ABBREVIATIONS = frozenset("mr mrs ms dr prof st sr jr vs etc e.g i.e fig figs eq eqs vol no nos pp p sec ch ed eds inc ltd co corp dept approx ref refs misc jan feb mar apr jun jul aug sep sept oct nov dec al cf viz esp resp".split())
AUTHOR_INITIAL = re.compile(r"(?<!\w)[^\W\d_]\.(?=\s|[A-Z]|$)", re.UNICODE)
REFERENCE_META = re.compile(r"\b(?:doi|isbn|issn|arxiv)\b|\b(?:pp?|vol|no)\.\s*\d|\bvolume\s+\d|\(eds?\.\)", re.IGNORECASE)
HEADING_START = re.compile(r"^[\s\[(_*]*(?:(?:chapter|section|appendix|table|figure|fig\.|equation)\s+[\dIVXLC]|references\b|bibliography\b)", re.IGNORECASE)
# Eligibility anchors deliberately sacrifice recall. They are a conservative
# source-text filter, not an automatic grammatical-completeness proof.
CLAUSE_ANCHORS = frozenset("""
am is are was were has have had do does did can could will would shall should must may might
said says say told tells tell thought thinks think knew knows know found finds find
saw sees see heard hears hear felt feels feel became becomes become began begins begin
came comes come went goes go took takes take gave gives give made makes make
got gets get kept keeps keep left leaves leave brought brings bring stood stands stand
sat sits sit held holds hold lay lies lie meant means mean put puts set sets
wrote writes write read reads ran runs run grew grows grow met meets meet
let lets chose chooses choose showed shows show understood understands understand
appeared appears appear asked asks ask answered answers answer called calls call
looked looks look seemed seems seem wanted wants want needed needs need
used uses use worked works work lived lives live moved moves move turned turns turn
continued continues continue remained remains remain crossed crosses cross
carried carries carry followed follows follow allowed allows allow provided provides provide
included includes include contained contains contain represented represents represent
reported reports report described describes describe indicated indicates indicate
suggested suggests suggest required requires require explained explains explain
resulted results result observed observes observe demonstrated demonstrates demonstrate
produced produces produce caused causes cause increased increases increase
decreased decreases decrease reduced reduces reduce improved improves improve
changed changes change developed develops develop considered considers consider
supported supports support depended depends depend differed differs differ
occurred occurs occur involved involves involve obtained obtains obtain
applied applies apply compared compares compare measured measures measure
estimated estimates estimate assumed assumes assume concluded concludes conclude
identified identifies identify determined determines determine established establishes establish
offered offers offer helped helps help expected expects expect believed believes believe
remembered remembers remember returned returns return passed passes pass
stopped stops stop started starts start opened opens open closed closes close
reached reaches reach entered enters enter walked walks walk watched watches watch
waited waits wait smiled smiles smile cried cries cry laughed laughs laugh
spoke speaks speak slept sleeps sleep died dies die fell falls fall rose rises rise
saved saves save lost loses lose won wins win paid pays pay bought buys buy
sent sends send received receives receive led leads lead existed exists exist
formed forms form served serves serve covered covers cover added adds add
removed removes remove replaced replaces replace maintained maintains maintain
preserved preserves preserve accepted accepts accept refused refuses refuse
preferred prefers prefer achieved achieves achieve concerned concerns concern
consisted consists consist related relates relate addressed addresses address
emphasized emphasizes emphasize revealed reveals reveal confirmed confirms confirm
verified verifies verify assessed assesses assess evaluated evaluates evaluate
enabled enables enable prevented prevents prevent limited limits limit
managed manages manage failed fails fail succeeded succeeds succeed
attempted attempts attempt sought seeks seek recognized recognizes recognize
noticed notices notice agreed agrees agree denied denies deny decided decides decide
promised promises promise hoped hopes hope feared fears fear loved loves love
enjoyed enjoys enjoy suffered suffers suffer listened listens listen
arrived arrives arrive departed departs depart traveled travels travel
learned learns learn studied studies study taught teaches teach
belonged belongs belong mattered matters matter happened happens happen
""".split())
MOVE = re.compile(r"(.+?) (?:moved|journeyed|travelled|went|went back) to the (\w+)\.")
OBJECT_EVENT = re.compile(r"(.+?) (?:took|got|grabbed|picked up|left|discarded|dropped|put down) the (\w+)(?: there)?\.")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def verified_file(path, expected):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != expected["bytes"] or file_sha(path) != expected["sha256"]:
        raise ValueError("input bytes differ from the frozen manifest: " + str(path))
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": expected["sha256"]}


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


class EntityMatcher:
    """Whole-name match without a slow thousands-alternative regex."""
    def __init__(self, entities):
        self.by_first = defaultdict(list)
        for entity in sorted({normalize_text(name) for name in entities}, key=lambda x: (-len(x), x)):
            token = WORDS.match(entity)
            if token is None:
                raise ValueError("protected entities must begin with a word character")
            self.by_first[token.group()].append(entity)

    def match(self, text):
        text = normalize_text(text)
        for token in WORDS.finditer(text):
            for entity in self.by_first.get(token.group(), ()):
                if text.startswith(entity, token.start()):
                    end = token.start() + len(entity)
                    if end == len(text) or not (text[end].isalnum() or text[end] == "_"):
                        return entity
        return None


def collect_babi_entities(rows):
    people, objects, statements, counts = set(), set(), set(), Counter()
    for row in rows:
        if row.get("family") not in ("babi_qa1", "babi_qa2") or row.get("variant") != "base":
            continue
        counts[row["family"]] += 1
        for sentence in row["blocks"]:
            if sentence in statements:
                continue
            statements.add(sentence)
            move, item = MOVE.fullmatch(sentence.strip()), OBJECT_EVENT.fullmatch(sentence.strip())
            if move:
                people.add(move.group(1))
            elif item:
                people.add(item.group(1))
                objects.add(item.group(2))
            else:
                raise ValueError("unrecognized original bAbI public event: " + sentence)
    if not people or not objects or set(counts) != {"babi_qa1", "babi_qa2"}:
        raise ValueError("both QA1 and QA2 public source vocabularies are required")
    return {"people": sorted(people), "objects": sorted(objects), "base_worlds_by_family": dict(counts),
            "unique_public_event_sentences": len(statements), "question_or_gold_fields_used": False}


def protected_entities(name_pool, world_source, curriculum_manifest):
    manifest = json.loads(Path(curriculum_manifest).read_text(encoding="utf-8"))
    name_identity = verified_file(name_pool, manifest["sources"]["retained_name_pools"])
    source_identity = verified_file(world_source, manifest["files"][Path(world_source).name])
    pools = json.loads(Path(name_pool).read_text(encoding="utf-8"))["pools"]
    names = {split: sorted({row["name"] if isinstance(row, dict) else row for row in pools[split]}) for split in SPLITS}
    for split, values in names.items():
        if not values or any(not isinstance(x, str) or not x.strip() or x != x.strip() for x in values):
            raise ValueError("invalid synthetic name pool: " + split)
    with Path(world_source).open(encoding="utf-8") as stream:
        # Source-family prefilter avoids parsing unrelated large Hotpot rows.
        rows = (json.loads(line) for line in stream if '"babi_qa1"' in line or '"babi_qa2"' in line)
        babi = collect_babi_entities(rows)
    all_names = set().union(*(set(value) for value in names.values()))
    entities = sorted(all_names | set(babi["people"]) | set(babi["objects"]))
    return entities, {"schema": "v7_filler_global_entity_exclusions_v1", "entities": entities,
        "entities_sha256": digest(entities), "synthetic_names_by_split": {k: len(v) for k, v in names.items()},
        "synthetic_name_union": len(all_names), "synthetic_names_sha256": digest(sorted(all_names)),
        "covers_potential_absent_names": True, "babi_source_audit": babi,
        "explicit_coverage_checks": {name: name in entities for name in ("Fred", "Julie", "Mary", "John", "Daniel", "Sandra", "apple", "football", "milk")},
        "sources": {"name_pool": name_identity, "babi_public_worlds": source_identity,
                    "curriculum_manifest_sha256": file_sha(curriculum_manifest)},
        "matching": "Unicode NFKC/casefold/whitespace; whole full-name boundaries, possessives allowed",
        "selection_inputs": "global source/name schema only; no current question, gold, support or output"}


def group_split(group_id, seed=17):
    value = int(digest(["v7_natural40m_group_split_v1", seed, group_id]), 16) % 10000
    return "train" if value < 8000 else "val" if value < 9000 else "test"


def byte_decoder(tokenizer_path):
    path = Path(tokenizer_path)
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("decoder", {}).get("type") != "ByteLevel":
        raise ValueError("the frozen tokenizer must use the ByteLevel decoder")
    # The standard byte-to-unicode bijection used by the frozen Qwen tokenizer.
    alphabet = list(range(ord("!"), ord("~") + 1)) + list(range(161, 173)) + list(range(174, 256))
    codepoints = list(alphabet)
    extra = 0
    for value in range(256):
        if value not in alphabet:
            alphabet.append(value)
            codepoints.append(256 + extra)
            extra += 1
    inverse = {chr(codepoint): value for value, codepoint in zip(alphabet, codepoints)}
    mapping = {}
    for piece, token in config["model"]["vocab"].items():
        mapping[int(token)] = bytes(inverse[char] for char in piece)
    for item in config.get("added_tokens", []):
        mapping[int(item["id"])] = item["content"].encode("utf-8")
    return mapping


def contiguous_runs(segments):
    """Each segment is (document_start, document_end, pool_row)."""
    ordered = sorted(segments)
    run = []
    for segment in ordered:
        if segment[1] - segment[0] != 128 or segment[0] < 0:
            raise ValueError("original segments must span exactly 128 tokens")
        if run and segment[0] < run[-1][1]:
            raise ValueError("overlapping/duplicate document token intervals")
        if run and segment[0] != run[-1][1]:
            yield run
            run = []
        run.append(segment)
    if run:
        yield run


def sentence_spans(text, *, document_start=False):
    """Yield complete-rule spans only; never use an unobserved run continuation.

    A boundary needs terminal punctuation, optional closing quotes/brackets,
    observed whitespace, then a capital/digit start (possibly after opening
    quotes). Abbreviations, initials, acronyms and ellipses are not boundaries.
    For clipped runs the head before the first such boundary is discarded;
    every run tail after the final observed boundary is discarded.
    """
    start = 0 if document_start else None
    for match in ENDINGS.finditer(text):
        punct = match.group()
        if punct.startswith(".."):
            continue
        if punct.startswith("."):
            before = text[max(0, match.start() - 32):match.start()]
            word = re.search(r"([A-Za-z]+)$", before)
            if (word and (word.group().casefold() in ABBREVIATIONS
                          or (len(word.group()) == 1 and word.group().isupper()))
                    or re.search(r"(?:\b[A-Za-z]\.)+[A-Za-z]$", before)):
                continue
        after = match.end()
        if after == len(text) or not text[after].isspace():
            continue
        while after < len(text) and text[after].isspace():
            after += 1
        visible = after
        while visible < len(text) and text[visible] in '"\'\u201c\u2018([':
            visible += 1
        if visible == len(text) or not (text[visible].isupper() or text[visible].isdigit()):
            continue
        if start is not None:
            left, right = start, match.end()
            while left < right and text[left].isspace():
                left += 1
            while right > left and text[right - 1].isspace():
                right -= 1
            if left < right:
                yield left, right
        start = after


def sentence_quality(text, source_token_count):
    if not 8 <= source_token_count <= 128:
        return "token_length_outside_8_128"
    if any(char == "\ufffd" or 0xD800 <= ord(char) <= 0xDFFF or (ord(char) < 32 and not char.isspace()) for char in text):
        return "invalid_unicode_or_control"
    if len(ENGLISH_WORDS.findall(text)) < 4:
        return "fewer_than_four_words"
    nonspace = [char for char in text if not char.isspace()]
    if not nonspace or sum(char.isalpha() for char in nonspace) / len(nonspace) < .5:
        return "low_letter_fraction"
    if re.search(r"<[^>]{1,100}>|\\[A-Za-z]+|https?://|www\.|[$`]|(?:^|\n)\s*#{1,6}\s", text):
        return "markup_code_or_url"
    if re.search(r"\n\s*\n|\S[ \t]{4,}\S|(?:^|\n)[ \t]{4,}\S", text):
        return "nonprose_paragraph_or_column_layout"
    if HEADING_START.search(text):
        return "heading_or_table_start"
    if AUTHOR_INITIAL.search(text):
        return "author_initial_or_abbreviation_fragment"
    if REFERENCE_META.search(text):
        return "bibliographic_metadata"
    if text.count('"') % 2 or text.count("\u201c") != text.count("\u201d"):
        return "unbalanced_double_quotes"
    for opening, closing in (("(", ")"), ("[", "]"), ("{", "}")):
        balance = 0
        for char in text:
            balance += int(char == opening) - int(char == closing)
            if balance < 0:
                return "unbalanced_brackets"
        if balance:
            return "unbalanced_brackets"
    if not set(word.casefold() for word in ENGLISH_WORDS.findall(text)) & CLAUSE_ANCHORS:
        return "no_declared_clause_anchor"
    return None


def load_segments(pool_dir):
    folder = Path(pool_dir)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    identities = {name: verified_file(folder / name, manifest["outputs"][name])
                  for name in ("pool.npy", "metadata.jsonl", "validation.metadata.jsonl")}
    if (manifest.get("format") != "memory_qa_v3_recall_pool_v1" or manifest.get("total_tokens") != 40_000_000
            or manifest.get("segment_tokens") != 128 or not manifest.get("production_ready")):
        raise ValueError("the complete original natural40M manifest is required")
    pool = np.load(folder / "pool.npy", mmap_mode="r", allow_pickle=False)
    if (pool.dtype != np.int32 or pool.shape != (manifest["total_segments"], 128)
            or pool.size != 40_000_000 or manifest["tokenizer_identity"] != POOL_TOKENIZER_IDENTITY):
        raise ValueError("natural40M dimensions differ")
    documents, hashes = {}, set()
    with (folder / "metadata.jsonl").open(encoding="utf-8") as stream:
        count = 0
        for index, line in enumerate(stream):
            if not line.strip():
                raise ValueError("metadata may not contain blank/unindexed rows")
            row = json.loads(line)
            if index >= len(pool) or row["split"] != "train" or row["source"] not in ("web", "books", "papers"):
                raise ValueError("metadata rows are not aligned old TRAIN segments")
            digest_bytes = hashlib.sha256(pool[index].astype("<i4", copy=False).tobytes()).hexdigest()
            if digest_bytes != row["segment_sha256"]:
                raise ValueError("segment token bytes differ from metadata")
            hashes.add(digest_bytes)
            identity = (row["group_id"], row["source"])
            doc = documents.setdefault(row["document_id"], {"identity": identity, "segments": []})
            if doc["identity"] != identity:
                raise ValueError("one document has conflicting source/group metadata")
            doc["segments"].append((row["token_start"], row["token_end"], index))
            count += 1
    if count != len(pool):
        raise ValueError("not every pool row has source metadata")
    groups = {item["identity"][0] for item in documents.values()}
    validation_groups, validation_hashes = set(), set()
    with (folder / "validation.metadata.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            validation_groups.add(row["group_id"])
            validation_hashes.add(row["segment_sha256"])
    if groups & validation_groups or hashes & validation_hashes:
        raise ValueError("source pool overlaps validation/drift groups or exact segments")
    binding = {"manifest_sha256": file_sha(folder / "manifest.json"), "files": identities,
        "tokenizer_identity": manifest["tokenizer_identity"], "documents": len(documents),
        "source_groups": len(groups), "segments": len(pool), "tokens": int(pool.size),
        "validation_metadata_only_checked": True, "validation_token_file_read": False,
        "validation_group_overlap": 0, "validation_segment_overlap": 0}
    return pool, documents, binding


def extract_sentences(pool, documents, decoder, matcher, *, seed=17, progress=None):
    retained, stats, rejected_entities = {}, Counter(), Counter()
    group_assignments = {}
    for doc_number, (document_id, document) in enumerate(sorted(documents.items()), 1):
        group, source = document["identity"]
        stats["source/" + source + "/documents_scanned"] += 1
        stats["source/" + source + "/segments_scanned"] += len(document["segments"])
        split = group_assignments.setdefault(group, group_split(group, seed))
        for run in contiguous_runs(document["segments"]):
            stats["contiguous_runs"] += 1
            stats["single_segment_runs"] += len(run) == 1
            ids = np.concatenate([pool[row] for _, _, row in run])
            pieces = [decoder[int(token)] for token in ids]
            byte_offsets = np.zeros(len(pieces) + 1, dtype=np.int64)
            byte_offsets[1:] = np.cumsum([len(piece) for piece in pieces])
            raw = b"".join(pieces)
            text = raw.decode("utf-8", errors="surrogateescape")
            for left, right in sentence_spans(text, document_start=run[0][0] == 0):
                stats["boundary_candidates"] += 1
                stats["source/" + source + "/boundary_candidates"] += 1
                sentence = text[left:right]
                left_byte = len(text[:left].encode("utf-8", errors="surrogateescape"))
                right_byte = left_byte + len(sentence.encode("utf-8", errors="surrogateescape"))
                first = bisect_right(byte_offsets, left_byte) - 1
                end = bisect_left(byte_offsets, right_byte)
                reason = sentence_quality(sentence, end - first)
                if reason:
                    stats["excluded/" + reason] += 1
                    stats["source/" + source + "/excluded/" + reason] += 1
                    continue
                entity = matcher.match(sentence)
                if entity is not None:
                    stats["excluded/protected_entity"] += 1
                    stats["source/" + source + "/excluded/protected_entity"] += 1
                    rejected_entities[entity] += 1
                    continue
                normalized = normalize_text(sentence)
                key, surface_hash = digest(normalized), digest(sentence)
                start_token, end_token = run[0][0] + first, run[0][0] + end
                origin = {"source_document_id": document_id, "source_group_id": group, "source": source,
                    "original_pool_split": "train", "filler_split": split,
                    "document_token_start": start_token, "document_token_end": end_token,
                    "run_document_token_start": run[0][0], "run_document_token_end": run[-1][1],
                    "first_token_byte_offset": int(left_byte - byte_offsets[first]),
                    "last_token_byte_limit": int(right_byte - byte_offsets[end - 1]),
                    "pool_rows": [row for start, stop, row in run if start < end_token and stop > start_token],
                    "source_text_sha256": surface_hash, "source_utf8_sha256": hashlib.sha256(sentence.encode("utf-8")).hexdigest()}
                item = retained.setdefault(key, {"schema": "v7_natural_40m_sentence_v1",
                    "id": "v7:natural40m:" + key, "normalized_text_sha256": key,
                    "text": sentence, "text_sha256": surface_hash, "origins": [], "surface_variants": {}})
                item["origins"].append(origin)
                item["surface_variants"][surface_hash] = sentence
                if surface_hash < item["text_sha256"]:
                    item["text"], item["text_sha256"] = sentence, surface_hash
                stats["accepted_occurrences_before_dedup"] += 1
                stats["source/" + source + "/accepted_occurrences_before_dedup"] += 1
        if progress and doc_number % 100 == 0:
            progress({"stage": "extract", "documents_done": doc_number, "documents_total": len(documents),
                      "candidate_sentences": stats["boundary_candidates"], "unique_retained_so_far": len(retained)})
    rows_by_split = {split: [] for split in SPLITS}
    excluded_duplicates = []
    for item in retained.values():
        splits = {origin["filler_split"] for origin in item["origins"]}
        item["origins"].sort(key=lambda x: (x["source_group_id"], x["source_document_id"], x["document_token_start"], x["first_token_byte_offset"]))
        if len(splits) > 1:
            stats["excluded/cross_split_duplicate_sentences"] += 1
            excluded_duplicates.append({"id": item["id"], "normalized_text_sha256": item["normalized_text_sha256"],
                "origins": item["origins"], "reason": "same normalized sentence occurs in independently assigned document splits"})
            continue
        split = next(iter(splits))
        item["split"] = split
        item["source_group_ids"] = sorted({origin["source_group_id"] for origin in item["origins"]})
        item["source_document_ids"] = sorted({origin["source_document_id"] for origin in item["origins"]})
        item["surface_variants"] = [{"text_sha256": key, "text": value} for key, value in sorted(item["surface_variants"].items())]
        rows_by_split[split].append(item)
    for split, rows in rows_by_split.items():
        rows.sort(key=lambda row: (digest(["v7_natural40m_sentence_order_v1", seed, row["id"]]), row["id"]))
    return rows_by_split, excluded_duplicates, dict(stats), dict(rejected_entities), group_assignments


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def build_pool(pool_dir, tokenizer, name_pool, world_source, curriculum_manifest, out, *, seed=17, minimum_train=100000, progress=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    entities, entity_receipt = protected_entities(name_pool, world_source, curriculum_manifest)
    pool, documents, binding = load_segments(pool_dir)
    if file_sha(Path(tokenizer) / "tokenizer.json") != TOKENIZER_JSON_SHA256:
        raise ValueError("tokenizer.json differs from the frozen Qwen byte vocabulary")
    decoder = byte_decoder(Path(tokenizer) / "tokenizer.json")
    rows, duplicates, stats, entity_counts, assignments = extract_sentences(pool, documents, decoder, EntityMatcher(entities), seed=seed, progress=progress)
    counts = {split: len(rows[split]) for split in SPLITS}
    out.mkdir(parents=True)
    for split in SPLITS:
        write_jsonl(out / (split + ".jsonl"), rows[split])
    write_jsonl(out / "excluded_cross_split_duplicates.jsonl", duplicates)
    write_json(out / "entity_exclusions.json", entity_receipt)
    write_json(out / "document_group_splits.json", {"schema": "v7_natural40m_group_splits_v1",
        "seed": seed, "assignments": dict(sorted(assignments.items()))})
    files = [split + ".jsonl" for split in SPLITS] + ["excluded_cross_split_duplicates.jsonl", "entity_exclusions.json", "document_group_splits.json"]
    result = {"schema": SCHEMA, "status": "complete", "version": out.name, "seed": seed,
        "minimum_train_sentences": minimum_train, "minimum_train_met": counts["train"] >= minimum_train,
        "counts_by_split": counts, "statistics": stats, "protected_entity_hit_counts": entity_counts,
        "pool_binding": binding, "tokenizer_json_sha256": file_sha(Path(tokenizer) / "tokenizer.json"),
        "protected_entities_sha256": entity_receipt["entities_sha256"],
        "rules": {"sentence_boundary": BOUNDARY_RULE, "abbreviations": sorted(ABBREVIATIONS),
            "continuity": "same document, exact adjacent original offsets, and both segments present in original pool; never bridge gaps",
            "edges": "discard every clipped run head before first observed boundary and every tail without observed next sentence start",
            "quality_rule": QUALITY_RULE,
            "quality": "8..128 original source tokens, >=4 English word spans, >=50% letters among nonspace characters; no malformed Unicode, URL, markup, math/code delimiters, paragraph breaks/column layouts, author-initial fragments, bibliographic metadata, numbered headings, unbalanced brackets or double quotes; at least one declared lexical clause anchor",
            "clause_anchors": sorted(CLAUSE_ANCHORS),
            "quality_limitation": "conservative source eligibility, not an automatic grammatical-completeness proof; false rejections are allowed",
            "entity_filter": "global all-split synthetic names (including potential absent entities), plus source-only original QA1/QA2 people/objects; whole-name NFKC/casefold matching",
            "document_split": "sha256(namespace, seed, original merged group) modulo10000: <8000 train, <9000 val, else test",
            "deduplication": "NFKC/casefold/whitespace normalized sentence; retain all surface variants and source occurrences; drop cross-split duplicates everywhere",
            "sentence_order": "fixed seed hash of sentence identity within each split",
            "allowed_target_families": ["controlled", "babi_qa1", "babi_qa2"], "hotpot_mixing_allowed": False},
        "group_counts_by_split": dict(Counter(assignments.values())),
        "unique_sentences_with_multiple_origins_by_split": {s: sum(len(r["origins"]) > 1 for r in rows[s]) for s in SPLITS},
        "source_composition_by_split": {s: {
            "unique_sentences_by_any_origin_source": dict(Counter(source for row in rows[s]
                for source in {origin["source"] for origin in row["origins"]})),
            "origin_occurrences_by_source": dict(Counter(origin["source"] for row in rows[s]
                for origin in row["origins"]))} for s in SPLITS},
        "model_calls": 0, "gpu_used": False, "validation_token_file_read": False,
        "questions_gold_or_outputs_used": False, "new_dataset_worlds_written": False,
        "frequency_coverage": "not yet generated for these sentences; old 256-pool/51-key artifacts do not cover this pool",
        "files": {name: {"bytes": (out / name).stat().st_size, "sha256": file_sha(out / name)} for name in files},
        "source_code_sha256": file_sha(__file__)}
    write_json(out / "manifest.json", result)
    return result


def load_pool(path, *, split="train", limit=None):
    folder = Path(path)
    if split not in SPLITS or (limit is not None and (type(limit) is not int or limit < 0)):
        raise ValueError("invalid filler split or limit")
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA or manifest.get("status") != "complete":
        raise ValueError("not a complete natural40M sentence pool")
    source_path = folder / (split + ".jsonl")
    source_identity = verified_file(source_path, manifest["files"][source_path.name])
    rows, ids, groups = [], set(), set()
    row_count = 0
    with source_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if (row.get("schema") != "v7_natural_40m_sentence_v1" or row.get("split") != split
                    or row["text_sha256"] != digest(row["text"])
                    or row["normalized_text_sha256"] != digest(normalize_text(row["text"]))
                    or row["id"] != "v7:natural40m:" + row["normalized_text_sha256"]
                    or row["id"] in ids or not row["origins"]
                    or any(origin["original_pool_split"] != "train" or origin["filler_split"] != split for origin in row["origins"])):
                raise ValueError("invalid natural40M sentence identity/split")
            origin_groups = {origin["source_group_id"] for origin in row["origins"]}
            if (set(row["source_group_ids"]) != origin_groups
                    or set(row["source_document_ids"]) != {origin["source_document_id"] for origin in row["origins"]}
                    or any(group_split(group, manifest["seed"]) != split for group in origin_groups)):
                raise ValueError("natural40M sentence lost a duplicate origin or crossed document splits")
            variants = {item["text_sha256"]: item["text"] for item in row["surface_variants"]}
            if (variants.get(row["text_sha256"]) != row["text"]
                    or any(key != digest(value) or digest(normalize_text(value)) != row["normalized_text_sha256"]
                           for key, value in variants.items())
                    or any(origin["source_text_sha256"] not in variants for origin in row["origins"])):
                raise ValueError("natural40M sentence surface provenance differs")
            for origin in row["origins"]:
                if (origin["source"] not in ("web", "books", "papers")
                        or not origin["pool_rows"]
                        or not origin["run_document_token_start"] <= origin["document_token_start"] < origin["document_token_end"] <= origin["run_document_token_end"]
                        or origin["first_token_byte_offset"] < 0 or origin["last_token_byte_limit"] <= 0
                        or origin["source_utf8_sha256"] != hashlib.sha256(variants[origin["source_text_sha256"]].encode("utf-8")).hexdigest()):
                    raise ValueError("natural40M sentence source interval/hash differs")
            ids.add(row["id"])
            groups.update(origin_groups)
            row_count += 1
            if limit is None or len(rows) < limit:
                rows.append(row)
    if row_count != manifest["counts_by_split"][split]:
        raise ValueError("natural40M sentence count differs from manifest")
    identity = {"directory": str(folder.resolve()), "manifest_sha256": file_sha(manifest_path),
        "schema": SCHEMA, "split": split, "seed": manifest["seed"], "file": source_identity,
        "total_sentences_in_split": row_count, "returned_sentences": len(rows), "source_group_count": len(groups),
        "minimum_train_met": manifest["minimum_train_met"], "protected_entities_sha256": manifest["protected_entities_sha256"],
        "tokenizer_json_sha256": manifest["tokenizer_json_sha256"], "pool_sha256": manifest["pool_binding"]["files"]["pool.npy"]["sha256"]}
    return rows, identity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-dir", type=Path, default=ROOT / "data/recall_v3_20261028")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "models/Qwen3-0.6B")
    parser.add_argument("--name-pool", type=Path, default=ROOT / "results/backattn_zero_check_20261029/dataset.json")
    parser.add_argument("--world-source", type=Path, default=ROOT / "data/v5_rerun_20261102/worlds.jsonl")
    parser.add_argument("--curriculum-manifest", type=Path, default=ROOT / "data/v5_rerun_20261102/manifest.json")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--minimum-train", type=int, default=100000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    progress = lambda value: print(json.dumps(value), flush=True)
    receipt = build_pool(args.pool_dir, args.tokenizer, args.name_pool, args.world_source,
        args.curriculum_manifest, args.out, seed=args.seed, minimum_train=args.minimum_train, progress=progress)
    progress({"out": str(args.out.resolve()), "counts_by_split": receipt["counts_by_split"],
              "minimum_train_met": receipt["minimum_train_met"], "status": receipt["status"]})


if __name__ == "__main__":
    main()
