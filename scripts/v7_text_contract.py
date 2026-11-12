"""V7-only line-boundary rendering; raw source and gold objects stay intact.

Every nonblank source/Recall line has an ASCII space immediately before its
first non-horizontal-whitespace character. Existing whitespace is preserved;
one space is inserted only when that boundary does not already have one.
Prompt text, interior text, and token chunks are not rewritten.
"""
from __future__ import annotations

import re

from v6_readout_contract import target_text as raw_target_text, validate_arm
from v7_answer_contract import canonical_numeric_answer


TEXT_CONTRACT_SCHEMA = "v7_source_recall_line_boundary_v1"
_LINE_ENDING = re.compile(r"(\r\n|\r|\n)")


def text_contract():
    return {
        "schema": TEXT_CONTRACT_SCHEMA,
        "source": "ensure one ASCII space immediately before the first nonblank character of each nonblank physical source line; retain existing whitespace",
        "recall": "the same boundary rule on R Recall support lines only",
        "source_chunks": "tokenize each complete rendered source block once, then slice exact IDs to at most 128 tokens; never add a space per chunk",
        "prompt": "unchanged V6 R/X question-only prompt",
        "answer": "V7 numeric-only terminal-period canonicalization; raw answer retained",
        "raw_fields": "world blocks, question recall supports, and answer are never mutated",
        "recall_scoring": "remove at most one ASCII presentation space at the first-word boundary per Recall line, preserving all other whitespace and punctuation",
    }


def _map_lines(text, transform):
    if not isinstance(text, str):
        raise TypeError("source/Recall text must be a string")
    pieces = _LINE_ENDING.split(text)
    for index in range(0, len(pieces), 2):
        line = pieces[index]
        boundary = len(line) - len(line.lstrip(" \t"))
        if boundary == len(line):
            continue
        pieces[index] = transform(line, boundary)
    return "".join(pieces)


def canonical_source_text(text):
    """Idempotent model view of one raw source or Recall-support string.

Only ASCII line-prefix whitespace is inspected. Spaces already present are
not collapsed; tabs and CR/LF endings are retained byte-for-byte. Adding a
space after a leading tab still gives the first word its space-prefixed BPE.
"""
    def ensure(line, boundary):
        if boundary and line[boundary - 1] == " ":
            return line
        return line[:boundary] + " " + line[boundary:]

    return _map_lines(text, ensure)


def strip_one_boundary_space(text):
    """Recall-scoring view only: remove at most one ASCII boundary space.

Call this on the Recall body and its support reference, never the answer or
the entire prompt. Extra indentation, punctuation and interior spaces remain
significant; this is deliberately not strip(), lstrip(), or whitespace fold.
"""
    def remove(line, boundary):
        if boundary and line[boundary - 1] == " ":
            return line[:boundary - 1] + line[boundary:]
        return line

    return _map_lines(text, remove)


def tokenize_source_blocks(tokenizer, blocks, *, max_block_tokens=128):
    if type(max_block_tokens) is not int or not 1 <= max_block_tokens <= 128:
        raise ValueError("V7 source chunks must remain within 1..128 tokens")
    result = []
    for raw_text in blocks:
        ids = list(tokenizer.encode(canonical_source_text(raw_text), add_special_tokens=False))
        result.extend(ids[start:start + max_block_tokens]
                      for start in range(0, len(ids), max_block_tokens))
    return result


def render_question(question, *, arm):
    """Return a separate model-target view; do not change the raw gold dict."""
    validate_arm(arm)
    raw_target_text(question, arm=arm)  # Preserve original input validation.
    rendered = dict(question)
    rendered["answer"] = canonical_numeric_answer(question["answer"])
    if arm == "R" and question["needs_recall"]:
        rendered["recall"] = [canonical_source_text(text) for text in question["recall"]]
    return rendered


def target_text(question, *, arm):
    """V7 model/reference target while leaving every raw annotation intact."""
    return raw_target_text(render_question(question, arm=arm), arm=arm)
