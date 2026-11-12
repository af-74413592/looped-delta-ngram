"""Lightweight shared V7 target/field normalization, independent of model code.

Only a terminal sentence period on an otherwise pure numeric short answer is
removed. Decimal points, abbreviations, dates, fractions, units and all other
punctuation remain significant. This does not alter V5/V6 scoring.
"""
from __future__ import annotations

import re


_NUMBER = re.compile(r"[+-]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def is_numeric_answer(value: object) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    return bool(_NUMBER.fullmatch(text) or (text.endswith(".") and _NUMBER.fullmatch(text[:-1])))


def canonical_numeric_answer(value: str) -> str:
    """Return trimmed text, dropping one period only for a pure numeric answer.

    7. -> 7 and 3.14. -> 3.14. U.S., St. Louis, 44th and internal decimal
    points remain unchanged. We do not reinterpret numeric value or notation.
    """
    if not isinstance(value, str):
        raise TypeError("answer must be a string")
    text = value.strip()
    if text.endswith(".") and _NUMBER.fullmatch(text[:-1]):
        return text[:-1]
    return text


def normalized_answer(value: object) -> str | None:
    """V6 case/whitespace normalization plus numeric-only terminal-period rule."""
    if not isinstance(value, str):
        return None
    return " ".join(canonical_numeric_answer(value).split()).casefold()


# The uninflected alias is convenient for callers outside the V7 evaluator.
normalize_answer = normalized_answer
