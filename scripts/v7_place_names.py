"""Deterministic, alphabetic fictional place inventory for controlled worlds.

Four fixed-width syllables give 32**4 distinct names without numeric suffixes.
World-local sampling owns uniqueness; a repeated historical fact may refer to
the same place again, but different assigned values never share a pool entry.
"""
from __future__ import annotations

SYLLABLES = (
    "bal", "bel", "bir", "bor", "cal", "cel", "cor", "dar",
    "del", "dor", "fal", "fel", "fir", "gal", "gel", "gor",
    "hal", "hel", "hir", "kal", "kel", "kir", "lar", "lel",
    "lor", "mal", "mel", "mir", "nal", "nel", "nor", "ral",
)
POOL_SIZE = len(SYLLABLES) ** 4
SCHEMA = "v7_alphabetic_fictional_places_v1"


def place_name(index):
    if type(index) is not int or not 0 <= index < POOL_SIZE:
        raise ValueError("fictional place index is outside the frozen inventory")
    parts = []
    for _ in range(4):
        index, remainder = divmod(index, len(SYLLABLES))
        parts.append(SYLLABLES[remainder])
    parts.reverse()
    return (parts[0] + parts[1]).capitalize() + " " + (parts[2] + parts[3]).capitalize()


def sample_place(rng, used):
    if len(used) >= POOL_SIZE:
        raise ValueError("world exhausted the fictional place inventory")
    while True:
        value = place_name(rng.randrange(POOL_SIZE))
        if value not in used:
            used.add(value)
            return value


def contract():
    return {"schema": SCHEMA, "size": POOL_SIZE, "syllables": list(SYLLABLES),
            "numeric_suffixes": False, "uniqueness": "distinct assigned values within each source world",
            "shared_across_splits": True, "entity_pools_remain_split_disjoint": True}
