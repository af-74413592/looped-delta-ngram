"""Offline address-provenance diagnostics; never a retrieval or loss input.

Inputs are Python rows, numbers, and source-ID sets, not model tensors. Callers
must detach model scores/weights before passing their CPU lists here. This
module has no torch/model dependency, selects no model candidates, and mutates
no input. Its output consists only of JSON-safe diagnostic values.

A source tag means that a fact turn's D1 or its actual reply's D3 touched an
address. It does NOT prove that the row still preserves that fact, that a
generated reply was correct, or that a shared/colliding row has one owner.
Writers can mix or overwrite content without removing historical provenance.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import math
from numbers import Integral, Real


Row = tuple[int, int]
SourceId = str | int


def _row(value) -> Row:
    if len(value) != 2 or any(not isinstance(part, Integral) or isinstance(part, bool) or part < 0
                              for part in value):
        raise ValueError("rows must be nonnegative integer (head, row) pairs")
    return int(value[0]), int(value[1])


def _source(value) -> SourceId:
    if isinstance(value, str):
        return value
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    raise TypeError("source IDs must be strings or integers")


def _numbers(values, name: str) -> list[float]:
    result = []
    for value in values:
        if not isinstance(value, Real) or isinstance(value, bool):
            raise TypeError(f"{name} must contain detached Python numbers, not tensors")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite")
        result.append(number)
    return result


def add_source_rows(
    row_sources: Mapping[Row, Collection[SourceId]],
    rows: Collection[Row],
    source_id: SourceId,
) -> dict[Row, frozenset[SourceId]]:
    """Return a new provenance map, retaining all sources of shared addresses.

    Use actual observed/generated body-token write events. Do not supply gold
    future replies at evaluation time. The caller owns that causal boundary;
    this helper deliberately accepts no text, tokenizer, labels, or model.
    """
    source_id = _source(source_id)
    result = {_row(row): frozenset(_source(source) for source in sources)
              for row, sources in row_sources.items()}
    for row in rows:
        row = _row(row)
        result[row] = result.get(row, frozenset()) | {source_id}
    return result


def uniform_hit_probability(candidate_count: int, relevant_count: int,
                            selection_count: int) -> float:
    """Probability of >=1 relevant row in uniform sampling without replacement.

    This is 1 - C(N-m,k)/C(N,k), not k/N unless m=1. All counts refer to
    deduplicated physical rows, and k is the actual number of selected rows.
    The log/expm1 computation avoids cancellation for small hit probabilities.
    """
    for value in (candidate_count, relevant_count, selection_count):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
            raise ValueError("counts must be nonnegative integers")
    n, m, k = int(candidate_count), int(relevant_count), int(selection_count)
    if m > n or k > n:
        raise ValueError("relevant and selected row counts cannot exceed candidates")
    if not n or not m or not k:
        return 0.0
    if n - m < k:
        return 1.0
    log_no_hit = math.fsum(math.log1p(-m / (n - index)) for index in range(k))
    return min(1.0, max(0.0, -math.expm1(log_no_hit)))


def audit_retrieval(
    candidates: Sequence[Row],
    scores: Sequence[float],
    selected_rows: Sequence[Row],
    row_sources: Mapping[Row, Collection[SourceId]],
    relevant_source: SourceId,
    *,
    all_weights: Sequence[float] | None = None,
    question_touched_rows: Collection[Row] = (),
    question_new_rows: Collection[Row] = (),
) -> dict:
    """Describe an already completed read without affecting its computation.

    Scores and all_weights align with candidates. selected_rows is the actual
    Top-k result (usually k<=8), not inferred from gold provenance. During dense
    warmup the selected rows may be a logged Top-8 diagnostic while all_weights
    still represents the actual dense read. Weight-mass metrics use the latter.

    Rank ties use ascending physical (head,row), matching the reader's stable
    tie rule. Question-touched rows include collisions with historical rows;
    question-new rows are only addresses absent before that question's D1.
    These two sets must not be conflated when reporting self-write exposure.
    """
    candidates = [_row(row) for row in candidates]
    selected = [_row(row) for row in selected_rows]
    if len(candidates) != len(set(candidates)):
        raise ValueError("candidate rows must be deduplicated")
    if len(selected) != len(set(selected)):
        raise ValueError("selected rows must be deduplicated")
    candidate_set, selected_set = set(candidates), set(selected)
    if not selected_set <= candidate_set:
        raise ValueError("selected rows must belong to the candidate registry")
    scores = _numbers(scores, "scores")
    if len(scores) != len(candidates):
        raise ValueError("scores must align with candidates")
    sources = {_row(row): frozenset(_source(source) for source in values)
               for row, values in row_sources.items()}
    relevant_source = _source(relevant_source)
    touched = {_row(row) for row in question_touched_rows}
    newly_registered = {_row(row) for row in question_new_rows}
    if not newly_registered <= touched:
        raise ValueError("new question rows must be a subset of question-touched rows")
    relevant = {row for row in candidates if relevant_source in sources.get(row, ())}
    exclusive = {row for row in relevant if len(sources[row]) == 1}
    shared = {row for row in candidates if len(sources.get(row, ())) > 1}
    score_by_row = dict(zip(candidates, scores))
    ranked = sorted(candidates, key=lambda row: (-score_by_row[row], row))
    ranks = {row: index + 1 for index, row in enumerate(ranked)}
    n, m, k = len(candidates), len(relevant), len(selected)

    def selected_fraction(rows):
        return len(selected_set & rows) / k if k else 0.0

    result = {
        "scope": "historical_address_provenance_only",
        "relevant_source": relevant_source,
        "candidate_count": n,
        "relevant_candidate_count": m,
        "selected_count": k,
        "selected_relevant_count": len(selected_set & relevant),
        "hit_at_k": bool(selected_set & relevant),
        "relevant_best_rank": min((ranks[row] for row in relevant), default=None),
        "random_hit_at_k": uniform_hit_probability(n, m, k),
        "random_expected_relevant_count": k * m / n if n else 0.0,
        "selection_matches_score_topk": selected_set == set(ranked[:k]),
        "exclusive_relevant_candidate_count": len(exclusive),
        "exclusive_hit_at_k": bool(selected_set & exclusive),
        "exclusive_relevant_best_rank": min((ranks[row] for row in exclusive), default=None),
        "random_exclusive_hit_at_k": uniform_hit_probability(n, len(exclusive), k),
        "shared_source_candidate_count": len(shared),
        "shared_source_candidate_fraction": len(shared) / n if n else 0.0,
        "shared_source_selected_count": len(selected_set & shared),
        "shared_source_selected_fraction": selected_fraction(shared),
        "question_touched_candidate_count": len(candidate_set & touched),
        "question_touched_selected_count": len(selected_set & touched),
        "question_touched_selected_fraction": selected_fraction(touched),
        "question_new_candidate_count": len(candidate_set & newly_registered),
        "question_new_selected_count": len(selected_set & newly_registered),
        "question_new_selected_fraction": selected_fraction(newly_registered),
        "all_weight_mass": None,
        "selected_weight_mass": None,
        "relevant_weight_mass": None,
        "selected_relevant_weight_mass": None,
        "exclusive_relevant_weight_mass": None,
    }
    if all_weights is not None:
        weights = _numbers(all_weights, "all_weights")
        if len(weights) != n or any(weight < 0 for weight in weights):
            raise ValueError("all_weights must be nonnegative and aligned with candidates")
        if math.fsum(weights) > 1.0 + 1e-5:
            raise ValueError("real-row weight mass cannot exceed one")
        weight_by_row = dict(zip(candidates, weights))

        def mass(rows):
            return math.fsum(weight_by_row[row] for row in rows)

        result.update({
            "all_weight_mass": mass(candidate_set),
            "selected_weight_mass": mass(selected_set),
            "relevant_weight_mass": mass(relevant),
            "selected_relevant_weight_mass": mass(selected_set & relevant),
            "exclusive_relevant_weight_mass": mass(exclusive),
        })
    return result
