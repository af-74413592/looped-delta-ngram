"""Exact-value speedups for a state with tens of thousands of rows.

The 8B methods were trained on worlds of a few hundred rows. A 35,000-write
chain fills most of the 3 x 16,384 buckets, and three per-row Python loops
then dominate the run time. Each replacement below returns identical values
and is checked against the native code in the CPU tests:

* Mean-Slot ``_budget``: fixed key frequencies are cached per key, and masks
  are views from one ``unbind`` instead of one ``clone`` kernel per row.
* Mean-Slot ``state_fingerprint`` (decode guard, twice per question): bind
  metadata and tensor identities, pointers and versions to each row. This
  avoids a device-to-host copy per question. It is a structural check only,
  not a content hash for writes that bypass PyTorch version counters.
* Bucket-Delta ``replace`` for ``RowState`` (once per live row per write):
  a field copy instead of the dataclass constructor; ``RowState`` has no
  ``__post_init__``.

No arithmetic is changed. ``--native`` in chain.py disables all three.
Both modes compact newly written Bucket-Delta rows to release wave storage.
"""
from __future__ import annotations

import dataclasses


_BUCKET_FIELDS = ("matrix", "occupancy", "mean", "event_counts")


def compact_bucket_write(previous, updated):
    """Detach surviving rows from the large tensors backing a write wave.

    BucketMemory.write produces a fresh mask for *every* surviving row, even
    if its payload was untouched. Compare payload identities rather than the
    RowState object, the key or the block count (which can reset on eviction).
    The new dict is shallow. Existing untouched tensors stay shared.
    """
    old_rows = previous.rows if previous is not None else {}
    compact = None
    for key, row in updated.rows.items():
        old = old_rows.get(key)
        if (old is not None and row.matrix is old.matrix and row.occupancy is old.occupancy
                and row.mean is old.mean and row.event_counts is old.event_counts):
            continue
        if compact is None:
            compact = updated.rows.copy()
        compact[key] = dataclasses.replace(row, **{name: getattr(row, name).clone() for name in _BUCKET_FIELDS})
    return updated if compact is None else dataclasses.replace(updated, rows=compact)


def bucket_storage_stats(state) -> dict:
    """Live payload bytes and deduplicated underlying storage, excluding score/mask."""
    logical = 0
    storages = {}
    for row in state.rows.values():
        for name in _BUCKET_FIELDS:
            tensor = getattr(row, name)
            logical += tensor.numel() * tensor.element_size()
            storage = tensor.untyped_storage()
            storages[(storage.device, storage.data_ptr())] = storage.nbytes()
    actual = sum(storages.values())
    return {"logical_bytes": logical, "storage_bytes": actual,
            "storage_ratio": actual / logical if logical else 0.0}


def _mean_slot_fingerprint(state):
    # The runner only compares snapshots within a single decode. All the
    # metadata values below are immutable scalars or normalized key tuples.
    # Snapshot the bindings, not sums which silently survive a row swap.
    parts = [state.owner, state.collision_replacements, state.collision_dropped_events]
    for name in ("counts", "row_keys", "row_caps", "commits", "events", "last_budget"):
        mapping = getattr(state, name)
        parts.append((name, id(mapping), tuple(mapping.items())))
    for name in ("delta", "scores", "masks"):
        mapping = getattr(state, name)
        bindings = tuple((row, id(tensor), tensor.data_ptr(), tensor._version)
                         for row, tensor in mapping.items())
        parts.append((name, id(mapping), bindings))
    return tuple(parts)


def install_mean_slot(runner) -> dict:
    from ..mean_slot import memory as memory_module
    from ..mean_slot import runner as runner_module

    memory = runner.memory
    frequencies = memory.frequencies
    cache: dict = {}

    def probability(key):
        value = cache.get(key)
        if value is None:
            value = cache[key] = frequencies.probability(key)
        return value

    def budget(state):
        rows = sorted(state.delta)
        if not rows:
            state.last_budget = {"rows_before": 0, "rows_after": 0, "weighted_sum": 0.}
            return state
        import torch
        scores = torch.stack([state.scores[row] for row in rows])
        probabilities = torch.tensor([probability(state.row_keys[row]) for row in rows],
                                     device=scores.device, dtype=torch.float64)
        result = memory_module.solve_write_budget(scores, probabilities, budget=memory.budget)
        keep = (result.m.detach() > 0).tolist()
        state.last_budget = {"rows_before": len(rows), "rows_after": sum(keep),
                             "weighted_sum": float(result.weighted_sum.detach()), "bound": result.bound}
        masks = result.m.unbind(0)
        for i, row in enumerate(rows):
            if keep[i]:
                state.masks[row] = masks[i]
            else:
                for mapping in (state.delta, state.row_keys, state.counts, state.row_caps, state.scores, state.masks):
                    mapping.pop(row, None)
        return state

    memory._budget = budget
    runner_module.state_fingerprint = _mean_slot_fingerprint
    return {"mean_slot_budget": "cached fixed key frequencies; unbind mask views",
            "mean_slot_decode_guard": "row-bound metadata, tensor identities, data pointers and version counters"}


def uninstall_mean_slot(runner):
    from ..mean_slot import runner as runner_module
    runner.memory.__dict__.pop("_budget", None)
    runner_module.state_fingerprint = NATIVE_MEAN_SLOT_FINGERPRINT


def _native_mean_slot_fingerprint():
    from ..mean_slot import runner as runner_module
    return runner_module.state_fingerprint


NATIVE_MEAN_SLOT_FINGERPRINT = _native_mean_slot_fingerprint()


def install_bucket_delta() -> dict:
    from ..bucket_delta import memory as memory_module

    row_state = memory_module.RowState
    if "__post_init__" in vars(row_state) or getattr(row_state, "__slots__", None):
        raise RuntimeError("RowState changed; the field-copy replace no longer applies")
    native = dataclasses.replace
    fields = frozenset(field.name for field in dataclasses.fields(row_state))
    make = object.__new__

    def replace(obj, /, **changes):
        if type(obj) is row_state:
            if not changes.keys() <= fields:
                raise TypeError("unknown RowState fields: " + ", ".join(sorted(set(changes) - fields)))
            result = make(row_state)
            values = result.__dict__
            values.update(obj.__dict__)
            values.update(changes)
            return result
        return native(obj, **changes)

    memory_module.replace = replace
    return {"bucket_delta_row_replace": "field copy for RowState"}


def uninstall_bucket_delta():
    from ..bucket_delta import memory as memory_module
    memory_module.replace = dataclasses.replace
