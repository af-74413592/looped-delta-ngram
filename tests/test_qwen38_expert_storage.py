"""Lossless compact expert state, checkpoint migration and cache invalidation."""
from dataclasses import asdict
import io

import pytest
import torch

from looped_delta_ngram.train.qwen38.expert_code import (
    ExpertBankIndex, ExpertCodeConfig, ExpertCodeIndex, validate_codes,
)
from looped_delta_ngram.train.qwen38.expert_storage import code_ids, take_code_rows
from looped_delta_ngram.train.qwen38.state import ActiveRowBank


def config(*, units=65_536, layers=1, top_k=2):
    return ExpertCodeConfig(layers, units, top_k, 1, "a" * 64, "b" * 64, "c" * 64)


def make_index(values, cfg=None):
    cfg = cfg or config()
    codes = torch.tensor(values, dtype=torch.int64)
    ids = torch.arange(1, len(codes) + 1)
    native = ExpertBankIndex(torch.zeros_like(ids), ids, codes)
    return ExpertCodeIndex(cfg, native, ExpertBankIndex.empty(cfg, device="cpu"))


def rows(ids):
    ids = torch.tensor(ids, dtype=torch.int64)
    return ActiveRowBank(torch.zeros_like(ids), ids, torch.zeros(len(ids), 160),
                         torch.ones_like(ids), torch.zeros(len(ids), 160))


def test_storage_is_exactly_two_bytes_per_id_without_narrowing_addresses():
    cfg = config(units=512, layers=48, top_k=10)
    values = torch.arange(10).expand(17, 48, 10).clone()
    index = make_index(values.tolist(), cfg)
    assert index.native.codes.dtype == torch.uint16
    assert index.native.codes.numel() * index.native.codes.element_size() == 17 * 960
    assert values.numel() * values.element_size() == 4 * index.native.codes.numel() * index.native.codes.element_size()
    assert index.native.owner_ids.dtype == index.native.row_ids.dtype == torch.int64
    assert torch.equal(code_ids(index.native.codes).long(), values)
    assert index.unigram.codes.dtype == torch.uint16


@pytest.mark.parametrize("units,values,dtype", [
    (513, [[[511, 512]]], torch.uint16),
    (65_536, [[[32_768, 65_535]]], torch.uint16),
    (65_537, [[[65_535, 65_536]]], torch.int64),
])
def test_storage_boundary_and_gather_preserve_unsigned_values(units, values, dtype):
    index = make_index(values, config(units=units))
    assert index.native.codes.dtype == dtype
    gathered = take_code_rows(index.native.codes, torch.tensor([0, 0]), dtype=torch.int64)
    assert gathered.tolist() == values * 2
    assert code_ids(index.native.codes).tolist() == values


@pytest.mark.parametrize("values", [
    [[[-1, 1]]], [[[0, 65_536]]], [[[511, 511]]], [[[512, 511]]],
])
def test_invalid_legacy_values_are_rejected_before_any_uint16_cast(values):
    with pytest.raises(ValueError, match="sorted distinct"):
        make_index(values)
    snapshot = make_index([[[511, 512]]]).state_dict()
    snapshot["schema"] = "qwen38_expert_index_v1"
    snapshot["native"]["codes"] = torch.tensor(values, dtype=torch.int64)
    snapshot["unigram"]["codes"] = snapshot["unigram"]["codes"].long()
    with pytest.raises(ValueError, match="sorted distinct"):
        ExpertCodeIndex.from_state_dict(snapshot)


def test_compact_values_still_obey_configured_vocabulary_and_order():
    cfg = config(units=512)
    for values in ([[[511, 512]]], [[[511, 0]]], [[[1, 1]]]):
        with pytest.raises(ValueError, match="sorted distinct"):
            validate_codes(torch.tensor(values, dtype=torch.uint16), cfg)
    with pytest.raises(ValueError, match="sorted distinct"):
        validate_codes(torch.tensor([[[0, 1]]], dtype=torch.int32), cfg)


@pytest.mark.parametrize("legacy", [False, True])
def test_weights_only_checkpoint_roundtrip_and_legacy_migration(legacy):
    index = make_index([[[511, 512]], [[32_768, 65_535]]])
    identity = index.config.identity_sha256
    snapshot = index.state_dict()
    assert snapshot["schema"] == "qwen38_expert_index_v2"
    if legacy:
        snapshot["schema"] = "qwen38_expert_index_v1"
        for name in ("native", "unigram"):
            snapshot[name]["codes"] = snapshot[name]["codes"].long()
    payload = io.BytesIO()
    torch.save(snapshot, payload)
    payload.seek(0)
    loaded = torch.load(payload, weights_only=True)
    restored = ExpertCodeIndex.from_state_dict(loaded)
    assert restored.config.identity_sha256 == identity
    assert restored.native.codes.dtype == torch.uint16
    assert restored.native.codes.tolist() == index.native.codes.tolist()
    assert restored.state_dict()["schema"] == "qwen38_expert_index_v2"
    assert restored.native._search_cache is restored.native._rows_cache is None
    loaded["native"]["codes"].fill_(7)
    assert restored.native.codes.tolist() == index.native.codes.tolist()


def test_checkpoint_schema_enforces_storage_dtype_and_config_is_unchanged():
    index = make_index([[[511, 512]]])
    assert index.state_dict()["config"] == asdict(index.config)
    v2 = index.state_dict()
    v2["native"]["codes"] = v2["native"]["codes"].long()
    with pytest.raises(ValueError, match="storage dtype"):
        ExpertCodeIndex.from_state_dict(v2)
    v1 = index.state_dict()
    v1["schema"] = "qwen38_expert_index_v1"
    with pytest.raises(ValueError, match="storage dtype"):
        ExpertCodeIndex.from_state_dict(v1)
    malformed = index.state_dict()
    malformed["native"]["codes"] = [[[0, 1]]]
    with pytest.raises(ValueError, match="must be tensors"):
        ExpertCodeIndex.from_state_dict(malformed)


@pytest.mark.parametrize("event_dtype", [torch.int64, torch.uint16])
def test_prune_latest_event_and_rebirth_keep_compact_codes(event_dtype):
    index = make_index([[[0, 511]], [[32_768, 65_535]]])
    following = index.native.align(rows([2]), torch.tensor([0, 0, 0]), torch.tensor([2, 1, 2]),
        torch.tensor([[[0, 511]], [[0, 511]], [[512, 65_535]]], dtype=event_dtype), index.config)
    assert following.codes.dtype == torch.uint16
    assert following.row_ids.tolist() == [2]
    assert following.codes.tolist() == [[[512, 65_535]]]
    with pytest.raises(ValueError, match="lacks its frozen"):
        following.align(rows([1, 2]), torch.tensor([0]), torch.tensor([2]),
                        torch.tensor([[[0, 511]]], dtype=event_dtype), index.config)
    reborn = following.align(rows([1, 2]), torch.tensor([0]), torch.tensor([1]),
        torch.tensor([[[32_768, 65_535]]], dtype=event_dtype), index.config)
    assert reborn.codes.tolist() == [[[32_768, 65_535]], [[512, 65_535]]]
    assert reborn.codes.dtype == torch.uint16
    assert reborn._search_cache is reborn._rows_cache is None


def test_wide_vocabulary_alignment_interprets_compact_source_as_unsigned():
    cfg = config(units=65_537)
    index = make_index([[[65_535, 65_536]]], cfg)
    following = index.native.align(rows([1]), torch.tensor([0]), torch.tensor([1]),
        torch.tensor([[[32_768, 65_535]]], dtype=torch.uint16), cfg)
    assert following.codes.dtype == torch.int64
    assert following.codes.tolist() == [[[32_768, 65_535]]]


def test_clone_owns_storage_and_discards_derived_caches():
    index = make_index([[[511, 512]]])
    object.__setattr__(index.native, "_search_cache", object())
    object.__setattr__(index.native, "_rows_cache", object())
    cloned = index.clone()
    assert cloned.native.codes.data_ptr() != index.native.codes.data_ptr()
    assert cloned.native.codes.dtype == torch.uint16
    assert cloned.native._search_cache is cloned.native._rows_cache is None
    assert set(index.state_dict()["native"]) == {"owner_ids", "row_ids", "codes"}


def test_matching_rows_cache_skips_full_scan_but_detects_mutation(monkeypatch):
    index = make_index([[[511, 512]]])
    active = rows([1])
    index.native.check_rows(active)
    calls = []
    equal = torch.equal
    def counted_equal(left, right):
        calls.append(1)
        return equal(left, right)
    monkeypatch.setattr(torch, "equal", counted_equal)
    index.native.check_rows(active)
    assert not calls
    active.row_ids.add_(1)
    with pytest.raises(ValueError, match="current active row set"):
        index.native.check_rows(active)
    assert calls


def test_inference_tensors_without_versions_are_never_cached(monkeypatch):
    with torch.inference_mode():
        index = make_index([[[511, 512]]])
        active = rows([1])
        index.native.check_rows(active)
        assert index.native._rows_cache is None
        active.row_ids.add_(1)
        with pytest.raises(ValueError, match="current active row set"):
            index.native.check_rows(active)
