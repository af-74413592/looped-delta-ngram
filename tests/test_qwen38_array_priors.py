"""Bounded external DF and vectorized mmap prior checks; no corpus/model run."""
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from looped_delta_ngram.train.qwen38 import array_priors as arrays
from looped_delta_ngram.train.qwen38.array_priors import (
    ArrayPriorArtifact, ArrayPriorMapping, ExternalBlockFrequencyBuilder,
)
from looped_delta_ngram.train.qwen38.backend import NativeTrainingBackend
from looped_delta_ngram.train.qwen38.priors import BlockFrequencyBuilder, FrequencyPriorArtifact
from test_qwen38_priors import (contract, observation, observe, native_prior_case,
    backend_layout, _backend_cpu_thread, _runtime_arguments, backend_write)


def count_dict(artifact):
    # Only tiny test fixtures are converted for comparison to the legacy API.
    return {(bank, int(row)): int(count) for bank in ("native", "unigram")
            for rows, counts in artifact.iter_count_chunks(bank, chunk_rows=7)
            for row, count in zip(rows, counts)}


def populated(tmp_path, *, chunk=11, merge=3, bound=None, name="artifact"):
    bound = contract() if bound is None else bound
    builder = ExternalBlockFrequencyBuilder(bound, tmp_path / "scratch", chunk_events=chunk, merge_chunk_rows=merge)
    observe(builder, [[0, 1, 1], [1, 2, 2]], buckets=[[0, 1, 1], [0, 1, 1]])
    return builder.finish(tmp_path / name), builder


@pytest.mark.parametrize("chunk,merge", [(1, 1), (3, 2), (17, 3), (1000, 1000)])
def test_external_union_df_matches_small_legacy_fixture(tmp_path, chunk, merge):
    bound = contract()
    external = ExternalBlockFrequencyBuilder(bound, tmp_path / "scratch", chunk_events=chunk, merge_chunk_rows=merge)
    legacy = BlockFrequencyBuilder(bound)
    for builder in (external, legacy):
        # Same owner does not merge different lanes into one denominator.
        observe(builder, [[3, 4, 3], [3, 4, 3]], buckets=[[2, 2, 2], [2, 2, 2]], owners=[91, 91])
        observe(builder, [[0, 1, -1], [-1, -1, -1]], real=[True, False])
        observe(builder, [[-1]], real=[True])
    with external.finish(tmp_path / "artifact") as actual:
        expected = legacy.finish()
        assert actual.block_count == expected.block_count == 4
        assert actual.statistics == expected.statistics
        assert count_dict(actual) == dict(expected.counts)
        assert actual.lookup_counts_batch("native", np.array([3, 11], dtype=np.int64)).tolist() == [2, 2]
        assert actual.priors[("unigram", 18)] == expected.priors[("unigram", 18)]
        assert actual.priors[("native", 3)] == pytest.approx(expected.priors[("native", 3)])
        assert external.diagnostics["max_buffered_events"] <= chunk
        assert external.diagnostics["max_merge_input_records"] <= 2 * merge
        assert not hasattr(external, "_counts")
        assert all(isinstance(a, np.memmap) and not a.flags.writeable for pair in actual._tables.values() for a in pair)
        assert "counts" not in actual.state_dict()
    assert not list((tmp_path / "scratch").iterdir())


def test_chunking_and_input_batching_do_not_change_artifact_identity(tmp_path):
    first = ExternalBlockFrequencyBuilder(contract(), tmp_path / "scratch", chunk_events=2, merge_chunk_rows=1)
    second = ExternalBlockFrequencyBuilder(contract(), tmp_path / "scratch", chunk_events=1000, merge_chunk_rows=1000)
    observe(first, [[0, 1, 1]])
    observe(first, [[1, 2, 2]])
    observe(second, [[0, 1, 1], [1, 2, 2]])
    with first.finish(tmp_path / "a") as a, second.finish(tmp_path / "b") as b:
        assert a.sha256 == b.sha256 and a.state_dict() == b.state_dict()


@pytest.mark.parametrize("tail,empty", [("include", "include"), ("drop", "drop")])
def test_source_masks_framing_tails_empty_and_dummy_lanes_match_contract(tmp_path, tail, empty):
    bound = contract(block_size=1, tail_policy=tail, empty_policy=empty)
    builder = ExternalBlockFrequencyBuilder(bound, tmp_path / "scratch", chunk_events=3, merge_chunk_rows=2)
    observe(builder, [[19, 0, 7, -1]], write=[[False, True, False, False]])
    observe(builder, [[-1], [-1]], real=[True, False])
    with builder.finish(tmp_path / "artifact") as artifact:
        assert artifact.lookup_counts_batch("unigram", np.array([0, 7], dtype=np.int64)).tolist() == [1, 0]
        assert artifact.statistics["written_tokens"] == 1
        assert artifact.statistics["dummy_lanes"] == 1
        assert artifact.block_count == (2 if empty == "include" else 1)


def test_invalid_later_lane_is_transactional_even_when_spill_buffer_is_full(tmp_path):
    builder = ExternalBlockFrequencyBuilder(contract(tail_policy="reject"), tmp_path / "scratch", chunk_events=19, merge_chunk_rows=3)
    observe(builder, [[1, 1, 1]])
    before, files = builder.diagnostics, sorted(p.name for p in builder._root.iterdir())
    with pytest.raises(ValueError, match="tail"):
        observe(builder, [[1, 2, 3], [1, -1, -1]])
    assert builder.diagnostics == before
    assert sorted(p.name for p in builder._root.iterdir()) == files
    with builder.finish(tmp_path / "artifact") as artifact:
        assert artifact.block_count == 1


@pytest.mark.parametrize("kind", ["native_zero", "wrong_head", "native_disagreement", "dummy_write", "padding_write", "invalid_mask"])
def test_invalid_native_observations_are_rejected_before_state_change(tmp_path, kind):
    builder = ExternalBlockFrequencyBuilder(contract(), tmp_path / "scratch", chunk_events=2, merge_chunk_rows=1)
    ids, captured = observation([[0, 1, -1]], bound=builder.contract)
    real = torch.tensor([True])
    if kind == "native_zero":
        captured.physical_rows[0, 0, 0] = 0
    elif kind == "wrong_head":
        captured.physical_rows[0, 0, 0] = 9
    elif kind == "native_disagreement":
        captured.native_ids[0, 0, 0] += 1
    elif kind == "dummy_write":
        real.zero_()
    elif kind == "padding_write":
        ids[0, 0] = 19
    else:
        captured.write_mask[0, 2] = True
    with pytest.raises(ValueError):
        builder.observe(captured, ids, contract_sha256=builder.contract.sha256, real_lanes=real)
    assert builder.diagnostics["block_count"] == 0 and builder.diagnostics["spill_runs"] == 0
    builder.close()


def test_huge_namespace_and_uint64_bank_encoding_do_not_expand_unseen_rows(tmp_path):
    size = 3_187_500_000
    bound = contract(native_capacity=16 * size, head_offsets=tuple(size * h for h in range(16)),
        head_vocab_sizes=(size,) * 16, vocab_size=(1 << 63) - 1, padding_token_id=None)
    builder = ExternalBlockFrequencyBuilder(bound, tmp_path / "scratch", chunk_events=5, merge_chunk_rows=2)
    observe(builder, [[0, (1 << 63) - 2, 0]], buckets=[[0, size - 1, 0]])
    with builder.finish(tmp_path / "artifact") as artifact:
        assert artifact.observed_addresses == 34
        banks = torch.tensor([[0, 0], [1, 1]], dtype=torch.int8)
        rows = torch.tensor([[1, bound.native_capacity], [0, (1 << 63) - 2]], dtype=torch.int64)
        assert artifact.lookup_counts_batch(banks, rows).tolist() == [[1, 1], [1, 1]]
        torch.testing.assert_close(artifact.priors.lookup_batch(banks, rows), torch.full((2, 2), .4, dtype=torch.float64))
        assert sum(item["bytes"] for table in artifact.state_dict()["arrays"].values() for item in table.values()) == 34 * 16


def test_vectorized_lookup_supports_mixed_banks_shapes_scalars_and_empty_queries(tmp_path, monkeypatch):
    artifact, _ = populated(tmp_path)
    try:
        # If the batch path accidentally falls back to scalar mapping, fail.
        monkeypatch.setattr(ArrayPriorMapping, "__getitem__", lambda *_: pytest.fail("batch cannot loop over scalar lookup"))
        banks = torch.tensor([[0, 1, 0], [1, 1, 0]], dtype=torch.int8)
        rows = torch.tensor([[1, 0, 8], [1, 18, 128]], dtype=torch.int64)
        values = artifact.priors.lookup_batch(banks, rows)
        expected = torch.tensor([[3, 2, 1], [3, 1, 1]], dtype=torch.float64) / 6
        torch.testing.assert_close(values, expected)
        assert values.device == rows.device and not values.requires_grad
        assert artifact.priors.lookup_batch("native", torch.tensor(1)).shape == ()
        assert artifact.priors.lookup_batch("native", np.empty((2, 0), dtype=np.int64)).shape == (2, 0)
        assert artifact.priors.lookup_batch(torch.empty(0, dtype=torch.int8), torch.empty(0, dtype=torch.int64)).shape == (0,)
        np.testing.assert_array_equal(artifact.lookup_counts_batch(np.array([0, 1]), np.array([1, 1], dtype=np.int64)), [2, 2])
    finally:
        artifact.close()


@pytest.mark.parametrize("banks,rows", [
    ("native", np.array([0], dtype=np.int64)), ("native", np.array([129], dtype=np.int64)),
    ("unigram", np.array([19], dtype=np.int64)), ("unigram", np.array([-1], dtype=np.int64)),
    ("unigram", np.array([20], dtype=np.int64)), ("other", np.array([1], dtype=np.int64)),
    (np.array([2]), np.array([1], dtype=np.int64)), (np.array([0, 1]), np.array([1], dtype=np.int64)),
    (True, np.array([1], dtype=np.int64)), ("native", torch.tensor([1.0])),
    ("native", np.array([1], dtype=np.uint64)), ("native", torch.empty(1, device="meta", dtype=torch.int64)),
])
def test_lookup_rejects_invalid_address_batches(tmp_path, banks, rows):
    artifact, _ = populated(tmp_path)
    with artifact, pytest.raises(ValueError):
        artifact.lookup_batch(banks, rows)


@pytest.mark.parametrize("alpha,beta", [(0., 0.), (1e308, 1e308), (1e-300, 1e308)])
def test_smoothing_matches_legacy_extreme_finite_parameters(tmp_path, alpha, beta):
    bound = contract(alpha=alpha, beta=beta)
    artifact, _ = populated(tmp_path, bound=bound)
    legacy = BlockFrequencyBuilder(bound)
    observe(legacy, [[0, 1, 1], [1, 2, 2]], buckets=[[0, 1, 1], [0, 1, 1]])
    with artifact:
        expected = legacy.finish()
        for address in (("native", 1), ("native", 128), ("unigram", 1), ("unigram", 18)):
            assert artifact.priors[address] == pytest.approx(expected.priors[address], abs=0, rel=1e-14)


def test_empty_artifact_is_lazy_and_unsmoothed_zero_denominator_is_rejected(tmp_path):
    with ExternalBlockFrequencyBuilder(contract(), tmp_path / "scratch") as builder:
        with builder.finish(tmp_path / "empty") as artifact:
            assert artifact.observed_addresses == 0 and artifact.priors[("native", 1)] == .25
            assert not any(pair[0].flags.writeable for pair in artifact._tables.values())
    with ExternalBlockFrequencyBuilder(contract(alpha=0, beta=0), tmp_path / "scratch") as builder:
        with pytest.raises(ValueError, match="zero prior denominator"):
            builder.finish(tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_roundtrip_identity_immutable_mmap_and_disabled_enumeration(tmp_path):
    artifact, builder = populated(tmp_path)
    with artifact:
        state = artifact.state_dict()
        state["statistics"]["dummy_lanes"] = 999
        assert artifact.statistics["dummy_lanes"] == 0
        assert artifact.sha256 == artifact.frequency_identity_sha256 == artifact.priors.artifact_sha256
        assert artifact.manifest_sha256 == artifact.priors.contract_sha256 == artifact.contract.sha256
        with pytest.raises(TypeError, match="enumeration"):
            dict(artifact.priors)
        with pytest.raises(ValueError):
            artifact._tables["native"][0][0] = 9
        with pytest.raises(FrozenInstanceError):
            artifact.block_count = 10
        with ArrayPriorArtifact.load(artifact.path, expected_contract=artifact.contract,
                expected_artifact_sha256=artifact.sha256) as loaded:
            assert loaded.state_dict() == artifact.state_dict()
        with pytest.raises(ValueError, match="contract identity"):
            ArrayPriorArtifact.load(artifact.path, expected_contract=replace(artifact.contract, corpus_sha256="0" * 64),
                expected_artifact_sha256=artifact.sha256)
        with pytest.raises(ValueError, match="identity"):
            ArrayPriorArtifact.load(artifact.path, expected_contract=artifact.contract, expected_artifact_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="closed"):
        artifact.lookup_batch("native", np.array([1], dtype=np.int64))
    with pytest.raises(RuntimeError):
        builder.finish(tmp_path / "second")


def resign_manifest(root):
    path = root / "manifest.json"
    state = json.loads(path.read_text())
    for table in state["arrays"].values():
        for item in table.values():
            payload = (root / item["file"]).read_bytes()
            item.update(sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload), length=len(payload) // 8)
    state.pop("payload_sha256")
    state["payload_sha256"] = arrays._digest(state)
    path.write_bytes(arrays._canonical(state))
    return state["payload_sha256"]


@pytest.mark.parametrize("kind", ["unsorted", "duplicate", "native_zero", "count_zero", "count_above_N", "missing_head", "unigram_padding"])
def test_load_validates_sorted_counts_and_head_coverage_even_after_resigning(tmp_path, kind):
    artifact, _ = populated(tmp_path)
    bound, root = artifact.contract, artifact.path
    artifact.close()
    native_rows = np.fromfile(root / "native.rows.i64", dtype="<i8")
    native_counts = np.fromfile(root / "native.df.u64", dtype="<u8")
    if kind == "unsorted":
        native_rows[:2] = native_rows[:2][::-1]
    elif kind == "duplicate":
        native_rows[1] = native_rows[0]
    elif kind == "native_zero":
        native_rows[0] = 0
    elif kind == "count_zero":
        native_counts[0] = 0
    elif kind == "count_above_N":
        native_counts[0] = 3
    elif kind == "missing_head":
        keep = native_rows > 8
        native_rows, native_counts = native_rows[keep], native_counts[keep]
    else:
        rows = np.fromfile(root / "unigram.rows.i64", dtype="<i8")
        rows[-1] = 19
        rows.tofile(root / "unigram.rows.i64")
    native_rows.tofile(root / "native.rows.i64")
    native_counts.tofile(root / "native.df.u64")
    digest = resign_manifest(root)
    with pytest.raises(ValueError):
        ArrayPriorArtifact.load(root, expected_contract=bound, expected_artifact_sha256=digest)


def test_file_tamper_duplicate_json_keys_and_path_traversal_are_rejected(tmp_path):
    artifact, _ = populated(tmp_path)
    bound, root, digest = artifact.contract, artifact.path, artifact.sha256
    artifact.close()
    path = root / "native.df.u64"
    original = path.read_bytes()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        ArrayPriorArtifact.load(root, expected_contract=bound, expected_artifact_sha256=digest)
    path.write_bytes(original)
    manifest = root / "manifest.json"
    original_manifest = manifest.read_text()
    manifest.write_text('{"block_count":99,' + original_manifest[1:])
    with pytest.raises(ValueError, match="duplicate key"):
        ArrayPriorArtifact.load(root, expected_contract=bound, expected_artifact_sha256=digest)
    state = json.loads(original_manifest)
    state["arrays"]["native"]["rows"]["file"] = "../outside"
    state.pop("payload_sha256")
    state["payload_sha256"] = arrays._digest(state)
    manifest.write_bytes(arrays._canonical(state))
    with pytest.raises(ValueError, match="filename"):
        ArrayPriorArtifact.load(root, expected_contract=bound, expected_artifact_sha256=state["payload_sha256"])


def test_manifest_is_atomic_commit_point_and_publication_never_overwrites(tmp_path, monkeypatch):
    original_link, observed = arrays.os.link, []
    def link(source, destination):
        destination = Path(destination)
        assert not (destination.parent / "manifest.json").exists()
        observed.append(destination.name)
        original_link(source, destination)
    monkeypatch.setattr(arrays.os, "link", link)
    artifact, _ = populated(tmp_path)
    with artifact:
        assert observed[-1] == "manifest.json" and len(observed) == 5
        with ExternalBlockFrequencyBuilder(contract(), tmp_path / "scratch") as other:
            with pytest.raises(FileExistsError):
                other.finish(artifact.path)


def test_failed_manifest_publication_leaves_no_loadable_partial_artifact(tmp_path, monkeypatch):
    original = arrays.os.link
    def link(source, destination):
        if Path(destination).name == "manifest.json":
            raise OSError("injected disk publication failure")
        original(source, destination)
    monkeypatch.setattr(arrays.os, "link", link)
    with pytest.raises(OSError, match="publication failure"):
        populated(tmp_path)
    assert not (tmp_path / "artifact").exists()
    assert not list((tmp_path / "scratch").iterdir())
    assert not list(tmp_path.glob(".qwen38-prior-publish-*"))


def test_destination_race_preserves_winner_and_cleans_only_private_staging(tmp_path, monkeypatch):
    original = ExternalBlockFrequencyBuilder._publish
    def race(staging, destination, metadata):
        destination.mkdir()
        (destination / "winner.txt").write_text("other writer")
        original(staging, destination, metadata)
    monkeypatch.setattr(ExternalBlockFrequencyBuilder, "_publish", staticmethod(race))
    with pytest.raises(FileExistsError):
        populated(tmp_path)
    assert (tmp_path / "artifact" / "winner.txt").read_text() == "other writer"
    assert not list((tmp_path / "scratch").iterdir())


def test_io_failure_poisoning_prevents_finishing_incomplete_corpus(tmp_path, monkeypatch):
    builder = ExternalBlockFrequencyBuilder(contract(), tmp_path / "scratch", chunk_events=2)
    monkeypatch.setattr(builder, "_spill", lambda: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        observe(builder, [[0, 1, 2]])
    assert builder.diagnostics["failed"]
    with pytest.raises(RuntimeError, match="failed"):
        builder.finish(tmp_path / "bad")
    builder.close()


def test_log_run_descriptors_and_chunk_buffers_stay_bounded_as_addresses_grow(tmp_path):
    size = 1024
    bound = contract(native_capacity=16 * size, head_offsets=tuple(size * i for i in range(16)),
        head_vocab_sizes=(size,) * 16, vocab_size=1024, padding_token_id=None)
    builder = ExternalBlockFrequencyBuilder(bound, tmp_path / "scratch", chunk_events=37, merge_chunk_rows=11)
    for index in range(48):
        tokens = [index * 3 + offset for offset in range(3)]
        observe(builder, [tokens], buckets=[tokens])
    with builder.finish(tmp_path / "artifact") as artifact:
        assert artifact.observed_addresses == 48 * 3 * 17
        info = builder.diagnostics
        assert info["max_buffered_events"] <= 37 and info["max_merge_input_records"] <= 22
        assert info["max_live_run_descriptors"] <= math.ceil(math.log2(info["spill_runs"] + 1))
        assert len((artifact.path / "manifest.json").read_bytes()) < 8192
        assert sum(item["bytes"] for table in artifact.state_dict()["arrays"].values() for item in table.values()) == 16 * artifact.observed_addresses


def test_legacy_fixture_limit_prevents_accidental_full_corpus_mapping():
    class OversizeMapping(dict):
        def __len__(self):
            return 100_001
        def items(self):
            pytest.fail("oversized legacy mapping must be rejected before copy")
    bound = contract()
    with pytest.raises(ValueError, match="fixture prior limit"):
        FrequencyPriorArtifact(bound, 0, OversizeMapping(), dict.fromkeys(arrays._STAT_KEYS, 0))
    builder = BlockFrequencyBuilder(bound)
    builder._max_fixture_addresses = 2
    with pytest.raises(ValueError, match="ExternalBlockFrequencyBuilder"):
        observe(builder, [[1, 1, 1]])
    assert builder.finish().block_count == 0


def test_native_backend_preserves_mmap_mapping_and_full_artifact_binding(native_prior_case, tmp_path, monkeypatch):
    model, adapter, _, framing, legacy, encoded = native_prior_case
    builder = ExternalBlockFrequencyBuilder(legacy.contract, tmp_path / "scratch", chunk_events=7, merge_chunk_rows=3)
    builder.observe(encoded.observation.writer_base(), encoded.observation.input_ids,
        contract_sha256=legacy.contract.sha256, real_lanes=torch.tensor([True]))
    with builder.finish(tmp_path / "native") as artifact:
        priors = artifact.priors
        queries = []
        lookup = ArrayPriorMapping.lookup_batch
        def batch(self, banks, rows):
            queries.append(rows.numel())
            return lookup(self, banks, rows)
        monkeypatch.setattr(ArrayPriorMapping, "lookup_batch", batch)
        monkeypatch.setattr(ArrayPriorMapping, "__getitem__", lambda *_: pytest.fail("native online path must use batch lookup"))
        backend = NativeTrainingBackend(**_runtime_arguments(model, adapter, framing, artifact, prior_probabilities=priors))
        assert backend.priors is priors and isinstance(priors, ArrayPriorMapping)
        # Native physical collisions are counted once per head, not per token.
        assert count_dict(artifact) == dict(legacy.counts)
        state, _ = backend_write(backend, backend.create_state("mmap-prior"), (0, 4))
        state, _ = backend_write(backend, state, (2,))
        assert state.memory.controllers[(0, "shared")].ledger.block_count == 2
        from looped_delta_ngram.train.qwen38.long_stream import trajectory_state_dict, restore_trajectory_state
        restored = restore_trajectory_state(trajectory_state_dict(state), policy=backend.policy,
            history_tokens=framing.history_tokens)
        torch.testing.assert_close(restored.memory.native.priors, state.memory.native.priors, rtol=0, atol=0)
        torch.testing.assert_close(restored.memory.unigram.priors, state.memory.unigram.priors, rtol=0, atol=0)
        resumed = NativeTrainingBackend(**_runtime_arguments(model, adapter, framing, artifact,
            prior_probabilities=priors, writer=backend.writer))
        resumed.set_initial_states({restored.owner_name: restored})
        before = sum(queries)
        state, _ = backend_write(resumed, resumed.create_state(restored.owner_name), (2,))
        assert sum(queries) == before  # Restored existing rows use their cached p0.
        assert state.memory.controllers[(0, "shared")].ledger.block_count == 3
        with pytest.raises(ValueError, match="complete prior artifact"):
            bad = _runtime_arguments(model, adapter, framing, artifact)
            bad["prior_contract_sha256"] = artifact.contract.sha256
            bad["policy"] = replace(bad["policy"], frequency_contract_sha256=artifact.contract.sha256)
            NativeTrainingBackend(**bad)


def test_external_build_and_load_validation_do_not_mmap_whole_scratch_runs(tmp_path, monkeypatch):
    original, mapped = arrays._readonly_array, []
    def readonly(path, dtype, length):
        mapped.append(Path(path).name)
        assert not Path(path).name.startswith("run-")
        return original(path, dtype, length)
    monkeypatch.setattr(arrays, "_readonly_array", readonly)
    artifact, _ = populated(tmp_path, chunk=2, merge=1)
    with artifact:
        assert set(mapped) == {"native.rows.i64", "native.df.u64", "unigram.rows.i64", "unigram.df.u64"}


def test_count_iterator_rechecks_artifact_lifetime_after_every_yield(tmp_path):
    artifact, _ = populated(tmp_path)
    chunks = artifact.iter_count_chunks("native", chunk_rows=1)
    rows, counts = next(chunks)
    artifact.close()
    assert rows.tolist() == [1] and counts.tolist() == [2]  # Returned copies survive close.
    with pytest.raises(RuntimeError, match="artifact is closed"):
        next(chunks)
