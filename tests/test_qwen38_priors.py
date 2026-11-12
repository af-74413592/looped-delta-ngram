"""CPU recorded-address fixtures, not a real model/corpus frequency pass."""
from dataclasses import FrozenInstanceError, replace
import json
import os

import pytest
import torch

from looped_delta_ngram.train.qwen38.native_capture import NativeBaseObservation
from looped_delta_ngram.train.qwen38.online import BudgetPopulation, OnlineMemory, OnlinePolicy
from looped_delta_ngram.train.qwen38.priors import (
    BlockFrequencyBuilder, FrequencyPriorArtifact, PriorContract, SparsePriorMapping,
)
from looped_delta_ngram.train.qwen38.writer import (
    BankWriterConfig, SourceContextFeatures, TwoBankWriter,
)
from looped_delta_ngram.train.qwen38.backend import NativeTrainingBackend, SourceFraming
from looped_delta_ngram.train.qwen38.schedule import SourceInput, WriteBlock
from test_qwen38_backend import (
    TinyBinding, adapter_context, backend_arguments, layout as backend_layout,
    one_cpu_thread as _backend_cpu_thread, write as backend_write,
)


def contract(**changes):
    args = dict(model_sha256="a" * 64, tokenizer_sha256="b" * 64, corpus_sha256="c" * 64,
                framing_sha256="d" * 64, address_layout_sha256="e" * 64,
                write_mask_sha256="f" * 64, block_size=3, tail_policy="include",
                empty_policy="include", native_capacity=128,
                head_offsets=tuple(8 * head for head in range(16)),
                head_vocab_sizes=(8,) * 16, vocab_size=20, padding_token_id=19,
                alpha=1.0, beta=3.0)
    args.update(changes)
    return PriorContract(**args)


def observation(tokens, *, buckets=None, write=None, owners=None, bound=None):
    """Supply already observed bucket IDs: distinct tokens may share a bucket.

    There is intentionally no hash function. The fixture's native global IDs
    use the same head-offset/+1 physical namespace as the native collector.
    """
    bound = contract() if bound is None else bound
    tokens = torch.tensor(tokens, dtype=torch.int64)
    batch, length = tokens.shape
    valid = tokens >= 0
    write = valid.clone() if write is None else torch.tensor(write, dtype=torch.bool)
    local = torch.zeros_like(tokens) if buckets is None else torch.tensor(buckets, dtype=torch.int64)
    if local.ndim == 2:
        local = local[..., None].expand(batch, length, 16)
    native = local + torch.tensor(bound.head_offsets)[None, None]
    physical = torch.where(valid[..., None], native + 1, 0)
    owners = torch.arange(batch) if owners is None else torch.tensor(owners, dtype=torch.int64)
    base = torch.zeros(batch, length, 16, 160)
    captured = NativeBaseObservation(base, native, physical, owners, valid, write,
                                     torch.bfloat16, "recorded-native-fixture", "evidence")
    return tokens, captured


def observe(builder, tokens, *, real=None, **kwargs):
    ids, captured = observation(tokens, bound=builder.contract, **kwargs)
    lanes = torch.ones(len(tokens), dtype=torch.bool) if real is None else torch.tensor(real, dtype=torch.bool)
    return builder.observe(captured, ids, contract_sha256=builder.contract.sha256, real_lanes=lanes)


def populated(**changes):
    builder = BlockFrequencyBuilder(contract(**changes))
    observe(builder, [[0, 1, 1], [1, 2, 2]], buckets=[[0, 1, 1], [0, 1, 1]])
    return builder.finish()


def test_physical_bucket_collision_union_and_head_isolation():
    builder = BlockFrequencyBuilder(contract())
    # Tokens 3 and 4 collide physically, while the same local row in each head
    # remains a different global physical bucket. Repeat hits count only once.
    observe(builder, [[3, 4, 3]], buckets=[[2, 2, 2]], owners=[91])
    artifact = builder.finish()
    assert artifact.block_count == 1
    assert len(artifact.counts) == 18
    assert artifact.counts[("unigram", 3)] == artifact.counts[("unigram", 4)] == 1
    for head in range(16):
        assert artifact.counts[("native", head * 8 + 3)] == 1
    assert ("native", 0) not in artifact.counts
    assert artifact.statistics["written_tokens"] == 3
    assert artifact.priors[("native", 3)] == 2 / 5


def test_each_lane_is_an_independent_denominator_even_with_same_owner():
    builder = BlockFrequencyBuilder(contract())
    observe(builder, [[0, 1, 2], [0, 1, 2]], owners=[7, 7])
    artifact = builder.finish()
    assert artifact.block_count == 2
    assert artifact.counts[("native", 1)] == 2
    assert artifact.counts[("unigram", 0)] == 2
    assert artifact.priors[("native", 1)] == 3 / 6


def test_framing_read_only_and_padding_positions_do_not_enter_df_or_block_length():
    builder = BlockFrequencyBuilder(contract(block_size=1))
    observe(builder, [[19, 0, 7, -1]], buckets=[[3, 0, 2, 0]],
            write=[[False, True, False, False]])
    artifact = builder.finish()
    assert artifact.statistics["included_full_blocks"] == 1
    assert artifact.statistics["written_tokens"] == 1
    assert artifact.counts[("unigram", 0)] == 1
    assert ("unigram", 7) not in artifact.counts and ("unigram", 19) not in artifact.counts
    assert ("native", 3) not in artifact.counts and ("native", 4) not in artifact.counts
    # Native global ID 0 is legal and observed as physical row 1.
    assert artifact.counts[("native", 1)] == 1


@pytest.mark.parametrize("policy,expected", [("include", 1), ("drop", 0), ("reject", None)])
def test_tail_policy_is_explicit_and_counts_actual_tail_block_once(policy, expected):
    builder = BlockFrequencyBuilder(contract(tail_policy=policy))
    if expected is None:
        before = builder.finish().sha256
        with pytest.raises(ValueError, match="tail"):
            observe(builder, [[1, 2]])
        assert builder.finish().sha256 == before
    else:
        assert observe(builder, [[1, 2]]) == expected
        artifact = builder.finish()
        assert artifact.block_count == expected
        assert artifact.statistics["included_tail_blocks"] == expected
        assert artifact.statistics["skipped_tail_blocks"] == 1 - expected
        assert artifact.statistics["written_tokens"] == 2 * expected
        assert artifact.priors[("native", 1)] == (expected + 1) / (expected + 4)


@pytest.mark.parametrize("policy,expected", [("include", 1), ("drop", 0), ("reject", None)])
def test_real_empty_blocks_and_dummy_lanes_are_distinct(policy, expected):
    builder = BlockFrequencyBuilder(contract(empty_policy=policy))
    if expected is None:
        with pytest.raises(ValueError, match="empty"):
            observe(builder, [[-1], [-1]], real=[True, False])
        assert builder.finish().statistics["dummy_lanes"] == 0  # transaction not committed
    else:
        observe(builder, [[-1], [-1]], real=[True, False])
        artifact = builder.finish()
        assert artifact.block_count == expected and not artifact.counts
        assert artifact.statistics["dummy_lanes"] == 1
        assert artifact.statistics["included_empty_blocks"] == expected
        assert artifact.statistics["skipped_empty_blocks"] == 1 - expected
        assert artifact.priors[("native", 1)] == 1 / (expected + 4)


def test_invalid_later_lane_cannot_partially_commit_earlier_full_block():
    builder = BlockFrequencyBuilder(contract(tail_policy="reject"))
    observe(builder, [[1, 1, 1]])
    before = builder.finish().state_dict()
    with pytest.raises(ValueError, match="tail"):
        observe(builder, [[0, 1, 2], [0, 1, -1]])
    assert builder.finish().state_dict() == before


def test_explicit_smoothing_and_unseen_rows_cover_huge_namespace_lazily():
    size = 3_187_500_000
    bound = contract(native_capacity=size * 16, head_offsets=tuple(size * h for h in range(16)),
                     head_vocab_sizes=(size,) * 16, alpha=2.0, beta=6.0)
    builder = BlockFrequencyBuilder(bound)
    observe(builder, [[0, 0, 1]])
    artifact = builder.finish()
    priors = artifact.priors
    assert isinstance(priors, SparsePriorMapping)
    assert len(priors) == 51_000_000_000 + 19
    assert len(artifact.counts) == 18
    assert priors[("native", 1)] == 3 / 9
    assert priors[("native", bound.native_capacity)] == 2 / 9
    assert priors[("unigram", 18)] == 2 / 9
    assert priors.artifact_sha256 == artifact.frequency_identity_sha256 == artifact.sha256
    assert priors.contract_sha256 == artifact.manifest_sha256 == bound.sha256
    with pytest.raises(TypeError, match="enumeration"):
        iter(priors)
    with pytest.raises(TypeError, match="enumeration"):
        dict(priors)


def test_smoothing_is_numerically_valid_for_very_large_finite_alpha_beta():
    artifact = populated(alpha=1e308, beta=1e308)
    assert artifact.priors[("native", 1)] == 0.5
    assert artifact.priors[("unigram", 18)] == 0.5


def test_unsmoothed_requires_nonempty_denominator_but_allows_zero_unseen_prior():
    builder = BlockFrequencyBuilder(contract(alpha=0, beta=0))
    with pytest.raises(ValueError, match="zero prior denominator"):
        builder.finish()
    observe(builder, [[0, 0, 0]])
    assert builder.finish().priors[("native", 1)] == 1.0
    assert builder.finish().priors[("native", 2)] == 0.0


@pytest.mark.parametrize("address", [("native", 0), ("native", 129), ("unigram", -1),
                                      ("unigram", 20), ("unigram", 19), ("native", True),
                                      ("unknown", 1), ("native", 1.0)])
def test_lookup_rejects_padding_and_out_of_range_addresses(address):
    with pytest.raises(KeyError):
        populated().priors[address]


def test_token_zero_remains_legal_under_mask_only_padding_contract():
    builder = BlockFrequencyBuilder(contract(padding_token_id=None))
    observe(builder, [[0, 19, 0]])
    artifact = builder.finish()
    assert artifact.counts[("unigram", 0)] == artifact.counts[("unigram", 19)] == 1
    assert len(artifact.priors) == 128 + 20


@pytest.mark.parametrize("change", ["native_zero", "native_capacity", "wrong_head", "native_disagreement",
                                    "padding_row", "invalid_token", "padding_write", "invalid_write",
                                    "dummy_write", "negative_owner", "wrong_dtype", "too_long", "wrong_contract"])
def test_invalid_observations_leave_builder_unchanged(change):
    bound = contract()
    builder = BlockFrequencyBuilder(bound)
    observe(builder, [[1, 1, 1]])
    before = builder.finish().state_dict()
    ids, captured = observation([[0, 1, -1]], bound=bound)
    real = torch.tensor([True])
    identity = bound.sha256
    if change == "native_zero":
        captured.physical_rows[0, 0, 0] = 0
    elif change == "native_capacity":
        captured.physical_rows[0, 0, 15] = 129
    elif change == "wrong_head":
        captured.physical_rows[0, 0, 0] = 9
    elif change == "native_disagreement":
        captured.native_ids[0, 0, 0] += 1
    elif change == "padding_row":
        captured.physical_rows[0, 2, 0] = 1
    elif change == "invalid_token":
        ids[0, 0] = 20
    elif change == "padding_write":
        ids[0, 0] = 19
    elif change == "invalid_write":
        captured.write_mask[0, 2] = True
    elif change == "dummy_write":
        real.zero_()
    elif change == "negative_owner":
        captured.owner_ids[0] = -1
    elif change == "wrong_dtype":
        ids = ids.int()
    elif change == "too_long":
        ids, captured = observation([[0, 1, 2, 3]], bound=bound)
    else:
        identity = "0" * 64
    with pytest.raises(ValueError):
        builder.observe(captured, ids, contract_sha256=identity, real_lanes=real)
    assert builder.finish().state_dict() == before


@pytest.mark.parametrize("changes", [{"alpha": None}, {"alpha": True}, {"alpha": float("inf")},
                                      {"beta": -1}, {"beta": float("nan")}, {"block_size": 0},
                                      {"native_capacity": 127}, {"head_offsets": (0,) * 16},
                                      {"head_vocab_sizes": (8,) * 15}, {"padding_token_id": 20},
                                      {"tail_policy": "implicit"}, {"empty_policy": "implicit"},
                                      {"model_sha256": "not-a-hash"}])
def test_contract_rejects_implicit_or_invalid_semantics(changes):
    with pytest.raises(ValueError):
        contract(**changes)


def test_frozen_artifact_is_independent_of_builder_tensors_and_state_dict():
    builder = BlockFrequencyBuilder(contract())
    ids, captured = observation([[0, 1, 2]])
    builder.observe(captured, ids, contract_sha256=builder.contract.sha256, real_lanes=torch.tensor([True]))
    artifact = builder.finish()
    original = artifact.state_dict()
    ids.fill_(18)
    captured.physical_rows.fill_(0)
    observe(builder, [[4, 5, 6]])
    state = artifact.state_dict()
    state["contract"]["head_offsets"][0] = 100
    state["counts"][0]["count"] = 50
    assert artifact.state_dict() == original
    with pytest.raises(TypeError):
        artifact.counts[("native", 1)] = 9
    with pytest.raises(TypeError):
        artifact.statistics["written_tokens"] = 9
    with pytest.raises(FrozenInstanceError):
        artifact.contract.alpha = 9
    with pytest.raises(FrozenInstanceError):
        artifact.priors.artifact = builder.finish()


def test_atomic_round_trip_binds_external_contract_and_content_identity(tmp_path):
    artifact = populated()
    path = artifact.save(tmp_path / "priors.json")
    loaded = FrequencyPriorArtifact.load(path, expected_contract=artifact.contract,
                                         expected_artifact_sha256=artifact.sha256)
    assert loaded.state_dict() == artifact.state_dict()
    assert loaded.priors[("unigram", 18)] == artifact.priors[("unigram", 18)]
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        artifact.save(path)
    assert path.read_bytes() == original and not list(tmp_path.glob(".prior-*"))
    with pytest.raises(ValueError, match="contract identity"):
        FrequencyPriorArtifact.load(path, expected_contract=replace(artifact.contract, corpus_sha256="0" * 64),
                                    expected_artifact_sha256=artifact.sha256)
    with pytest.raises(ValueError, match="identity"):
        FrequencyPriorArtifact.load(path, expected_contract=artifact.contract, expected_artifact_sha256="0" * 64)


@pytest.mark.parametrize("change", ["checksum", "valid_count", "denominator", "count_exceeds_N",
                                    "missing_head", "native_zero", "duplicate", "statistics", "unknown_field"])
def test_loaded_artifact_checks_counts_denominator_schema_and_checksum(change):
    artifact = populated()
    state = artifact.state_dict()
    if change == "checksum":
        state["payload_sha256"] = "0" * 64
    elif change == "valid_count":
        state["counts"][0]["count"] = 1  # structurally feasible, but different bytes
    elif change == "denominator":
        state["block_count"] = 1
    elif change == "count_exceeds_N":
        state["counts"][0]["count"] = 3
    elif change == "missing_head":
        state["counts"] = [record for record in state["counts"]
                           if record["bank"] != "native" or record["row"] > 8]
    elif change == "native_zero":
        state["counts"][0]["row"] = 0
    elif change == "duplicate":
        state["counts"].append(state["counts"][0].copy())
    elif change == "statistics":
        state["statistics"]["dummy_lanes"] += 1
    else:
        state["extra"] = True
    with pytest.raises(ValueError):
        FrequencyPriorArtifact.from_state_dict(state, expected_contract=artifact.contract,
                                               expected_artifact_sha256=artifact.sha256)


def test_load_rejects_duplicate_json_keys(tmp_path):
    artifact = populated()
    path = tmp_path / "priors.json"
    encoded = json.dumps(artifact.state_dict())
    path.write_text('{"block_count": 99,' + encoded[1:], encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        FrequencyPriorArtifact.load(path, expected_contract=artifact.contract, expected_artifact_sha256=artifact.sha256)


def test_atomic_publication_race_does_not_overwrite_winner(tmp_path, monkeypatch):
    import looped_delta_ngram.train.qwen38.priors as priors_module

    artifact = populated()
    path = tmp_path / "priors.json"
    original_link = os.link

    def racing_link(source, destination):
        destination.write_bytes(b"other-writer")
        original_link(source, destination)

    monkeypatch.setattr(priors_module.os, "link", racing_link)
    with pytest.raises(FileExistsError):
        artifact.save(path)
    assert path.read_bytes() == b"other-writer" and not list(tmp_path.glob(".prior-*"))


def test_different_counts_under_one_contract_have_different_online_identities():
    first = BlockFrequencyBuilder(contract())
    second = BlockFrequencyBuilder(contract())
    observe(first, [[1, 1, 1]])
    observe(second, [[2, 2, 2]])
    a, b = first.finish(), second.finish()
    assert a.contract.sha256 == b.contract.sha256
    assert a.sha256 != b.sha256


def test_same_observation_mask_drives_offline_df_writer_and_online_budget():
    torch.manual_seed(8)
    bound = contract(block_size=1)
    builder = BlockFrequencyBuilder(bound)
    ids, captured = observation([[0, 7, -1]], write=[[True, False, False]], bound=bound)
    builder.observe(captured, ids, contract_sha256=bound.sha256, real_lanes=torch.tensor([True]))
    artifact = builder.finish()
    policy = OnlinePolicy(artifact.sha256, (BudgetPopulation("all", ("native", "unigram"), 100.0),))
    state = OnlineMemory.empty(policy)
    features = SourceContextFeatures(input_dim=4, right_window=1)
    config = BankWriterConfig(hidden_dim=4, score_hidden_dim=4, target_output_std=.03,
                              score_output_std=.02, score_output_bias=.1, cap_mode="none")
    writer = TwoBankWriter(feature_dim=features.feature_dim, native_head_dim=2, vocab_size=20,
                           native=config, unigram=config)
    encoded = features(torch.randn(1, 3, 4), captured.write_mask)
    events = writer(encoded, captured, ids, state.memory, owner_ids=captured.owner_ids)
    actual_addresses = {("native", row) for row in events.native.row_ids.tolist()}
    actual_addresses.update(("unigram", row) for row in events.unigram.row_ids.tolist())
    assert actual_addresses == set(artifact.counts)
    result = state.apply_block(events, block_indices={0: 0}, prior_probabilities=artifact.priors,
                               prior_contract_sha256=artifact.sha256)
    state = result.state
    assert len(state.native.rows) == 16 and state.unigram.rows.row_ids.tolist() == [0]
    assert all(value == 1 for value in state.controllers[(0, "all")].ledger.counts.values())
    # A later source token exposes completely unseen native and unigram rows.
    # The fixed sparse artifact resolves every candidate, without enumeration.
    ids, captured = observation([[2]], buckets=[[1]], bound=bound)
    encoded = features(torch.randn(1, 1, 4), captured.write_mask)
    events = writer(encoded, captured, ids, state.memory, owner_ids=captured.owner_ids)
    result = state.apply_block(events, block_indices={0: 1}, prior_probabilities=artifact.priors,
                               prior_contract_sha256=artifact.sha256)
    assert result.state.controllers[(0, "all")].ledger.block_count == 2
    assert artifact.priors[("native", 2)] == artifact.priors[("unigram", 2)] == 1 / 5
    assert set(result.state.unigram.rows.row_ids.tolist()) == {0, 2}
    assert artifact.block_count == 1


def _runtime_contract(layout, framing, **changes):
    return contract(native_capacity=layout.row_capacity, head_offsets=layout.head_offsets,
                    head_vocab_sizes=layout.head_vocab_sizes, vocab_size=8, padding_token_id=None,
                    block_size=128, framing_sha256=framing.sha256,
                    write_mask_sha256=framing.write_mask_sha256, **changes)


def _capture_runtime_prior(model, adapter, bound, framing, tokens):
    # Use the actual optional native adapter/collector through an ordinary
    # reference backend before binding the final immutable prior artifact.
    reference = NativeTrainingBackend(**backend_arguments(model, adapter, framing=framing))
    state = reference.create_state("offline-corpus-fixture")
    source = SourceInput(state.owner_name, state, WriteBlock(tuple(tokens)))
    with torch.no_grad():
        encoded = reference.source_batch((source,))[0]
    builder = BlockFrequencyBuilder(bound)
    builder.observe(encoded.observation.writer_base(), encoded.observation.input_ids,
                    contract_sha256=bound.sha256, real_lanes=torch.tensor([True]))
    return builder.finish(), encoded


def _runtime_arguments(model, adapter, framing, artifact, **overrides):
    arguments = backend_arguments(model, adapter, framing=framing,
        policy=OnlinePolicy(artifact.sha256, (BudgetPopulation("shared", ("native", "unigram"), 100.),)),
        prior_probabilities=artifact.priors, prior_contract_sha256=artifact.sha256)
    arguments.update(overrides)
    return arguments


@pytest.fixture
def native_prior_case(backend_layout):
    torch.manual_seed(39)
    model = TinyBinding()
    framing = SourceFraming((6,), (7,), 2, True)
    bound = _runtime_contract(backend_layout, framing)
    with adapter_context(model.ple, backend_layout) as adapter:
        artifact, encoded = _capture_runtime_prior(model, adapter, bound, framing, (0, 4, 0))
        yield model, adapter, backend_layout, framing, artifact, encoded


def test_actual_native_backend_retains_lazy_mapping_and_uses_unseen_prior(native_prior_case):
    model, adapter, _, framing, artifact, encoded = native_prior_case
    # In the real adapter boundary fixture, distinct token IDs 0 and 4 collide
    # in every native head. Templates 6 and 7 are excluded by native framing.
    assert artifact.block_count == 1 and artifact.statistics["included_tail_blocks"] == 1
    assert len(artifact.counts) == 18
    assert artifact.counts[("unigram", 0)] == artifact.counts[("unigram", 4)] == 1
    assert encoded.observation.base.write_mask.tolist() == [[False, True, True, True, False]]
    assert not encoded.observation.base.physical_rows[:, [0, 4]].any()
    assert all(artifact.counts[("native", 4 * head + 1)] == 1 for head in range(16))
    priors = artifact.priors
    backend = NativeTrainingBackend(**_runtime_arguments(model, adapter, framing, artifact,
                                                        prior_probabilities=priors))
    assert backend.priors is priors  # dict(mapping) would fail on construction.
    state, first = backend_write(backend, backend.create_state("online-fixture"), (0, 4))
    next_state, second = backend_write(backend, state, (2,))
    assert second.frame.input_ids.tolist() == [[6, 0, 4, 2, 7]]
    assert second.frame.write_mask.tolist() == [[False, False, False, True, False]]
    assert backend.priors[("native", 3)] == backend.priors[("unigram", 2)] == 1 / 5
    ledger = next_state.memory.controllers[(0, "shared")].ledger
    assert ledger.block_count == 2
    assert all(ledger.counts[("native", 4 * head + 1)] == 1 for head in range(16))
    assert all(ledger.counts[("native", 4 * head + 3)] == 1 for head in range(16))
    assert set(next_state.memory.unigram.rows.row_ids.tolist()) == {0, 2, 4}
    assert ledger.contract_sha256 == artifact.sha256
    assert artifact.block_count == 1  # Online updates never rewrite the corpus artifact.
    assert adapter._read.get() is None and not model.head._forward_pre_hooks


@pytest.mark.parametrize("mismatch", ["artifact_hash", "policy_hash", "layout", "vocabulary",
                                      "framing", "write_mask", "block_size"])
def test_actual_native_backend_rejects_prior_identity_layout_and_framing_mismatch(native_prior_case, mismatch):
    model, adapter, _, framing, artifact, _ = native_prior_case
    overrides = {}
    changed = artifact.contract
    if mismatch == "artifact_hash":
        overrides = {"prior_contract_sha256": "0" * 64,
                     "policy": OnlinePolicy("0" * 64, (BudgetPopulation("shared", ("native", "unigram"), 100.),))}
    elif mismatch == "policy_hash":
        overrides = {"policy": OnlinePolicy("0" * 64, (BudgetPopulation("shared", ("native", "unigram"), 100.),))}
    elif mismatch == "layout":
        changed = replace(changed, native_capacity=128, head_offsets=tuple(8 * head for head in range(16)),
                          head_vocab_sizes=(8,) * 16)
    elif mismatch == "vocabulary":
        changed = replace(changed, vocab_size=9)
    elif mismatch == "framing":
        changed = replace(changed, framing_sha256="0" * 64)
    elif mismatch == "write_mask":
        changed = replace(changed, write_mask_sha256="0" * 64)
    else:
        changed = replace(changed, block_size=127)
    if changed is not artifact.contract:
        artifact = BlockFrequencyBuilder(changed).finish()
    before_calls = len(model.source_calls)
    with pytest.raises(ValueError):
        NativeTrainingBackend(**_runtime_arguments(model, adapter, framing, artifact, **overrides))
    assert len(model.source_calls) == before_calls and adapter._read.get() is None


def test_actual_native_backend_rejects_drop_tail_policy(native_prior_case):
    model, adapter, layout, framing, _, _ = native_prior_case
    bound = _runtime_contract(layout, framing, tail_policy="drop")
    artifact, _ = _capture_runtime_prior(model, adapter, bound, framing, (0, 4, 0))
    assert artifact.block_count == 0 and artifact.statistics["skipped_tail_blocks"] == 1
    with pytest.raises(ValueError, match="tail_policy=drop"):
        NativeTrainingBackend(**_runtime_arguments(model, adapter, framing, artifact))


def test_actual_native_backend_rejects_partial_writes_for_reject_tail_policy(native_prior_case):
    model, adapter, layout, framing, _, _ = native_prior_case
    bound = _runtime_contract(layout, framing, tail_policy="reject")
    artifact, _ = _capture_runtime_prior(model, adapter, bound, framing, (0, 4) * 64)
    assert artifact.block_count == 1 and artifact.statistics["included_full_blocks"] == 1
    backend = NativeTrainingBackend(**_runtime_arguments(model, adapter, framing, artifact))
    state = backend.create_state("full-only")
    before_calls = len(model.source_calls)
    with pytest.raises(ValueError, match="partial source blocks"):
        backend_write(backend, state, (0, 4))
    assert not state.memory.controllers and len(model.source_calls) == before_calls
    state, encoded = backend_write(backend, state, (0, 4) * 64)
    assert int(encoded.frame.write_mask.sum()) == 128
    assert state.memory.controllers[(0, "shared")].ledger.block_count == 1
    assert adapter._read.get() is None and not model.head._forward_pre_hooks
