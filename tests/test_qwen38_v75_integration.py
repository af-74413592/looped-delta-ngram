"""Complete V7.5 counterpart through the real optional native adapter on CPU.

The tiny frozen backbone has mcore call/PLE/QK shapes, not Qwen3.8 weights or
native GPU kernels. Baseline, tokenizer, priors and caps are explicit test
fixtures. The production addon dimensions and every bound method are real.
"""
from contextlib import contextmanager
import copy
from dataclasses import replace
import gc
import json
import random

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from looped_delta_ngram.train.qwen38.adjoint import (
    DirectBackward, MultiTensorAdjointBridge, StreamingAdjointBackward,
)
from looped_delta_ngram.train.qwen38.checkpoint import (
    CheckpointBoundary, restore_checkpoint, save_checkpoint,
)
from looped_delta_ngram.train.qwen38.long_stream import (
    FrozenLongStreamPlan, LongStreamTrainingSession, trajectory_state_dict,
)
from looped_delta_ngram.train.qwen38.online import BudgetPopulation, OnlineMemory, OnlinePolicy
from looped_delta_ngram.train.qwen38.schedule import (
    QueryBlock, QueryInput, SourceInput, Trajectory, UpdatePlan, WriteBlock, run_optimizer_update,
)
from looped_delta_ngram.train.qwen38.source_features import (
    NativeAttentionContract, NativeAttentionSite, NativeAttentionSumCapture, V75SourceFeatures,
)
from looped_delta_ngram.train.qwen38.state import StateCapConfig, StateCapPolicy
from looped_delta_ngram.train.qwen38.v75 import SOURCE_PREFIX, V75Qwen38Addons, make_v75_backend
from test_qwen38_model_binding import TinyFourStreamPLE, TinyMcore, TinyOutputLayer
from test_qwen38_native_bridge import adapter_context


CAPTURE_ID, CALIBRATION_ID, FREQUENCY_ID = "a" * 64, "b" * 64, "c" * 64


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def release_full_width_cpu_graphs():
    yield
    gc.collect()


class FixtureTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert text == SOURCE_PREFIX and add_special_tokens is False
        return [3]


class FixtureTokenEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.word_embeddings = nn.Embedding(4, 2560)

    def forward(self, input_ids):
        return self.word_embeddings(input_ids)


class FixtureOutput(TinyOutputLayer):
    @property
    def weight(self):
        return self.projection.weight


class FixtureCoreAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config, self.softmax_scale = config, config.softmax_scale
        self.qkv_format, self.attn_mask_type = "sbhd", "causal"

    def forward(self, query, key, value, attention_mask, attn_mask_type,
                attention_bias=None, packed_seq_params=None):
        assert attention_bias is None and packed_seq_params is None
        q = query.permute(1, 2, 0, 3)
        k = key.permute(1, 2, 0, 3).repeat_interleave(2, dim=1)
        v = value.permute(1, 2, 0, 3).repeat_interleave(2, dim=1)
        probabilities = (q @ k.transpose(-1, -2) * self.softmax_scale).masked_fill(
            attention_mask, -torch.inf).softmax(-1)
        return (probabilities @ v).permute(2, 0, 1, 3).flatten(2)


class FixtureSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.q = nn.Linear(2560, 16, bias=False)
        self.k = nn.Linear(2560, 8, bias=False)
        self.v = nn.Linear(2560, 8, bias=False)
        self.output = nn.Linear(16, 2560, bias=False)
        self.core_attention = FixtureCoreAttention(config)

    def forward(self, hidden_states, *, attention_mask):
        time, batch, _ = hidden_states.shape
        q = F.layer_norm(self.q(hidden_states).reshape(time, batch, 4, 4), (4,))
        k = F.layer_norm(self.k(hidden_states).reshape(time, batch, 2, 4), (4,))
        # Actual fixture-normalized Q/K then deterministic fixture RoPE. Capture
        # hooks receive these outputs and never see/recompute the projections.
        angles = torch.arange(time, device=q.device, dtype=q.dtype)[:, None, None, None] * .13
        rotate = lambda x: torch.cat((-x[..., 2:], x[..., :2]), -1)
        q = q * angles.cos() + rotate(q) * angles.sin()
        k = k * angles.cos() + rotate(k) * angles.sin()
        value = self.v(hidden_states).reshape(time, batch, 2, 4)
        return self.output(self.core_attention(q, k, value, attention_mask,
            attn_mask_type="causal", attention_bias=None, packed_seq_params=None))


class GatedDeltaNet(nn.Module):
    """Only a named hybrid-layer fixture; not a claimed GDN kernel."""
    def forward(self, hidden_states, *, attention_mask):
        return hidden_states.tanh() * .01


class FixtureSplitLinear(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.full((1, 2560), 1 / 2560,
            dtype=torch.bfloat16).expand(outputs, -1), requires_grad=False)

    def forward(self, value):
        return F.linear(value, self.weight), None


class FixtureSplitNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.group_size, self.eps = 2560, 1e-6
        self.weight = nn.Parameter(torch.zeros(10240, dtype=torch.bfloat16), requires_grad=False)

    def forward(self, value):
        from delta_ngram.qwen38_precision import grouped_rms_fp32
        return grouped_rms_fp32(value, self).to(value.dtype)


class FixtureSplitPLE(TinyFourStreamPLE):
    def __init__(self, host=False):
        super().__init__(host)
        self.ple_embedding.to(dtype=torch.bfloat16)
        self.key_proj, self.value_proj = FixtureSplitLinear(10240), FixtureSplitLinear(2560)
        self.norm_key, self.norm_query, self.norm_conv = (FixtureSplitNorm() for _ in range(3))
        self.short_conv_state_len = 2
        self.conv1d = nn.Conv1d(10240, 10240, 3, groups=10240, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.conv1d.weight.fill_(.003)
        self.requires_grad_(False)

    def compute(self, hidden_states, input_ids):
        from delta_ngram.qwen38_precision import _native_body_from_projections
        base = self.ple_embedding(input_ids)
        key, _ = self.key_proj(base)
        value, _ = self.value_proj(base)
        return _native_body_from_projections(hidden_states.to(base.dtype), key, value, self).to(hidden_states.dtype)

    def _short_conv(self, value):
        return F.silu(self.conv1d(F.pad(value.transpose(1, 2), (2, 0)))).transpose(1, 2)


class FixtureLayer(nn.Module):
    def __init__(self, number, config, *, host=False):
        super().__init__()
        self.layer_number = number
        self.ple = FixtureSplitPLE(host) if number == 2 else None
        self.self_attention = GatedDeltaNet() if number == 1 else FixtureSelfAttention(config)

    def forward(self, hidden_states, **kwargs):
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, kwargs["input_ids"])
        reduced = hidden_states.reshape(*hidden_states.shape[:2], 4, 2560).mean(2)
        attention = self.self_attention(reduced, attention_mask=kwargs["attention_mask"])
        return hidden_states + .05 * attention.repeat(1, 1, 4), None


class FixtureMcore(TinyMcore):
    def __init__(self, *, host=False):
        super().__init__(host)
        self.config.num_attention_heads, self.config.num_query_groups = 4, 2
        self.config.kv_channels, self.config.softmax_scale = 4, .5
        self.config.softmax_type = "vanilla"
        self.embedding = FixtureTokenEmbedding()
        self.decoder.layers = nn.ModuleList([FixtureLayer(i, self.config, host=host) for i in (1, 2, 3)])
        self.output_layer = FixtureOutput()
        self.requires_grad_(False).eval()


def capture_contract():
    return NativeAttentionContract(tuple(NativeAttentionSite(
        f"decoder.layers.{i}.self_attention", 4, 2, 4, .5) for i in (1, 2)),
        ("decoder.layers.0.self_attention",), CAPTURE_ID)


def new_addons(*, writer_variant="compact_bypass"):
    features = V75SourceFeatures(torch.zeros(16, 16), .2, .3,
        calibration_identity_sha256=CALIBRATION_ID, capture_identity_sha256=CAPTURE_ID)
    return V75Qwen38Addons(features, vocab_size=4, accumulation="float32", writer_variant=writer_variant)


def fixture_caps(source):
    # Explicit fixture radii, not a proposed Qwen3.8 calibration.
    count = int(source.frame.write_mask.sum())
    return {"native_caps": None,
            "unigram_caps": torch.full((count,), 3., dtype=torch.float32)}


@contextmanager
def bound_stack(*, addons=None, model=None, bridge=None, host=False, policy=None):
    native = pytest.importorskip("delta_ngram.qwen38_native")
    layout = native.Qwen38PLELayout(tuple(4 * i for i in range(16)), (4,) * 16)
    if model is None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(817)
            model = FixtureMcore(host=host)
    addons = new_addons() if addons is None else addons
    capture = NativeAttentionSumCapture(model, capture_contract())
    policy = policy or OnlinePolicy(FREQUENCY_ID,
        (BudgetPopulation("shared", ("native", "unigram"), .3),), readout="v75_slots",
        state_caps=StateCapPolicy(native=StateCapConfig("native_relative", .1)))
    priors = {**{("native", row): .01 for row in range(1, 65)},
              **{("unigram", row): .01 for row in range(4)}}
    ple = model.decoder.layers[1].ple
    try:
        with adapter_context(ple, layout) as adapter:
            backend = make_v75_backend(addons, model, adapter, attention_capture=capture,
                tokenizer=FixtureTokenizer(), policy=policy, prior_probabilities=priors,
                prior_contract_sha256=FREQUENCY_ID, caps_provider=fixture_caps, bridge=bridge, expert_mode="disabled_control")
            yield model, addons, adapter, backend, capture
            assert backend.read_scope._bound.get() is None and not backend.read_scope._running
            assert adapter._read.get() is None and not model.output_layer._forward_pre_hooks
    finally:
        capture.close()
    assert not ple._forward_hooks and not ple._forward_pre_hooks
    assert not model._forward_pre_hooks


def source(backend, state, tokens):
    item = SourceInput(state.owner_name, state, WriteBlock(tuple(tokens)))
    with torch.no_grad():
        encoded = backend.source_batch((item,))
    return item, encoded


def write(backend, state, tokens):
    item, encoded = source(backend, state, tokens)
    return backend.write_batch((item,), encoded)[0], encoded[0]


def query(backend, state):
    block = QueryBlock((0, 1, 2, 0), (-100, -100, 2, 0))
    return backend.query_batch((QueryInput(state.owner_name, state, block),))[0]


def assert_tensors_equal(left, right):
    assert left.keys() == right.keys()
    for name in left:
        assert torch.equal(left[name], right[name]), name


@pytest.mark.parametrize("host", [False, True])
def test_builder_source_features_successor_head_score_and_raw_slots_are_connected(host, monkeypatch):
    with bound_stack(host=host) as (model, addons, adapter, backend, capture):
        frozen = copy.deepcopy(model.state_dict())
        assert backend.framing.prefix_ids == (3,) and backend.framing.suffix_ids == ()
        assert backend.framing.history_tokens == 0 and not backend.framing.features_include_history
        method = json.loads(json.dumps(addons.contract()))
        assert method["source_features"]["features"] == ["H", "R4", "p_forward", "p_backward"]
        assert method["writer"]["native_head_dim"] == method["writer"]["unigram_head_dim"] == 32
        assert method["native_readout"]["code_dim"] == method["unigram_readout"]["code_dim"] == 64
        assert method["schema"] == "qwen38_v75_corresponding_method_v6"
        assert backend.readout_contract["schema"] == "qwen38_v75_scoped_readout_v3"
        for bank in ("native", "unigram"):
            gate = getattr(addons, bank + "_readout")
            assert method[bank + "_readout"]["candidates"] == ["mixed", "old", "new", "null"]
            assert method[bank + "_readout"]["gamma"] == "absent"
            assert gate.b_null.item() == -1. and not hasattr(gate, "rho_a") and not hasattr(gate, "tau")
        assert method["target_hidden_widths"] == {"native": 256, "unigram": 128}
        assert method["score_hidden_widths"] == {"native": 128, "unigram": 128}
        assert addons.writer.native.config.cap_mode == "none"
        assert addons.writer.unigram.config.cap_mode == "complete_target"
        assert addons.writer.native.successor_projection.weight.shape == (256, 2561)
        assert addons.writer.unigram.successor_projection.weight.shape == (128, 2561)
        assert method["direct_target_bypass"] is True
        assert method["initialization"]["mode"] == "fresh_addons"
        assert method["initialization"]["paper2_d1_warm_start"] is False
        assert addons.writer.unigram.direct_coefficient.item() == 0.
        # Exercise a learned nonzero bypass through real source lookup, the
        # shared capped target, online EMA, score and occurrence storage.
        with torch.no_grad():
            addons.writer.unigram.direct_coefficient.fill_(.025)
        assert backend.policy.state_caps.native == StateCapConfig("native_relative", .1)
        assert backend.policy.state_caps.unigram.mode == "none"
        extras, features, event_sets, code_inputs = {"native": [], "unigram": []}, [], [], {"native": [], "unigram": []}
        handles = [addons.features.register_forward_hook(lambda module, args, out: features.append(out)),
                   addons.writer.register_forward_hook(lambda module, args, out: event_sets.append(out))]
        for name in ("native", "unigram"):
            handles.append(getattr(addons.writer, name).successor_projection.register_forward_pre_hook(
                lambda module, args, name=name: extras[name].append(args[0].detach().clone())))
            gate = getattr(addons, name + "_readout")
            original = gate.encode_events
            def record_code_inputs(*args, name=name, original=original):
                code_inputs[name].append(tuple(value.detach().clone() for value in args))
                return original(*args)
            monkeypatch.setattr(gate, "encode_events", record_code_inputs)
        state = backend.create_state("same-owner")
        try:
            for block_index, tokens in enumerate(((0, 1, 2), (0, 2, 1))):
                old = state
                state, encoded = write(backend, state, tokens)
                assert encoded.frame.input_ids.tolist() == [[3, *tokens]]
                assert encoded.frame.write_mask.tolist() == [[False, True, True, True]]
                assert model.output_layer.calls == 0
                assert encoded.v75_observation.summed_attention.shape == (1, 4, 4)
                assert not encoded.observation.hidden.requires_grad
                torch.testing.assert_close(encoded.v75_observation.summed_attention.sum(-1), torch.full((1, 4), 8.))
                current, events = features[-1], event_sets[-1]
                assert current.values.shape == (1, 4, 10240)
                assert current.values[0, 0].count_nonzero() == 0
                assert torch.equal(current.values[0, 1:, :2560], encoded.observation.hidden[0, 1:].float())
                assert current.values[0, 1:, 5120:].abs().sum() > 0
                base_observation = encoded.observation.writer_base()
                for name in ("native", "unigram"):
                    event = getattr(events, name)
                    bank = getattr(addons.writer, name)
                    rows = getattr(old.memory, name).rows
                    previous = rows.lookup(event.owner_ids, event.row_ids)
                    dense = (addons.writer.native_event_features(current, base_observation) if name == "native"
                             else addons.writer.unigram_event_features(current, base_observation))
                    token_features, batch, positions, headed = code_inputs[name][-1]
                    assert torch.equal(torch.cat((token_features[batch, positions], headed), -1), dense.detach())
                    assert dense.shape == (len(tokens) * (16 if name == "native" else 1), 10272)
                    head = (addons.writer.head_embedding(torch.arange(16).repeat(len(tokens))) if name == "native"
                            else addons.writer.unigram_head_embedding(torch.zeros(len(tokens), dtype=torch.long)))
                    assert torch.equal(dense[:, -32:], head)
                    expected = torch.zeros(len(tokens), 2561)
                    table = (model.embedding.word_embeddings.weight if block_index == 0 else model.output_layer.weight)
                    expected[:-1, :2560] = table[torch.tensor(tokens[1:])]
                    expected[:-1, -1] = 1. if block_index == 0 else 0.
                    if name == "native":
                        # Native projects both E and U per token, before the
                        # bank-count selection and sixteen-head expansion.
                        first, repeated = extras[name][-2:]
                        assert first.shape == repeated.shape == (1, 4, 2561)
                        assert first[0, 0].count_nonzero() == repeated[0, 0].count_nonzero() == 0
                        chosen = first if block_index == 0 else repeated
                        assert torch.equal(chosen[0, 1:], expected)
                        assert torch.equal(first[0, 1:-1, -1], torch.ones(len(tokens) - 1))
                        assert repeated[..., -1].count_nonzero() == 0
                        assert torch.equal(first[0, 1:-1, :-1], model.embedding.word_embeddings.weight[torch.tensor(tokens[1:])])
                        assert torch.equal(repeated[0, 1:-1, :-1], model.output_layer.weight[torch.tensor(tokens[1:])])
                    else:
                        assert torch.equal(extras[name][-1], expected)
                    assert torch.equal(previous.counts, torch.full_like(previous.counts, block_index))
                    old_complete = (event.base_rows + previous.delta).detach()
                    score_input = torch.cat((dense, old_complete, event.targets - old_complete,
                                             previous.counts.float().log1p()[:, None]), -1)
                    expected_scores = bank.score(score_input).squeeze(-1)
                    torch.testing.assert_close(event.scores, expected_scores, rtol=2e-6, atol=3e-7)
                    target_gradient = torch.autograd.grad(event.scores.sum(), event.targets, retain_graph=True)[0]
                    assert target_gradient.abs().sum() > 0
                    retrieval = getattr(state.memory, name + "_retrieval")
                    at = retrieval._positions(torch.stack((event.owner_ids, event.row_ids), 1))
                    raw = event.targets - event.base_rows
                    if name == "native":
                        raw = event.targets.double() - event.base_rows.double()
                        radii = event.base_rows.double().norm(dim=-1) * .1
                        raw = (raw * (radii / raw.norm(dim=-1)).clamp_max(1.)[:, None]).float()
                    torch.testing.assert_close(retrieval.occurrence_values[at, block_index], raw)
                    if name == "unigram":
                        # Each token occurs once per block here. The first
                        # bias-corrected EMA is exactly the capped target; the
                        # second retains the old target with weight .99/1.99.
                        weight = 1. if block_index == 0 else 1. / 1.99
                        expected_mixed = (1. - weight) * previous.delta + weight * event.targets
                        actual_mixed = state.memory.unigram.rows.lookup(event.owner_ids, event.row_ids).delta
                        torch.testing.assert_close(actual_mixed, expected_mixed)
                    if name == "native":
                        assert bool((retrieval.occurrence_values[at, block_index].double().norm(dim=-1) <= radii).all())
                    assert retrieval.occurrence_codes.shape[-1] == 64
                    torch.testing.assert_close(retrieval.occurrence_codes[at, block_index],
                        getattr(addons, name + "_readout").encode(dense), rtol=2e-5, atol=2e-7)
                    assert torch.equal(retrieval.occurrence_block_ids[at, block_index], torch.full_like(at, block_index))
                    assert ((getattr(state.memory, name).masks > 0) & (getattr(state.memory, name).masks < 1)).all()
                assert state.source_history == ()
            snapshot = {name: tensor.detach().clone() for name, tensor in state.memory.reader_payload().items()}
            result = query(backend, state)
            assert result.target_count == 2 and result.loss_sum.requires_grad
            assert model.output_layer.calls == 1
            assert_tensors_equal(snapshot, state.memory.reader_payload())
            assert not capture._active
            assert_tensors_equal(frozen, model.state_dict())
        finally:
            for handle in handles:
                handle.remove()


def test_source_reads_old_mixed_memory_ignores_slots_null_router_and_does_not_write():
    with bound_stack() as (model, addons, adapter, backend, capture):
        # This exercises nonzero learned memory; fresh two-bank values are zero.
        with torch.no_grad():
            addons.writer.native.target[-1].bias.fill_(.025)
            addons.writer.unigram.target[-1].bias.fill_(.025)
        empty = backend.create_state("owner")
        state, _ = write(backend, empty, (0, 1, 2))
        state, _ = write(backend, state, (0, 2, 1))
        snapshot = {name: value.detach().clone() for name, value in state.memory.reader_payload().items()}
        _, blank = source(backend, empty, (0, 1, 2))
        _, remembered = source(backend, state, (0, 1, 2))
        assert not torch.equal(blank[0].observation.hidden, remembered[0].observation.hidden)
        assert not torch.equal(blank[0].v75_observation.summed_attention,
                               remembered[0].v75_observation.summed_attention)
        # Poison only occurrence state; source still sees the exact same mixed
        # values. Query routing/null controls must also have no source effect.
        memory = state.memory
        poisoned = replace(memory, **{name + "_retrieval": replace(getattr(memory, name + "_retrieval"),
            occurrence_values=getattr(memory, name + "_retrieval").occurrence_values * 100.)
            for name in ("native", "unigram")})
        altered = replace(state, memory=poisoned)
        for gate in (addons.native_readout, addons.unigram_readout):
            with torch.no_grad():
                gate.b_null.fill_(100.)
        _, same = source(backend, altered, (0, 1, 2))
        assert torch.equal(same[0].observation.hidden, remembered[0].observation.hidden)
        assert torch.equal(same[0].v75_observation.summed_attention,
                           remembered[0].v75_observation.summed_attention)
        assert_tensors_equal(snapshot, state.memory.reader_payload())
        assert memory.controllers[(state.owner_id, "shared")].ledger.block_count == 2
        assert model.output_layer.calls == 0


def test_query_actual_slot_routing_mask_once_and_null_baseline_at_native_boundary():
    with bound_stack() as (model, addons, adapter, backend, capture):
        # A nonzero learned-residual fixture makes single versus double mask
        # application observable. Fresh native outputs are exactly zero now.
        with torch.no_grad():
            addons.writer.native.target[-1].bias.fill_(.025)
            addons.writer.unigram.target[-1].bias.fill_(.025)
        empty = backend.create_state("owner")
        state = empty
        state, _ = write(backend, state, (0, 1, 2))
        state, _ = write(backend, state, (0, 2, 1))
        calls = {"native": [], "unigram": []}
        handles = []
        for name in calls:
            gate = getattr(addons, name + "_readout")
            with torch.no_grad():
                gate.bias_mixed.fill_(-4.)
                gate.bias_occurrence.fill_(4.)
            handles.append(gate.register_forward_hook(
                lambda module, args, out, name=name: calls[name].append((args, out))))
        try:
            result = query(backend, state)
            assert result.loss_sum.requires_grad
            for name in calls:
                assert len(calls[name]) == 1
                args, actual = calls[name][0]
                if isinstance(actual, tuple):
                    actual = actual[0]
                values, codes, hidden, hits, available = args
                gate = getattr(addons, name + "_readout")
                weights, chosen, _ = gate.route(codes, hidden, available)
                assert bool(((chosen > 0) & (chosen < 3)).all())
                assert available.all() and hits.all()
                torch.testing.assert_close(actual, (weights[:, :3, None] * values).sum(1), rtol=0, atol=0)
                raw = getattr(state.memory, name + "_retrieval")
                bank = getattr(state.memory, name)
                token_rows = torch.tensor((0, 1, 2))
                row_ids = (token_rows[:, None] + torch.arange(16)[None] * 4 + 1).flatten() if name == "native" else token_rows
                owners = torch.full_like(row_ids, state.owner_id)
                pos = raw._positions(torch.stack((owners, row_ids), 1))
                mask = bank.read_mask(owners, row_ids)
                torch.testing.assert_close(values[:, 1:], raw.occurrence_values[pos] * mask[:, None, None])
                assert not torch.allclose(values[:, 1:], raw.occurrence_values[pos] * mask.square()[:, None, None])
                assert hidden.shape == (len(row_ids), 2560)
            # Forcing null suppresses both actual bank reads. The native T0
            # path remains identical to an empty-memory query.
            for gate in (addons.native_readout, addons.unigram_readout):
                with torch.no_grad():
                    gate.b_null.fill_(100.)
            other = query(backend, state)
            assert not torch.equal(other.loss_sum, result.loss_sum)
            for name in calls:
                actual = calls[name][-1][1]
                actual = actual[0] if isinstance(actual, tuple) else actual
                assert actual.count_nonzero() == 0
            blank = query(backend, empty)
            torch.testing.assert_close(other.loss_sum, blank.loss_sum, rtol=0, atol=0)
        finally:
            for handle in handles:
                handle.remove()


def training_plan():
    return UpdatePlan("qa", (Trajectory("retained-owner", (
        WriteBlock((0, 1, 2)), QueryBlock((0, 1, 2, 0), (-100, -100, 2, 0)),
        WriteBlock((0, 2, 1)), QueryBlock((0, 2, 1, 0), (-100, -100, 1, 0)),
        QueryBlock((0, 1, 2, 0), (-100, -100, 2, 0))), "shared-world"),))


def test_full_v75_direct_streaming_gradients_and_frozen_backbone_match(tmp_path):
    modules = {"direct": new_addons()}
    modules["streaming"] = copy.deepcopy(modules["direct"])
    reports, optimizers = {}, {}
    active_first_step = {"writer.native.target.2.weight", "writer.unigram.target.2.weight",
                         "writer.unigram.direct_coefficient"}
    # Both banks start at zero. This fixture supplies nonzero derivatives to
    # their output layers and the scalar; value-dependent hidden, budget and
    # readout gradients open after the values move. A scalar gradient is not
    # guaranteed nonzero for every possible batch.
    for step in range(2):
        for mode, addons in modules.items():
            bridge = None if mode == "direct" else MultiTensorAdjointBridge()
            backward = DirectBackward() if bridge is None else StreamingAdjointBackward(bridge, query_batch_size=1)
            if step == 0:
                optimizers[mode] = torch.optim.SGD(addons.parameters(), lr=.002)
            optimizer = optimizers[mode]
            with bound_stack(addons=addons, bridge=bridge) as (model, _, adapter, backend, capture):
                frozen = copy.deepcopy(model.state_dict())
                result = run_optimizer_update(training_plan(), backend, optimizer, backward=backward, clip_norm=10.)
                reports[mode] = result
                assert result.optimizer_step_applied and result.gradient_norm > 0
                assert result.execution.target_count == 6
                assert result.execution.write_blocks == 2 and result.execution.query_blocks == 3
                state = dict(result.execution.final_states)["retained-owner"]
                for name in ("native", "unigram"):
                    assert (getattr(state.memory, name + "_retrieval").counts == 2).all()
                if step == 0:
                    assert state.memory.native.rows.delta.count_nonzero() == 0
                    assert state.memory.native_retrieval.occurrence_values.count_nonzero() == 0
                    assert state.memory.unigram.rows.delta.count_nonzero() == 0
                    assert state.memory.unigram_retrieval.occurrence_values.count_nonzero() == 0
                else:
                    assert state.memory.native.rows.delta.count_nonzero() > 0
                for name in ("features.pool.rho_forward", "features.pool.rho_backward",
                             "writer.head_embedding.weight", "writer.unigram_head_embedding.weight",
                             "writer.native.target.0.weight", "writer.native.target.2.weight",
                             "writer.unigram.target.2.weight",
                             "writer.native.score.2.weight", "writer.unigram.score.2.weight",
                             "writer.native.successor_projection.weight", "writer.unigram.successor_projection.weight",
                             "writer.unigram.direct_coefficient",
                             "native_readout.code_projection.weight", "unigram_readout.code_projection.weight",
                             "native_readout.query_projection.weight", "unigram_readout.query_projection.weight",
                             "native_readout.b_null", "unigram_readout.b_null",
                             "native_readout.bias_mixed", "unigram_readout.bias_mixed"):
                    gradient = dict(addons.named_parameters())[name].grad
                    assert gradient is not None and torch.isfinite(gradient).all(), name
                    if step == 0 and name not in active_first_step:
                        assert gradient.count_nonzero() == 0, name
                    else:
                        assert gradient.abs().sum() > 0, name
                assert all(p.grad is None and not p.requires_grad for p in model.parameters())
                assert_tensors_equal(frozen, model.state_dict())
                if bridge is not None:
                    assert result.backward_report["query_backward_calls"] == 3
                    assert result.backward_report["history_backward_calls"] == 1
                    assert not bridge._tickets and bridge._flushed
            if mode == "streaming":
                assert result.gradient_norm == pytest.approx(reports["direct"].gradient_norm, rel=3e-5)
                torch.testing.assert_close(result.execution.loss_sum, reports["direct"].execution.loss_sum, rtol=1e-6, atol=1e-6)
                for name, parameter in addons.named_parameters():
                    other = dict(modules["direct"].named_parameters())[name]
                    if parameter.grad is None:
                        assert other.grad is None, name
                    else:
                        torch.testing.assert_close(parameter.grad, other.grad, rtol=3e-4, atol=3e-7, msg=name)
                    torch.testing.assert_close(parameter, other, rtol=1e-6, atol=1e-7, msg=name)
    # The actual tensor-only checkpoint accepts the complete builder, including
    # calibration bytes, and restores all addon state without frozen E/U tables.
    addons = modules["streaming"]
    manifest = {"fixture": "native-v75-cpu", "method": addons.contract()}
    path = save_checkpoint(tmp_path / "v75-boundary.pt", addons, optimizers["streaming"],
        boundary=CheckpointBoundary(2), manifest=manifest, data_cursor={"completed_updates": 2})
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert set(payload["module"]) == set(addons.state_dict())
    assert all(isinstance(value, torch.Tensor) for value in payload["module"].values())
    restored = new_addons()
    restored_optimizer = torch.optim.SGD(restored.parameters(), lr=.002)
    restore_checkpoint(path, restored, restored_optimizer, expected_manifest=manifest, restore_cuda_rng=False)
    assert_tensors_equal(restored.state_dict(), addons.state_dict())


def assert_tree_exact(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for name in left:
            assert_tree_exact(left[name], right[name])
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            assert_tree_exact(a, b)
    else:
        assert left == right


def test_complete_v75_long_stream_resume_across_qa_raw_cycle_keeps_detached_memory(tmp_path):
    """Cross the actual V7.5 builder with persistent TBPTT, not a mixed toy backend."""
    windows = []
    for index in range(10):
        kind = "raw" if index % 5 == 4 else "qa"
        owners = ("raw",) if kind == "raw" else ("qa0", "qa1", "qa2", "qa3")
        lanes = []
        for lane, owner in enumerate(owners):
            tokens = (0, 1, 2) if (index + lane) % 2 else (0, 2, 1)
            prompt = (*tokens, 0)
            lanes.append(Trajectory(owner, (WriteBlock(tokens),
                QueryBlock(prompt, (-100, -100, prompt[2], 0))), owner + "-world"))
        windows.append(UpdatePlan(kind, tuple(lanes)))
    plan = FrozenLongStreamPlan(tuple(windows), max_write_blocks_per_owner=1)
    with bound_stack() as (model, addons, adapter, template_backend, capture):
        frozen = copy.deepcopy(model.state_dict())
        traces = []

        def session(current):
            def factory(bridge):
                backend = make_v75_backend(current, model, adapter, attention_capture=capture,
                    tokenizer=FixtureTokenizer(), policy=template_backend.policy,
                    prior_probabilities=template_backend.priors, prior_contract_sha256=FREQUENCY_ID,
                    caps_provider=fixture_caps, bridge=bridge, expert_mode="disabled_control")
                original_source_batch = backend.source_batch

                def observed_source_batch(inputs):
                    encoded = original_source_batch(inputs)
                    for item, observed in zip(inputs, encoded):
                        state = item.state
                        controller = state.memory.controllers.get((state.owner_id, "shared"))
                        count = 0 if controller is None else controller.ledger.block_count
                        assert all(not value.requires_grad and value.grad_fn is None
                                   for value in state.memory.reader_payload().values())
                        assert not state.memory.native.scores.requires_grad
                        assert not state.memory.unigram.scores.requires_grad
                        if state.owner_name == "qa0" and count:
                            # Same bound model, source IDs, owner and frame;
                            # erase only its old numerical memory for comparison.
                            blank = replace(state, memory=OnlineMemory.empty(state.memory.policy))
                            no_memory = original_source_batch((replace(item, state=blank),))[0]
                            traces.append((count, not torch.equal(observed.observation.hidden,
                                                                no_memory.observation.hidden)))
                    return encoded

                backend.source_batch = observed_source_batch
                return backend

            return LongStreamTrainingSession(current,
                torch.optim.AdamW(current.parameters(), lr=.001, foreach=False), plan,
                policy=template_backend.policy, history_tokens=0, backend_factory=factory,
                manifest={"fixture": "v75-native-adapter-long-stream", "method": current.contract()},
                backward_mode="streaming", query_batch_size=1, clip_norm=.1, include_cuda_rng=False)

        random.seed(733)
        np.random.seed(733)
        torch.manual_seed(733)
        run = session(addons)
        summaries = []
        for _ in range(5):
            summary = run.step()
            expected = {"native_successor_projection_weight_norm": float(addons.writer.native.successor_projection.weight.detach().double().norm()),
                        "unigram_successor_projection_weight_norm": float(addons.writer.unigram.successor_projection.weight.detach().double().norm()),
                        "unigram_direct_g": float(addons.writer.unigram.direct_coefficient.detach()),
                        "native_b_null": float(addons.native_readout.b_null.detach()),
                        "unigram_b_null": float(addons.unigram_readout.b_null.detach())}
            assert summary.writer_parameter_diagnostics == expected
            assert all(type(value) is float for value in summary.writer_parameter_diagnostics.values())
            json.dumps(summary.writer_parameter_diagnostics, allow_nan=False)
            summaries.append(summary)
        assert [summary.kind for summary in summaries] == ["qa", "qa", "qa", "qa", "raw"]
        assert [summary.write_blocks for summary in summaries] == [4, 4, 4, 4, 1]
        assert all(summary.optimizer_step_applied for summary in summaries)
        assert {name: state.owner_id for name, state in run.states.items()} == {
            "qa0": 0, "qa1": 1, "qa2": 2, "qa3": 3, "raw": 4}
        path = run.save(tmp_path / "v75-long-stream-after-raw.pt")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["boundary_state"]["completed_updates"] == 5
        assert len(saved["boundary_state"]["states"]) == 5
        expected_summary = run.step()
        expected_module = copy.deepcopy(addons.state_dict())
        expected_optimizer = copy.deepcopy(run.optimizer.state_dict())
        expected_states = {name: trajectory_state_dict(state) for name, state in run.states.items()}
        expected_rng = (random.random(), float(np.random.random()), torch.rand(4))
        # The first persisted write was made before the first optimizer step,
        # when both banks were exactly zero. Later writes carry learned values.
        assert traces and traces[0] == (1, False)
        assert all(count >= 2 and read_old for count, read_old in traces[1:])
        assert any(count == 4 for count, _ in traces)

        for name, state in run.states.items():
            count = 1 if name == "raw" else 5
            assert state.source_history == ()
            for bank_name in ("native", "unigram"):
                bank = getattr(state.memory, bank_name)
                retrieval = getattr(state.memory, bank_name + "_retrieval")
                assert torch.equal(bank.rows.counts, torch.full_like(bank.rows.counts, count))
                assert retrieval.code_dim == 64 and retrieval.occurrence_values.shape[1] == 2
                assert ((bank.masks > 0) & (bank.masks <= 1)).all()
                assert not bank.scores.requires_grad and bank.scores.grad_fn is None
            controller = state.memory.controllers[(state.owner_id, "shared")]
            masks = torch.cat((state.memory.native.masks, state.memory.unigram.masks))
            assert ((masks > 0) & (masks < 1)).any()
            assert controller.ledger.block_count == count and controller.ledger.kappa == 1024.
            assert controller.last_q is not None and controller.last_q > 0
            assert all(exposures == count for exposures in controller.ledger.counts.values())
            assert all(not value.requires_grad and value.grad_fn is None
                       for value in state.memory.reader_payload().values())

        restored = session(new_addons())
        random.random()
        np.random.random()
        torch.rand(7)
        restored.restore(path)
        assert restored.completed_updates == 5
        assert restored.step() == expected_summary
        assert_tree_exact(restored.module.state_dict(), expected_module)
        assert_tree_exact(restored.optimizer.state_dict(), expected_optimizer)
        assert_tree_exact({name: trajectory_state_dict(state) for name, state in restored.states.items()}, expected_states)
        assert random.random() == expected_rng[0]
        assert float(np.random.random()) == expected_rng[1]
        assert torch.equal(torch.rand(4), expected_rng[2])
        assert_tensors_equal(model.state_dict(), frozen)
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        assert not capture._active and not adapter._read.get()
