"""Shared h1 mapping, causal capture and incremental-query equivalence."""
from copy import deepcopy

import pytest
import torch

from bucket_delta.config import MemoryConfig
from bucket_delta.modules import DeltaReader
from bucket_delta.numerics import unit_normalize
from test_runner_audit import tiny_runner


def config():
    return MemoryConfig(hidden_size=16, writer_width=8, head_dim=3,
        heads=2, value_dim=8, key_dim=5, cap_max=32., cap_frequency_scale=.32)


def hidden(count, *, seed=80, dtype=torch.float32):
    return torch.randn(count, 16, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def test_shared_direction_formula_and_initial_volume_and_mix_gates():
    reader = DeltaReader(config()).double()
    assert reader.W1.bias is None and reader.W2.bias is None
    assert not hasattr(reader, "Pa") and not hasattr(reader, "pool")
    assert reader.gate.bias.count_nonzero() == 0
    assert 0 < reader.gate.weight.std() < .003
    values = hidden(8, dtype=torch.float64)
    u = reader.W1(unit_normalize(values))
    w = reader.short_conv.weight
    v = [w.sum(-1) * u[0]]
    for t in range(1, len(u)):
        v.append(sum(w[:,k-1] * u[t-k] for k in range(1, min(t,6)+1)))
    v = torch.stack(v)
    z = reader.W2(torch.tanh(v)).reshape(-1,2,5)
    gate = reader.gate(torch.cat((u,v), -1)).sigmoid()
    keys = reader.keys(values)
    queries, _ = reader.queries(values)
    torch.testing.assert_close(keys, unit_normalize(z))
    weights = gate[:, :1] * torch.stack((gate[:, 1], 1 - gate[:, 1]), dim=-1)
    torch.testing.assert_close(queries, weights[...,None] * keys)
    torch.testing.assert_close(queries.norm(dim=-1), weights)
    assert (gate - .5).abs().max() < .01
    torch.testing.assert_close(reader.keys(-values), -keys, rtol=0, atol=0)

def test_zero_queries_can_refuse_read_without_nan_or_unit_norm_floor():
    reader = DeltaReader(config()).double()
    zero = torch.zeros(3, 16, dtype=torch.float64, requires_grad=True)
    keys = reader.keys(zero)
    queries, _ = reader.queries(zero)
    assert keys.count_nonzero() == queries.count_nonzero() == 0
    assert torch.isfinite(keys).all() and torch.isfinite(queries).all()
    queries.sum().backward()
    assert torch.isfinite(zero.grad).all()


def test_write_observations_detach_but_shared_weights_get_write_and_read_gradients():
    reader = DeltaReader(config()).double()
    values = hidden(6, dtype=torch.float64).requires_grad_()
    probe = hidden(12, seed=89, dtype=torch.float64)[:, :5].reshape(6, 2, 5)
    keys = reader.keys(values)
    write_grads = torch.autograd.grad((keys * probe).sum(),
        (values, reader.W1.weight, reader.W2.weight, reader.short_conv.weight, reader.gate.weight), allow_unused=True)
    assert write_grads[0] is None and write_grads[-1] is None
    assert all(g.abs().sum() > 0 for g in write_grads[1:-1])
    queries, _ = reader.queries(values)
    read_grads = torch.autograd.grad((queries * probe).sum(),
        (values, reader.W1.weight, reader.W2.weight, reader.short_conv.weight, reader.gate.weight))
    assert all(torch.isfinite(value).all() and value.abs().sum() > 0 for value in read_grads)


def test_full_read_and_cached_chunks_match_outputs_and_every_active_gradient():
    reader = DeltaReader(config()).double()
    with torch.no_grad():
        reader.short_conv.weight.normal_(std=.4)
        reader.gate.weight.normal_(std=.4)
    values = hidden(25, dtype=torch.float64).requires_grad_()
    full, _ = reader.queries(values)
    chunks, cache = [], None
    for begin, end in ((0, 3), (3, 4), (4, 14), (14, 15), (15, 16), (16, 25)):
        current, cache = reader.queries(values[begin:end], cache)
        chunks.append(current)
    cached = torch.cat(chunks)
    assert torch.equal(cached, full)
    probe = hidden(50, seed=91, dtype=torch.float64)[:, :5].reshape(25, 2, 5)
    parameters = (values, *reader.short_conv.parameters(), *reader.W1.parameters(),
                  *reader.W2.parameters(), *reader.gate.parameters())
    expected = torch.autograd.grad((full * probe).sum(), parameters, retain_graph=True)
    actual = torch.autograd.grad((cached * probe).sum(), parameters)
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, atol=2e-12, rtol=2e-11)


def test_query_context_is_causal_and_mix_gate_allows_unequal_head_norms():
    reader = DeltaReader(config()).double()
    with torch.no_grad():
        reader.short_conv.weight.normal_(std=.4)
        reader.gate.weight.normal_(std=.4)
        reader.W2.weight[5:].mul_(10)
    values = hidden(19, dtype=torch.float64)
    queries, _ = reader.queries(values)
    changed = values.clone()
    changed[11:] *= -17
    alternate, _ = reader.queries(changed)
    torch.testing.assert_close(queries[:11], alternate[:11], atol=0, rtol=0)
    assert (queries.norm(dim=-1) <= 1).all()
    assert not torch.allclose(queries[:, 0].norm(dim=-1), queries[:, 1].norm(dim=-1))


def test_capture_is_pre_injection_causal_and_present_for_empty_source(monkeypatch):
    runner = tiny_runner()
    ids = (80, 97, 98, 99, 100)
    with torch.no_grad():
        baseline = runner.backbone(ids)
        injected = runner.backbone(ids, lambda h: torch.ones_like(h) * 7)
        changed = runner.backbone(ids[:3] + (101, 102))
    torch.testing.assert_close(injected.key_hidden, baseline.key_hidden, atol=0, rtol=0)
    assert not torch.allclose(injected.hidden, baseline.hidden)
    torch.testing.assert_close(changed.key_hidden[:3], baseline.key_hidden[:3], atol=0, rtol=0)
    assert not baseline.key_hidden.requires_grad
    calls = []
    original = runner.memory.reader.keys
    def observe(values):
        calls.append(values.clone())
        assert not values.requires_grad
        return original(values)
    monkeypatch.setattr(runner.memory.reader, "keys", observe)
    runner.write_block(runner.memory.empty(), ids[1:])
    torch.testing.assert_close(calls[0], baseline.key_hidden[1:], atol=0, rtol=0)


def test_source_prefix_changes_are_allowed_to_change_shared_hidden_keys():
    runner = tiny_runner()
    other = deepcopy(runner)
    other.prefix_ids = (97, 98, 99, 97)
    body = [97, 98, 97]
    captured = []
    for selected in (runner, other):
        selected.write_block(selected.memory.empty(), body,
            key_observer=lambda result, *_: captured.append(result.keys))
    assert not torch.allclose(captured[0], captured[1])


def test_write_observer_reports_actual_event_keys_and_chunk_coordinates():
    runner = tiny_runner()
    captured = []
    state = runner.write_sources(["abcdefghi", "aba"],
        key_observer=lambda result, source, offset, ids: captured.append((result, source, offset, ids)))
    # Source tokenization appends its canonical newline to each original block.
    assert [(source, offset, len(ids)) for _, source, offset, ids in captured] == [(0, 0, 8), (0, 8, 2), (1, 0, 4)]
    assert captured[-1][0].state is state
    for write, _, _, ids in captured:
        assert len(write.keys) == len(write.events) == len(write.beta)
        assert write.keys.grad_fn is None
        assert all(0 <= event.position < len(ids) for event in write.events)
        torch.testing.assert_close(write.keys.norm(dim=-1), torch.ones(len(write.keys), 2))


def test_cap_values_are_never_implicitly_defaulted():
    with pytest.raises(ValueError, match="cap_max"):
        MemoryConfig()
    with pytest.raises(ValueError, match="cap_frequency_scale"):
        MemoryConfig(cap_max=32.)
