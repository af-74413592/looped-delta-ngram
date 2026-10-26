"""Literal full-physical-table forward/gradient and occupancy-independence checks."""
import copy
import math

import pytest
import torch
from torch.nn import functional as F

from looped_delta_ngram.memory import LoopedMemory, MemoryConfig, MemoryState, ReadResult


def make_memory(**overrides):
    torch.manual_seed(193)
    config = MemoryConfig(hidden_size=8, row_dim=8, num_heads=2, buckets=9,
                          writer_width=12, key_dim=5, head_dim=3, **overrides)
    return LoopedMemory(config)


def leaf_state(memory):
    state = memory.empty('full-table')
    generator = torch.Generator().manual_seed(237)
    for row in ((0, 1), (0, 7), (1, 2), (1, 6)):
        state.delta[row] = torch.randn(memory.config.row_dim, generator=generator).requires_grad_()
        state.counts[row] = 2
    # An explicitly stored exact zero must remain in the differentiation graph.
    state.delta[(1, 0)] = torch.zeros(memory.config.row_dim, requires_grad=True)
    return state


def copy_state(state):
    return MemoryState(owner=state.owner,
                       delta={row: value.detach().clone().requires_grad_(value.requires_grad)
                              for row, value in state.delta.items()},
                       counts=dict(state.counts), commits=dict(state.commits),
                       events=dict(state.events),
                       beta_values={stage: list(values) for stage, values in state.beta_values.items()})


def literal_read(memory, state, query_hidden, mode, alpha, temperature, score_mode, null_key):
    """Independent small-table reference: explicitly visit every physical slot."""
    config = memory.config
    rows = [(head, bucket) for head in range(config.num_heads) for bucket in range(config.buckets)]
    values = torch.stack([state.delta.get(row, memory._zero_row) for row in rows])
    heads = torch.tensor([head for head, _ in rows])
    query = memory.query_net(query_hidden)
    keys = memory.key_net(torch.cat((values, memory.key_head_embedding(heads)), dim=-1))
    if score_mode == 'cosine':
        scores = F.normalize(keys, dim=-1, eps=1e-8) @ F.normalize(query, dim=-1, eps=1e-8)
    else:
        scores = (keys @ query) / math.sqrt(config.key_dim)
    # Python's stable physical-ID ordering independently checks torch argsort.
    selected = sorted(range(len(rows)), key=lambda index: (-float(scores[index].detach()), index))[:8]
    indices = torch.tensor(selected, dtype=torch.long)
    sparse_logits = scores[indices] / temperature
    probabilities = (torch.cat((sparse_logits, scores.new_zeros(1))).softmax(0)
                     if null_key else sparse_logits.softmax(0))
    sparse_null = probabilities[-1] if null_key else scores.new_zeros(())
    sparse = scores.new_zeros(len(rows)).scatter(0, indices, probabilities[:len(indices)])
    if mode == 'hard':
        weights, null = sparse, sparse_null
    elif mode == 'dense':
        weights, null = (scores / temperature).softmax(0), scores.new_zeros(())
    else:
        weights = (1-alpha) * (scores / temperature).softmax(0) + alpha * sparse
        null = alpha * sparse_null
    # Literal term-by-term sum instead of the implementation's batched matmul.
    slots = []
    for head in range(config.num_heads):
        value = values.new_zeros(config.row_dim)
        for index, (candidate_head, _) in enumerate(rows):
            if candidate_head == head:
                value = value + weights[index] * values[index]
        slots.append(value)
    return ReadResult(value=torch.cat(slots), rows=[rows[index] for index in selected],
                      weights=weights[indices], scores=scores, all_weights=weights,
                      candidates=rows, indices=indices, null_weight=null,
                      temperature=temperature, score_mode=score_mode,
                      retrieval_space='full_table', physical_slot_count=len(rows),
                      stored_row_count=len(state.delta))


def read_loss(result):
    probe = torch.linspace(-0.9, 0.7, result.value.numel())
    scalar = result.value @ probe + 0.13 * result.null_weight
    logits = torch.stack((scalar, -0.7 * scalar, 0.2 * scalar))[None]
    return F.cross_entropy(logits, torch.tensor([1]))


@pytest.mark.parametrize('mode,alpha', [('hard', 1.0), ('dense', 0.0),
                                       ('mixed', 0.0), ('mixed', 0.37), ('mixed', 1.0)])
@pytest.mark.parametrize('score_mode', ['scaled_dot', 'cosine'])
@pytest.mark.parametrize('null_key', [False, True])
def test_full_table_forward_and_gradients_match_literal_reference(mode, alpha, score_mode, null_key):
    actual_memory = make_memory(score_mode=score_mode)
    reference_memory = copy.deepcopy(actual_memory)
    actual_state = leaf_state(actual_memory)
    reference_state = copy_state(actual_state)
    actual_query = torch.linspace(-0.7, 0.9, 8, requires_grad=True)
    reference_query = actual_query.detach().clone().requires_grad_()
    actual = actual_memory.retrieve(actual_state, actual_query, mode=mode, alpha=alpha,
                                    temperature=0.2, null_key=null_key)
    reference = literal_read(reference_memory, reference_state, reference_query,
                             mode, alpha, 0.2, score_mode, null_key)
    assert actual.candidates == reference.candidates
    assert len(actual.candidates) == 18
    assert actual.rows == reference.rows
    for name in ('scores', 'all_weights', 'weights', 'indices', 'null_weight'):
        torch.testing.assert_close(getattr(actual, name), getattr(reference, name), rtol=0, atol=0)
    torch.testing.assert_close(actual.value, reference.value, rtol=2e-6, atol=2e-7)
    actual.scores.retain_grad()
    reference.scores.retain_grad()
    read_loss(actual).backward()
    read_loss(reference).backward()
    torch.testing.assert_close(actual_query.grad, reference_query.grad, rtol=2e-5, atol=2e-7)
    torch.testing.assert_close(actual.scores.grad, reference.scores.grad, rtol=2e-5, atol=2e-7)
    for name, parameter in actual_memory.named_parameters():
        expected = dict(reference_memory.named_parameters())[name].grad
        assert (parameter.grad is None) == (expected is None), name
        if expected is not None:
            torch.testing.assert_close(parameter.grad, expected, rtol=2e-5, atol=2e-7, msg=name)
    for row, value in actual_state.delta.items():
        torch.testing.assert_close(value.grad, reference_state.delta[row].grad, rtol=2e-5, atol=2e-7)
    outside = torch.ones(len(actual.candidates), dtype=torch.bool)
    outside[actual.indices] = False
    if mode == 'hard' or (mode == 'mixed' and alpha == 1):
        assert torch.count_nonzero(actual.scores.grad[outside]) == 0
    else:
        assert float(actual.scores.grad[outside].abs().sum()) > 0
    summary = actual.summary()
    assert summary['retrieval_space'] == 'full_table'
    assert summary['physical_slot_count'] == summary['candidate_count'] == 18
    assert summary['stored_row_count'] == len(actual_state.delta) == 5


def test_default_domain_is_entire_table_without_parameter_or_rng_changes():
    assert MemoryConfig().retrieval_space == 'full_table'
    with pytest.raises(ValueError, match='retrieval_space'):
        MemoryConfig(retrieval_space='occupied')
    full = make_memory()
    after_full = torch.get_rng_state().clone()
    registered = make_memory(retrieval_space='registered')
    assert torch.equal(after_full, torch.get_rng_state())
    assert list(full.state_dict()) == list(registered.state_dict())
    assert list(dict(full.named_parameters())) == list(dict(registered.named_parameters()))
    assert list(dict(full.named_buffers())) == list(dict(registered.named_buffers()))
    for name, value in full.state_dict().items():
        assert torch.equal(value, registered.state_dict()[name]), name


@pytest.mark.parametrize('mode,alpha', [('hard', 1), ('dense', 0), ('mixed', 0.4)])
def test_empty_table_keeps_every_physical_candidate_and_stable_top8(mode, alpha):
    memory = make_memory()
    with torch.no_grad():
        memory.query_net.weight.zero_()
    state = memory.empty('empty')
    result = memory.retrieve(state, torch.zeros(8), mode=mode, alpha=alpha)
    expected = [(head, row) for head in range(2) for row in range(9)]
    assert result.candidates == expected
    assert result.rows == expected[:8]
    assert result.indices.tolist() == list(range(8))
    assert torch.equal(result.value, torch.zeros(16))
    assert result.all_weights.shape == (18,)
    torch.testing.assert_close(result.all_weights.sum(), torch.tensor(1.0))
    assert state.delta == {}
    assert state.counts == {}
    assert result.summary()['stored_row_count'] == 0
    assert result.summary()['physical_slot_count'] == 18


@pytest.mark.parametrize('mode,alpha', [('hard', 1), ('dense', 0), ('mixed', 0.4)])
def test_stored_zero_and_unwritten_zero_have_identical_numeric_behavior(mode, alpha):
    first_memory = make_memory(score_mode='cosine')
    second_memory = copy.deepcopy(first_memory)
    first = leaf_state(first_memory)
    second = copy_state(first)
    # Both physical tables have the same numeric value at this address.
    added = (0, 4)
    second.delta[added] = torch.zeros(8, requires_grad=True)
    second.counts[added] = 919
    first_query = torch.linspace(-0.9, 0.3, 8, requires_grad=True)
    second_query = first_query.detach().clone().requires_grad_()
    a = first_memory.retrieve(first, first_query, mode=mode, alpha=alpha, temperature=.2)
    b = second_memory.retrieve(second, second_query, mode=mode, alpha=alpha, temperature=.2)
    assert a.candidates == b.candidates and a.rows == b.rows
    for name in ('scores', 'weights', 'all_weights', 'value'):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    read_loss(a).backward()
    read_loss(b).backward()
    assert torch.equal(first_query.grad, second_query.grad)
    for name, parameter in first_memory.named_parameters():
        other = dict(second_memory.named_parameters())[name]
        assert (parameter.grad is None) == (other.grad is None)
        if parameter.grad is not None:
            assert torch.equal(parameter.grad, other.grad), name
    if mode != 'hard':
        assert float(second.delta[added].grad.abs().sum()) > 0
    assert a.summary()['stored_row_count'] + 1 == b.summary()['stored_row_count']
    assert a.summary()['candidate_count'] == b.summary()['candidate_count'] == 18


def test_candidates_and_reads_ignore_owner_counts_and_audit_metadata():
    memory = make_memory()
    original = leaf_state(memory)
    changed = copy_state(original)
    changed.owner = 'different-label-or-owner'
    changed.counts = {(1, 8): 9999, (0, 1): 0}
    changed.commits = {'D1': 0, 'D2': 987, 'D3': 3}
    changed.events = {'D1': 27, 'D2': 0, 'D3': 888}
    changed.beta_values = {'D1': [torch.tensor(0.99)], 'D2': [], 'D3': []}
    changed.support_rows = [(0, 1)]
    changed.answer = 'untrusted diagnostic metadata'
    query = torch.linspace(-0.3, 0.8, 8)
    first = memory.retrieve(original, query, mode='dense', temperature=.2)
    second = memory.retrieve(changed, query, mode='dense', temperature=.2)
    assert first.candidates == second.candidates
    for name in ('scores', 'all_weights', 'value'):
        assert torch.equal(getattr(first, name), getattr(second, name))


def test_closed_d2_can_select_unwritten_slot_and_keep_gate_gradient_without_commit():
    memory = make_memory()
    with torch.no_grad():
        memory.query_net.weight.zero_()
        memory.memory_gate.weight.zero_()
        memory.memory_gate.bias.fill_(-2)
        memory.W2.target_head[-1].weight.zero_()
        memory.W2.target_head[-1].bias.fill_(0.25)
        memory.W2.gate_head[-1].weight.zero_()
        memory.W2.gate_head[-1].bias.zero_()
    state = memory.empty('closed-on-empty')
    hidden = torch.linspace(0.1, 0.8, 8)
    before = memory.retrieve(state, hidden, mode='hard')
    row = before.rows[0]
    assert row not in state.delta
    probability = memory.memory_gate(hidden).reshape(()).sigmoid()
    hard = (probability.detach() >= .5).to(probability.dtype)
    gate = (hard - probability).detach() + probability
    assert float(gate.detach()) == 0
    updated = memory.write_row(state, 'D2', row, hidden, torch.zeros(8), gate=gate, active=False)
    assert state.delta == {}
    assert row in updated.delta and updated.delta[row].grad_fn is not None
    assert torch.equal(updated.delta[row], torch.zeros(8))
    assert updated.counts == state.counts == {}
    assert updated.commits == state.commits
    assert updated.events == state.events
    assert updated.beta_values == state.beta_values
    after = memory.retrieve(updated, hidden, mode='hard')
    assert after.candidates == before.candidates and after.rows == before.rows
    assert torch.equal(after.value, before.value)
    after.value.sum().backward()
    assert float(memory.memory_gate.bias.grad.abs().sum()) > 0
    assert float(memory.memory_gate.weight.grad.abs().sum()) > 0


def test_registered_compatibility_keeps_candidate_and_inactive_write_boundaries():
    memory = make_memory(retrieval_space='registered')
    state = memory.empty('legacy')
    empty = memory.retrieve(state, torch.zeros(8))
    assert empty.candidates == [] and empty.rows == []
    assert 'physical_slot_count' not in empty.summary()
    state.delta[(1, 4)] = torch.zeros(8)
    result = memory.retrieve(state, torch.zeros(8), mode='dense')
    assert result.candidates == [(1, 4)]
    assert result.summary()['candidate_count'] == 1
    with pytest.raises(ValueError, match='inactive gated write cannot register'):
        memory.write_row(state, 'D2', (0, 0), torch.zeros(8), torch.zeros(8),
                         gate=torch.tensor(0., requires_grad=True), active=False)


def test_full_table_has_no_occupancy_dependent_normalization_or_top8_filter():
    memory = make_memory()
    with torch.no_grad():
        memory.query_net.weight.zero_()
    state = memory.empty('late-stored-row')
    state.delta[(1, 8)] = torch.ones(8)
    hard = memory.retrieve(state, torch.zeros(8), mode='hard')
    assert hard.rows == [(0, row) for row in range(8)]
    assert (1, 8) not in hard.rows
    assert torch.equal(hard.value, torch.zeros(16))
    dense = memory.retrieve(state, torch.zeros(8), mode='dense')
    torch.testing.assert_close(dense.all_weights, torch.full((18,), 1/18), rtol=0, atol=0)
    torch.testing.assert_close(dense.value[:8], torch.zeros(8), rtol=0, atol=0)
    torch.testing.assert_close(dense.value[8:], torch.full((8,), 1/18), rtol=0, atol=0)
