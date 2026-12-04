from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from bucket_delta.addressing import DictKeyFrequency, TokenNormalizer
from bucket_delta.config import MemoryConfig
from bucket_delta.features import SourceFeatures, successor_embeddings
from bucket_delta.memory import BucketMemory, MemoryState, RowState


def make_memory(**changes):
    values = dict(hidden_size=8, writer_width=4, head_dim=3, heads=2,
                  value_dim=4, key_dim=3, buckets=101, cap_max=3.,
                  cap_frequency_scale=1., fixed_write_beta=(.5, .06), budget=10., seed=17)
    values.update(changes)
    normalizer = TokenNormalizer(pieces={0: "a", 1: "b", 2: "c", 9: "prefix"})
    memory = BucketMemory(MemoryConfig(**values), normalizer, DictKeyFrequency(10, {}))
    with torch.no_grad():
        generator = torch.Generator().manual_seed(29)
        memory.reader.up.weight.copy_(torch.randn(
            memory.reader.up.weight.shape, generator=generator) * .2)
        memory.writer.gate_mlp[-1].weight.copy_(torch.randn(
            memory.writer.gate_mlp[-1].weight.shape, generator=generator) * .1)
    memory._test_embeddings = torch.randn(10, memory.config.hidden_size, generator=torch.Generator().manual_seed(61))
    return memory


def write(memory, state, tokens, context, successors):
    return memory.write(state, tokens, context, successors,
                        key_hidden=memory._test_embeddings[tokens])


def read(memory, state, tokens, hidden, **kwargs):
    return memory.read(state, tokens, hidden, **kwargs)


def inputs(memory, tokens, *, seed=12, gradients=False):
    g = torch.Generator().manual_seed(seed)
    dtype = memory._empty_matrix.dtype
    context = torch.randn(len(tokens), 4 * memory.config.hidden_size,
                          generator=g, dtype=dtype, requires_grad=gradients)
    observed = torch.randn(len(tokens), memory.config.hidden_size, generator=g, dtype=dtype)
    return context, successor_embeddings(observed)


def manual_row(memory, key, *, blocks=1, score=0., mask=1., frequency=.1, cap=2.):
    matrix = torch.arange(memory.config.state_elements, dtype=memory._empty_matrix.dtype)
    matrix = (matrix.reshape(memory.config.state_shape) + 1) / 17
    return RowState(tuple(key), matrix, blocks, cap, frequency,
                    matrix.new_tensor(score), matrix.new_tensor(mask),
                    torch.zeros(memory.config.heads, memory.config.key_dim, memory.config.key_dim),
                    matrix.new_full((memory.config.heads, memory.config.stored_value_dim), .125),
                    torch.full((memory.config.heads,), blocks, dtype=torch.int64))


def row_id(memory, key):
    return memory.config.orders.index(len(key)), memory.addressing.hash_key(key)


def scalar_reference(memory, state, tokens, context, successors):
    """Small independent per-event recurrence, with no wave batching."""
    events = memory.addressing.resolve_writes(tokens).events
    positions = torch.tensor([e.position for e in events])
    orders = torch.tensor([e.order_index for e in events])
    caps = context.new_tensor([min(memory.config.cap_max,
        memory.config.cap_frequency_scale / memory._frequency(event.key)) for event in events])
    features, targets = memory.writer.encode_values(context[positions], orders, successors[positions], up=memory.reader.up, caps=caps)
    keys = memory.reader.keys(memory._test_embeddings[tokens])[positions]
    matrices, occupancy, counts, scores, betas = {}, {}, {}, {}, []
    previous = {}
    for i, event in enumerate(events):
        if event.row not in matrices:
            old = state.rows.get(event.row)
            old = old if old is not None and old.key == event.key else None
            previous[event.row] = old
            matrices[event.row] = old.matrix if old is not None else memory._empty_matrix
            occupancy[event.row] = (old.occupancy if old is not None else
                torch.zeros(memory.config.heads, memory.config.key_dim, memory.config.key_dim))
            counts[event.row] = old.blocks if old is not None else 0
            scores[event.row] = []
        occupancy[event.row], rates = memory.writer.update_occupancy(occupancy[event.row], keys[i])
        matrices[event.row], beta, score = memory.writer.step(
            matrices[event.row], features[i], keys[i], targets[i], counts[event.row], effective_beta=rates)
        scores[event.row].append(score)
        betas.append(beta)
    committed = {}
    for rid, values in scores.items():
        mean = torch.stack(values).mean()
        committed[rid] = mean if previous[rid] is None else torch.maximum(previous[rid].score, mean)
    return matrices, committed, torch.stack(betas)


def test_wave_batch_matches_scalar_outputs_gradients_and_call_count():
    memory = make_memory().double()
    reference = deepcopy(memory)
    tokens = [0, 1, 0, 2, 0, 1, 0]
    context, successor = inputs(memory, tokens, gradients=True)
    other = context.detach().clone().requires_grad_()
    state = memory.empty()
    with patch.object(memory.writer, "step", wraps=memory.writer.step) as step:
        actual = write(memory, state, tokens, context, successor)
    resolved = memory.addressing.resolve_writes(tokens)
    multiplicities = {}
    for event in resolved.events:
        multiplicities[event.row] = multiplicities.get(event.row, 0) + 1
    assert step.call_count == max(multiplicities.values()) < len(resolved.events)
    assert all(call.args[0].ndim == 4 for call in step.call_args_list)
    expected, scores, beta = scalar_reference(reference, state, tokens, other, successor)
    torch.testing.assert_close(actual.beta, beta, atol=2e-14, rtol=2e-14)
    for rid, matrix in expected.items():
        torch.testing.assert_close(actual.state.rows[rid].matrix, matrix, atol=2e-14, rtol=2e-14)
        torch.testing.assert_close(actual.state.rows[rid].score, scores[rid], atol=2e-14, rtol=2e-14)
        assert actual.state.rows[rid].blocks == 1
    loss = sum(row.matrix.square().sum() + row.score.square() for row in actual.state.rows.values())
    ref_loss = sum(matrix.square().sum() + scores[rid].square() for rid, matrix in expected.items())
    loss.backward()
    ref_loss.backward()
    torch.testing.assert_close(context.grad, other.grad, atol=3e-13, rtol=3e-13)
    for (name, parameter), (_, expected_parameter) in zip(memory.writer.named_parameters(), reference.writer.named_parameters()):
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, expected_parameter.grad, atol=3e-12, rtol=3e-12)


def test_prefix_not_addressed_or_pooled_and_cached_suffix_spans_chunks():
    memory = make_memory()
    body_key, prefix_key = ("a", "b"), ("prefix", "a")
    rows = {row_id(memory, body_key): manual_row(memory, body_key),
            row_id(memory, prefix_key): manual_row(memory, prefix_key)}
    assert len(rows) == 2
    state = MemoryState(rows)
    hidden = torch.randn(3, 8, generator=torch.Generator().manual_seed(35))
    full = read(memory, state, [9, 0, 1], hidden, address_start=1)
    assert full.rows == (None, None, row_id(memory, body_key))
    assert not full.hits[:2].any() and full.hits[2]
    torch.testing.assert_close(full.residual[:2], torch.zeros(2, 8))
    without_prefix = read(memory, state, [0, 1], hidden[1:])
    torch.testing.assert_close(full.residual[1:], without_prefix.residual)
    prefix_only = read(memory, state, [9], hidden[:1], address_start=1)
    assert prefix_only.pool_state is None
    first = read(memory, state, [9, 0], hidden[:2], address_start=1)
    second = read(memory, state, [9, 0, 1], hidden[2:], address_start=1, pool_state=first.pool_state)
    assert second.rows == (row_id(memory, body_key),)
    torch.testing.assert_close(torch.cat((first.residual, second.residual)), full.residual, atol=2e-7, rtol=2e-6)
    torch.testing.assert_close(second.pool_state.history, full.pool_state.history)
    assert state.rows == rows


def test_collision_last_winner_restarts_matrix_count_score_and_preserves_old_state():
    memory = make_memory(buckets=1, orders=(1,))
    old = replace(manual_row(memory, ("b",), blocks=19, score=100.),
                  occupancy=torch.eye(3).expand(2, -1, -1))
    state = MemoryState({(0, 0): old}, write_blocks=8, events=40)
    saved = old.matrix.clone()
    tokens = [0, 1, 0]
    context, successors = inputs(memory, tokens)
    result = write(memory, state, tokens, context, successors)
    fresh = write(memory, memory.empty(), tokens, context, successors)
    assert result.state.rows[(0, 0)].key == ("a",)
    assert result.state.rows[(0, 0)].blocks == 1
    assert result.state.rows[(0, 0)].score < 100
    assert result.state.collision_replacements == 1 and result.state.collision_dropped == 1
    assert result.state.events == 42 and result.state.write_blocks == 9
    torch.testing.assert_close(result.state.rows[(0, 0)].matrix, fresh.state.rows[(0, 0)].matrix)
    torch.testing.assert_close(result.state.rows[(0, 0)].occupancy, fresh.state.rows[(0, 0)].occupancy,
                               rtol=0, atol=0)
    assert torch.equal(result.state.rows[(0, 0)].mean, fresh.state.rows[(0, 0)].mean)
    assert result.state.rows[(0, 0)].event_counts.tolist() == [2, 2]
    assert torch.equal(result.beta, fresh.beta)
    torch.testing.assert_close(old.matrix, saved)
    assert state.rows[(0, 0)] is old and state.write_blocks == 8


def test_budget_prune_removes_whole_row_and_reintroduction_has_new_lifetime():
    memory = make_memory(orders=(1,), budget=.5)
    memory.frequencies = DictKeyFrequency(1, {})  # Every missing key costs 1/2.
    old_key = ("a",)
    old_id = row_id(memory, old_key)
    old = replace(manual_row(memory, old_key, blocks=23, score=0., frequency=.5),
                  occupancy=torch.eye(3).expand(2, -1, -1))
    state = MemoryState({old_id: old})
    with torch.no_grad():
        memory.writer.gate_mlp[-1].weight[-1].zero_()
        memory.writer.gate_mlp[-1].bias[-1].fill_(200.)
    result = write(memory, state, [1], *inputs(memory, [1]))
    assert old_id not in result.state.rows and result.state.pruned_rows == 1
    assert set(result.state.rows) == {row_id(memory, ("b",))}
    assert result.budget.weighted_sum <= .5
    revived = write(memory, result.state, [0], *inputs(memory, [0]))
    fresh = write(memory, memory.empty(), [0], *inputs(memory, [0]))
    assert torch.equal(revived.beta, fresh.beta)
    assert torch.equal(revived.state.rows[old_id].occupancy, fresh.state.rows[old_id].occupancy)
    assert torch.equal(revived.state.rows[old_id].mean, fresh.state.rows[old_id].mean)
    assert revived.state.rows[old_id].event_counts.tolist() == [1, 1]
    assert revived.state.rows[old_id].blocks == 1
    assert revived.state.rows[old_id].key == old_key
    assert state.rows[old_id] is old and old.blocks == 23


def test_row_score_keeps_cross_block_max_but_not_cross_collision():
    memory = make_memory(orders=(1,))
    with torch.no_grad():
        memory.writer.gate_mlp[-1].weight[-1].zero_()
        memory.writer.gate_mlp[-1].bias[-1].fill_(4.)
    first = write(memory, memory.empty(), [0, 0], *inputs(memory, [0, 0])).state
    rid = row_id(memory, ("a",))
    assert first.rows[rid].score == 4 and first.rows[rid].blocks == 1
    with torch.no_grad():
        memory.writer.gate_mlp[-1].bias[-1].fill_(-9.)
    second = write(memory, first.detached(), [0], *inputs(memory, [0])).state
    assert second.rows[rid].score == 4 and second.rows[rid].blocks == 2
    with torch.no_grad():
        memory.writer.gate_mlp[-1].bias[-1].fill_(7.)
    third = write(memory, second.detached(), [0], *inputs(memory, [0])).state
    assert third.rows[rid].score == 7 and third.rows[rid].blocks == 3


def test_reads_apply_cap_and_mask_once_without_mutating_matrix():
    memory = make_memory(orders=(1,))
    key = ("a",)
    row = manual_row(memory, key, mask=.3, cap=.02)
    row = replace(row, matrix=row.matrix * 100)
    state = MemoryState({row_id(memory, key): row})
    saved = row.matrix.clone()
    hidden = torch.randn(1, 8, generator=torch.Generator().manual_seed(8))
    result = read(memory, state, [0], hidden)
    unmasked = read(memory, MemoryState({row_id(memory, key): replace(row, mask=row.mask.new_ones(()))}), [0], hidden)
    torch.testing.assert_close(result.residual, .3 * unmasked.residual)
    assert torch.linalg.vector_norm(result.residual) <= .3 * .02 + 1e-8
    again = read(memory, state, [0], hidden)
    torch.testing.assert_close(result.residual, again.residual)
    torch.testing.assert_close(row.matrix, saved)


def test_write_chain_keeps_early_state_and_pool_parameter_gradients():
    memory = make_memory(orders=(1,))
    initial = torch.randn(memory.config.state_shape, requires_grad=True)
    key = ("a",)
    rid = row_id(memory, key)
    row = replace(manual_row(memory, key), matrix=initial)
    state = MemoryState({rid: row})
    source = SourceFeatures(torch.zeros(3, 3), .3, .4)
    hidden = torch.randn(3, 8, requires_grad=True)
    attention = torch.ones(3, 3).tril().requires_grad_()
    context = source(hidden, attention)
    successors = successor_embeddings(torch.randn(3, 8))
    for _ in range(12):
        state = write(memory, state, [0, 0, 0], context, successors).state
    state.rows[rid].matrix.square().sum().backward()
    assert initial.grad is not None and torch.isfinite(initial.grad).all()
    assert initial.grad.abs().sum() > 0
    assert source.rho_forward.grad is not None and source.rho_forward.grad.abs() > 0
    assert source.rho_backward.grad is not None and source.rho_backward.grad.abs() > 0
    assert hidden.grad is None and attention.grad is None
    assert row.blocks == 1 and state.rows[rid].blocks == 13


def test_empty_block_and_empty_read_are_pure():
    memory = make_memory()
    state = memory.empty()
    result = write(memory, state, [], torch.empty(0, 32), torch.empty(0, 8))
    assert result.state.write_blocks == 1 and state.write_blocks == 0
    assert result.beta.shape == (0, 2) and not result.state.rows
    assert result.beta_logits is None
    assert result.beta_mode == "fixed" and result.beta_configured == (.5, .06)
    result = read(memory, state, [], torch.empty(0, 8))
    assert result.residual.shape == (0, 8) and not result.rows


def test_budget_uses_original_frequency_precision_in_metadata_audit():
    memory = make_memory(orders=(1,), budget=.25)
    # This rounds DOWN to .5 in FP32. A solve against that rounded probability
    # would allow mask=.5 and violate the actual .25 budget by 5e-9.
    class Frequency:
        def probability(self, key):
            return .50000001
    memory.frequencies = Frequency()
    state = write(memory, memory.empty(), [0], *inputs(memory, [0])).state
    mass = sum(row.frequency * float(row.mask.detach()) for row in state.rows.values())
    assert mass <= memory.config.budget
    assert state.rows[row_id(memory, ("a",))].mask < .5


def test_cached_read_normalizes_and_hashes_only_current_ngram_context():
    memory = make_memory()
    key = ("a", "b", "c")
    state = MemoryState({row_id(memory, key): manual_row(memory, key)})
    tokens = [9] * 2000 + [0, 1, 2]
    hidden = torch.randn(1, 8)
    with patch.object(memory.addressing.normalizer, "token", wraps=memory.addressing.normalizer.token) as token:
        with patch.object(memory.addressing, "hash_key", wraps=memory.addressing.hash_key) as hashed:
            result = read(memory, state, tokens, hidden)
    assert result.rows == (row_id(memory, key),)
    assert token.call_count == 3
    assert hashed.call_count == 1
    torch.testing.assert_close(result.residual, read(memory, state, [0, 1, 2], hidden).residual)


def test_write_beta_is_fixed_independently_of_budget_score():
    memory = make_memory()
    previous = None
    for score in (-100., 100.):
        with torch.no_grad():
            memory.writer.gate_mlp[-1].weight.zero_()
            memory.writer.gate_mlp[-1].bias.fill_(score)
        result = write(memory, memory.empty(), [0, 1, 0], *inputs(memory, [0, 1, 0]))
        assert result.beta_logits is None
        assert torch.all(result.beta >= result.beta.new_tensor([.5, .06]))
        assert torch.all(result.beta <= 1)
        if previous is not None:
            assert torch.equal(result.beta, previous)
        previous = result.beta
        assert not result.beta.requires_grad


def test_per_row_value_cap_is_applied_before_delta_and_budget_inputs():
    memory = make_memory(orders=(1,), cap_max=3., cap_frequency_scale=.5)
    class Frequency:
        def probability(self, key):
            return 1.0 if key == ("a",) else .1
    memory.frequencies = Frequency()
    with torch.no_grad():
        memory.reader.up.weight.zero_()
        memory.reader.up.bias.fill_(10.)
    with patch.object(memory.writer, "step", wraps=memory.writer.step) as step:
        result = write(memory, memory.empty(), [0, 1], *inputs(memory, [0, 1]))
    targets = step.call_args.args[3]
    caps = torch.tensor([.5, 3.])
    projected = memory.reader.project(targets)
    raw_norm = 10 * memory.config.hidden_size**.5
    torch.testing.assert_close(projected.norm(dim=-1), caps * torch.tanh(raw_norm / caps))
    assert torch.all(projected.norm(dim=-1) <= caps + 1e-6)
    # The first write stores u*c^T at unit effective rate in each head.
    for key, cap in ((("a",), .5), (("b",), 3.)):
        row = result.state.rows[row_id(memory, key)]
        assert row.cap == cap
        torch.testing.assert_close(memory.reader.project(row.matrix[..., :-1, :].transpose(-1, -2)).norm(dim=(-2, -1)),
            torch.ones(2) * cap * torch.tanh(torch.tensor(raw_norm / cap)))
    assert result.value_diagnostics is not None
    torch.testing.assert_close(result.value_diagnostics['raw_ratio'], raw_norm / caps)
    assert result.value_diagnostics['capped_ratio'].max() <= 1.000001
    assert all(not value.requires_grad for value in result.value_diagnostics.values())
