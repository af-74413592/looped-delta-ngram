"""Cross-module invariants of the standalone design, beyond core algebra."""
from dataclasses import replace

import torch

from bucket_delta.addressing import DictKeyFrequency, TokenNormalizer
from bucket_delta.config import MemoryConfig
from bucket_delta.features import SourceFeatures
from bucket_delta.memory import BucketMemory, MemoryState, RowState


def small_memory():
    config = MemoryConfig(hidden_size=8, writer_width=4, head_dim=3, heads=2,
                          value_dim=4, key_dim=3, orders=(1,), buckets=101,
                          cap_max=32., cap_frequency_scale=.32)
    return BucketMemory(config, TokenNormalizer(pieces={0: "a"}), DictKeyFrequency(10, {}))


def test_complete_memory_constructor_does_not_reseed_cuda(monkeypatch):
    # This catches a CPU constructor's unintended CUDA seeding even on a
    # machine without an initialized GPU. fork_rng(devices=[]) only saves CPU.
    reseeds = []
    monkeypatch.setattr(torch.cuda, "manual_seed_all", reseeds.append)
    before = torch.get_rng_state().clone()
    small_memory()
    assert torch.equal(before, torch.get_rng_state())
    assert reseeds == []


def test_complete_read_keeps_identity_cap_derivative_at_zero():
    memory = small_memory().double()
    shape = memory.config.state_shape
    matrix = torch.zeros(shape, dtype=torch.float64, requires_grad=True)
    row_id = (0, memory.addressing.hash_key(("a",)))
    row = RowState(("a",), matrix, 1, 0.02, 1 / 11,
                   matrix.new_zeros(()), matrix.new_tensor(0.7),
                   torch.zeros(shape[0], shape[2], shape[2]),
                   matrix.new_zeros(shape[0], memory.config.stored_value_dim), torch.ones(shape[0], dtype=torch.long))
    state = MemoryState({row_id: row}, write_blocks=1, events=1)
    generator = torch.Generator().manual_seed(33)
    hidden = torch.randn(1, 8, dtype=torch.float64, generator=generator)
    embeddings = torch.randn(1, 8, dtype=torch.float64, generator=generator)
    probe = torch.randn(8, dtype=torch.float64, generator=generator)
    result = memory.read(state, [0], hidden)
    assert torch.equal(result.residual, torch.zeros_like(result.residual))
    actual = torch.autograd.grad((result.residual[0] * probe).sum(), matrix)[0]
    queries, _ = memory.reader.queries(hidden)
    effective_up = torch.cat((memory.reader.up.weight, memory.reader.up.bias[:, None]), dim=1)
    expected = 0.7 * (effective_up.T @ probe)[None, :, None] * queries[0, :, None, :]
    assert actual[:, -1].count_nonzero() == 0
    torch.testing.assert_close(actual[:, :-1], expected, atol=1e-14, rtol=1e-13)
    assert actual.norm() > 0


def test_history_max_keeps_the_winning_old_score_gradient():
    memory = small_memory()
    with torch.no_grad():
        memory.writer.gate_mlp[-1].weight[-1].zero_()
        memory.writer.gate_mlp[-1].bias[-1].fill_(-1.0)
    context = torch.zeros(1, 32)
    successor = torch.zeros(1, 8)
    embeddings = torch.randn(1, 8, generator=torch.Generator().manual_seed(77))
    first = memory.write(memory.empty(), [0], context, successor, key_hidden=embeddings).state
    row_id = next(iter(first.rows))
    old_score = torch.tensor(2.0, requires_grad=True)
    first = replace(first, rows={row_id: replace(first.rows[row_id], score=old_score)})
    second = memory.write(first, [0], context, successor, key_hidden=embeddings).state
    second.rows[row_id].score.backward()
    assert old_score.grad == 1
    assert first.rows[row_id].blocks == 1 and second.rows[row_id].blocks == 2


def test_default_parameter_and_state_geometry_matches_design():
    config = MemoryConfig(cap_max=32., cap_frequency_scale=.32)
    features = SourceFeatures(torch.zeros(1, 1), 0.1, 0.1)
    memory = BucketMemory(config, TokenNormalizer(pieces={0: "a"}),
                          DictKeyFrequency(10, {}), source_features=features)
    assert config.state_shape == (2, 130, 32)
    assert config.state_elements == 8320
    assert sum(parameter.numel() for parameter in memory.parameters()) == 5_855_717
