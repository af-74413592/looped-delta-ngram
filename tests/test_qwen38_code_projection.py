"""Factorized event-code equivalence, including repeated native head gradients."""
import copy

import pytest
import torch

from looped_delta_ngram.train.qwen38.retrieval import V75ReadoutGate


@pytest.mark.parametrize("heads,head_dim", [(16, 32), (1, 32), (1, 0)])
def test_token_projection_matches_dense_values_and_all_input_weight_gradients(heads, head_dim):
    generator = torch.Generator().manual_seed(901)
    gate = V75ReadoutGate(40 + head_dim, hidden_size=7, code_dim=11)
    dense_gate = copy.deepcopy(gate)
    features = torch.randn(2, 5, 40, generator=generator, requires_grad=True)
    # Noncontiguous token selection and repeats exercise the scatter-add VJP.
    batch = torch.tensor([1, 0, 1, 0]).repeat_interleave(heads)
    positions = torch.tensor([3, 2, 3, 4]).repeat_interleave(heads)
    head_features = torch.randn(len(batch), head_dim, generator=generator, requires_grad=True)
    other_features = features.detach().clone().requires_grad_()
    other_heads = head_features.detach().clone().requires_grad_()
    actual = gate.encode_events(features, batch, positions, head_features)
    expected = dense_gate.encode(torch.cat((other_features[batch, positions], other_heads), -1))
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-7)
    cotangent = torch.randn(actual.shape, generator=generator)
    actual_grads = torch.autograd.grad((actual * cotangent).sum(),
        (features, head_features, gate.code_projection.weight))
    expected_grads = torch.autograd.grad((expected * cotangent).sum(),
        (other_features, other_heads, dense_gate.code_projection.weight))
    for actual_gradient, expected_gradient in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=3e-5, atol=2e-6)
    assert torch.equal(actual_grads[0][0, 0], torch.zeros(40))


def test_empty_events_retain_zero_connected_gradients():
    gate = V75ReadoutGate(43, hidden_size=7, code_dim=11)
    features = torch.randn(2, 4, 40, requires_grad=True)
    heads = torch.empty(0, 3, requires_grad=True)
    indices = torch.empty(0, dtype=torch.int64)
    result = gate.encode_events(features, indices, indices, heads)
    assert result.shape == (0, 11)
    gradients = torch.autograd.grad(result.sum(), (features, heads, gate.code_projection.weight))
    assert all(gradient.count_nonzero() == 0 for gradient in gradients)


@pytest.mark.parametrize("case", ["width", "index_dtype", "index_bounds", "index_count"])
def test_bad_feature_partitions_and_event_indices_fail_closed(case):
    gate = V75ReadoutGate(43, hidden_size=7, code_dim=11)
    features = torch.randn(2, 4, 40)
    heads, batch, positions = torch.randn(3, 3), torch.tensor([0, 1, 1]), torch.tensor([1, 2, 3])
    if case == "width":
        heads = torch.randn(3, 4)
    elif case == "index_dtype":
        batch = batch.float()
    elif case == "index_bounds":
        positions[-1] = 4
    else:
        batch = batch[:-1]
    with pytest.raises(ValueError):
        gate.encode_events(features, batch, positions, heads)
