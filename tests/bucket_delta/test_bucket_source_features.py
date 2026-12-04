import torch

from looped_delta_ngram.qwen8b.bucket_delta.features import SourceFeatures, successor_embeddings


def test_hand_computed_directional_pools_prefix_and_self_exclusion():
    hidden = torch.tensor([[1., 2.], [3., 5.], [7., 11.]], requires_grad=True)
    attention = torch.tensor([[999., 0, 0, 0], [999., 999., 0, 0],
                              [999., 2., 999., 0], [999., 4., 3., 999.]], requires_grad=True)
    baseline = torch.zeros(4, 4, requires_grad=True)
    pool = SourceFeatures(baseline, 1., 2., right_window=4)
    future, past = pool.pools(hidden, attention, prefix_length=1)
    expected_future = torch.stack(((2 * hidden[1] + 4 * hidden[2]) / 8,
                                   3 * hidden[2] / 4, torch.zeros(2)))
    expected_past = torch.stack((torch.zeros(2), 2 * hidden[0] / 4,
                                 (4 * hidden[0] + 3 * hidden[1]) / 11))
    torch.testing.assert_close(future, expected_future)
    torch.testing.assert_close(past, expected_past)
    output = pool(hidden, attention, prefix_length=1)
    torch.testing.assert_close(output[:, :2], hidden.detach())
    torch.testing.assert_close(output[:, 2:4], torch.tensor([[5., 8.], [7., 11.], [0., 0.]]))
    output.sum().backward()
    assert hidden.grad is None and attention.grad is None and baseline.grad is None
    assert pool.rho_forward.grad.abs() > 0 and pool.rho_backward.grad.abs() > 0


def test_baseline_relu_and_empty_eligible_sets_have_exact_zero():
    pool = SourceFeatures(torch.ones(3, 3), .2, .3)
    output = pool(torch.ones(3, 2), torch.ones(3, 3))
    assert torch.count_nonzero(output[:, 4:]) == 0
    single = SourceFeatures(torch.zeros(1, 1), 1.)(torch.ones(1, 2), torch.ones(1, 1))
    assert torch.count_nonzero(single[:, 2:]) == 0
    assert SourceFeatures(torch.zeros(1, 1), 1.)(torch.empty(0, 2), torch.empty(0, 0)).shape == (0, 8)


def test_successor_is_input_only_detached_and_never_crosses_blocks():
    embeddings = torch.arange(12.).reshape(4, 3).requires_grad_()
    shifted = successor_embeddings(embeddings)
    torch.testing.assert_close(shifted[:-1], embeddings[1:])
    assert torch.count_nonzero(shifted[-1]) == 0 and not shifted.requires_grad
    assert successor_embeddings(torch.empty(0, 3)).shape == (0, 3)
