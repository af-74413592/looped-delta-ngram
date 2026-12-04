import pytest
import torch

from looped_delta_ngram.qwen8b.bucket_delta.attention import ShortConv, ShortConvState


def test_lag_order_first_token_and_zero_padding_match_equation():
    conv = ShortConv(3).double()
    with torch.no_grad():
        conv.weight.copy_(torch.arange(1, 19).reshape(3, 6))
    u = torch.randn(11, 3, generator=torch.Generator().manual_seed(71), dtype=torch.float64)
    whole, state = conv(u)
    expected = [conv.weight.sum(-1) * u[0]]
    for t in range(1, len(u)):
        expected.append(sum(conv.weight[:, lag-1] * u[t-lag] for lag in range(1, min(t, 6)+1)))
    torch.testing.assert_close(whole, torch.stack(expected), rtol=0, atol=0)
    assert torch.equal(state.history, u[-6:])
    for t in (1, 5, 7):
        altered = u.clone()
        altered[t:] *= 3
        assert torch.equal(conv(altered)[0][:t+1], whole[:t+1])


@pytest.mark.parametrize("count", [1, 2, 6, 7, 128, 257])
def test_cache_and_gradients_across_every_boundary(count):
    conv = ShortConv(8)
    with torch.no_grad():
        conv.weight.normal_()
    u = torch.randn(count, 8, requires_grad=True)
    full, prefill = conv(u)
    state, output = None, []
    for token in u.split(1):
        current, state = conv(token, state)
        output.append(current)
    actual = torch.cat(output)
    assert torch.equal(actual, full)
    assert torch.equal(state.history, prefill.history)
    assert state.history.untyped_storage().nbytes() == min(6, count) * 8 * 4
    assert prefill.history.untyped_storage().nbytes() == min(6, count) * 8 * 4
    probe = torch.randn_like(full)
    expected_grads = torch.autograd.grad((full * probe).sum(), (u, conv.weight))
    actual_grads = torch.autograd.grad((actual * probe).sum(), (u, conv.weight))
    for left, right in zip(actual_grads, expected_grads):
        torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-5)


def test_empty_cache_and_empty_chunks():
    conv = ShortConv(4)
    assert torch.equal(conv.weight, torch.full((4,6), 1/6))
    u = torch.randn(2, 4)
    empty, cache = conv(u[:0])
    assert empty.shape == cache.history.shape == (0, 4)
    actual, cache = conv(u, cache)
    assert torch.equal(actual, conv(u)[0])
    assert conv(u[:0], cache)[1] is cache
    with pytest.raises(ValueError, match="incompatible"):
        conv(u, ShortConvState(torch.zeros(7, 4)))
