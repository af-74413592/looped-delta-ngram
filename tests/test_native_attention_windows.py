"""CPU regression for TE's unbounded-window metadata at the capture boundary."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from looped_delta_ngram.qwen38.mean_slot.source_features import (
    NativeAttentionContract,
    NativeAttentionSite,
    NativeAttentionSumCapture,
)


class _AttentionBackend(nn.Module):
    def __init__(self):
        super().__init__()
        self.window_size = None
        self.config = SimpleNamespace(window_size=None)

    def forward(self, query, key, value, attention_mask, attn_mask_type):
        q = query.permute(1, 2, 0, 3)
        k = key.permute(1, 2, 0, 3).repeat_interleave(2, dim=1)
        v = value.permute(1, 2, 0, 3).repeat_interleave(2, dim=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * .5
        length = query.shape[0]
        blocked = torch.ones(length, length, dtype=torch.bool).triu(1)
        if attention_mask is not None:
            blocked = blocked | attention_mask
        window = self.window_size if self.config.window_size is None else self.config.window_size
        if window is not None:
            distance = torch.arange(length)[None, :] - torch.arange(length)[:, None]
            left, right = window
            if left >= 0:
                blocked = blocked | (distance < -left)
            if right >= 0:
                blocked = blocked | (distance > right)
        self.probabilities = scores.masked_fill(blocked, -torch.inf).softmax(-1, dtype=torch.float32)
        return torch.matmul(self.probabilities, v).permute(2, 0, 1, 3)


class _CoreAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.softmax_scale = .5
        self.window_size = None
        self.config = SimpleNamespace(window_size=None)
        # Native capture hooks the outer core, while begin() also checks this child.
        self.backend = _AttentionBackend()

    def forward(self, query, key, value, attention_mask=None, attn_mask_type='causal'):
        return self.backend(query, key, value, attention_mask, attn_mask_type)


class _CaptureModel(nn.Module):
    def __init__(self, mask_type):
        super().__init__()
        self.layer = nn.Module()
        self.layer.self_attention = nn.Module()
        self.layer.self_attention.core_attention = _CoreAttention()
        generator = torch.Generator().manual_seed(71)
        self.register_buffer('query', torch.randn(4, 1, 4, 4, generator=generator))
        self.register_buffer('key', torch.randn(4, 1, 2, 4, generator=generator))
        self.register_buffer('value', torch.randn(4, 1, 2, 4, generator=generator))
        self.mask_type = mask_type
        self.eval()

    def forward(self, input_ids):
        mask = None
        if self.mask_type == 'arbitrary':
            mask = torch.ones(1, 1, 4, 4, dtype=torch.bool).triu(1)
            mask[:, :, 3, 0] = True
        return self.layer.self_attention.core_attention(
            self.query, self.key, self.value, attention_mask=mask, attn_mask_type=self.mask_type)


def _capture(model):
    contract = NativeAttentionContract(
        (NativeAttentionSite('layer.self_attention', 4, 2, 4, .5),), (), 'a' * 64)
    capture = NativeAttentionSumCapture(model, contract)
    try:
        with torch.no_grad():
            capture.begin()
            output = model(torch.tensor([[1, 2, 3, 4]]))
            observed = capture.end()
        return output, observed
    finally:
        capture.close()


def _window_owner(model, location):
    core = model.layer.self_attention.core_attention
    return {'core': core, 'core_config': core.config, 'nested': core.backend,
            'nested_config': core.backend.config}[location]


@pytest.mark.parametrize('location', ('core', 'core_config', 'nested', 'nested_config'))
@pytest.mark.parametrize('mask_type', ('causal', 'arbitrary'))
@pytest.mark.parametrize('window', ((-1, -1), (-1, 0)))
def test_unbounded_window_sentinels_preserve_native_capture(location, mask_type, window):
    baseline = _CaptureModel(mask_type)
    expected_output, expected_attention = _capture(baseline)
    model = _CaptureModel(mask_type)
    owner = _window_owner(model, location)
    owner.window_size = window
    output, attention = _capture(model)
    torch.testing.assert_close(output, expected_output, atol=0, rtol=0)
    torch.testing.assert_close(attention, expected_attention, atol=0, rtol=0)
    torch.testing.assert_close(attention, model.layer.self_attention.core_attention.backend.probabilities.sum(1),
                               atol=0, rtol=0)
    assert owner.window_size is window
    assert not model._forward_pre_hooks
    assert not model.layer.self_attention.core_attention._forward_pre_hooks


@pytest.mark.parametrize('location', ('core', 'core_config', 'nested', 'nested_config'))
@pytest.mark.parametrize('window', (
    (0, 0), (128, 0), (128, 128), (-1, 128), (-2, 0), (-1, -2),
    True, False, 0, -1, (-1, False), (-1, True), (False, -1),
    (-1.0, 0), (-1, 0.0), [-1, -1], [-1, 0], (), (-1,), (-1, 0, 0), '(-1, 0)',
))
def test_capture_rejects_finite_or_malformed_windows(location, window):
    model = _CaptureModel('causal')
    _window_owner(model, location).window_size = window
    with pytest.raises(ValueError, match='unsupported native attention capture option: window_size'):
        _capture(model)


@pytest.mark.parametrize('name,value', (
    ('sequence_parallel', True), ('checkpoint_core_attention', True), ('qk_clip', True),
    ('apply_query_key_layer_scaling', True), ('recompute_activations', True),
    ('gradient_checkpointing', True), ('enable_cuda_graph', True),
    ('recompute_granularity', 'full'), ('recompute_method', 'uniform'),
))
def test_unbounded_window_does_not_relax_other_execution_guards(name, value):
    model = _CaptureModel('causal')
    owner = model.layer.self_attention.core_attention.backend
    owner.window_size = (-1, -1)
    setattr(owner, name, value)
    with pytest.raises(ValueError, match='unsupported native attention capture option: ' + name):
        _capture(model)
