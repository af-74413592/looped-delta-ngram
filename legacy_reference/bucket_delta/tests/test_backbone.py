import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import Qwen3Config, Qwen3ForCausalLM
from bucket_delta.backbone import FrozenQwen


@pytest.fixture
def adapter():
    with torch.random.fork_rng():
        torch.manual_seed(17)
        config = Qwen3Config(vocab_size=41, hidden_size=16, intermediate_size=32,
                            num_hidden_layers=2, num_attention_heads=2,
                            num_key_value_heads=1, head_dim=8,
                            max_position_embeddings=128, eos_token_id=2,
                            attention_dropout=0.0)
        config._attn_implementation = "sdpa"
        return FrozenQwen(Qwen3ForCausalLM(config))


def hook_count(model):
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


def test_zero_injection_native_parity_and_freezing(adapter):
    ids = [3, 5, 9, 12]
    adapter.train()
    assert not adapter.base.training
    assert not any(p.requires_grad for p in adapter.base.parameters())
    with torch.no_grad():
        native = adapter.base.model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
        actual = adapter(ids, lambda hidden: torch.zeros_like(hidden)).hidden
    torch.testing.assert_close(actual, native, atol=0, rtol=0)
    assert adapter.embeddings(ids).shape == (4, 16)
    assert adapter.logits(actual).shape == (4, 41)


def test_injection_gradient_through_frozen_backbone(adapter):
    residual = torch.nn.Parameter(torch.zeros(4, 16))
    output = adapter([3, 5, 9, 12], lambda hidden: residual)
    loss = adapter.logits(output.hidden).square().sum()
    loss.backward()
    assert residual.grad is not None and residual.grad.norm() > 0
    assert all(p.grad is None for p in adapter.base.parameters())


def test_capture_all_layers_native_eager_reference(adapter):
    ids = [3, 5, 9, 12]
    before = hook_count(adapter.base)
    with torch.no_grad():
        result = adapter(ids, capture_attention=True)
    assert hook_count(adapter.base) == before
    assert result.attention_sum.shape == (4, 4)
    assert result.attention_sum.dtype == torch.float32
    torch.testing.assert_close(result.attention_sum.sum(-1), torch.full((4,), 4.0))
    assert result.attention_sum.triu(1).count_nonzero() == 0
    # Observe the actual eager probabilities, a separate computation from the
    # normalized-Q/K observer used with the normal SDPA model.
    adapter.base.config._attn_implementation = "eager"
    actual = []
    handles = [layer.self_attn.register_forward_hook(
        lambda module, args, output: actual.append(output[1].detach().float().sum(1)[0]))
        for layer in adapter.base.model.layers]
    try:
        with torch.no_grad():
            adapter(ids)
    finally:
        for handle in handles:
            handle.remove()
        adapter.base.config._attn_implementation = "sdpa"
    torch.testing.assert_close(result.attention_sum, sum(actual), atol=2e-7, rtol=2e-7)


def test_capture_does_not_change_native_hidden(adapter):
    with torch.no_grad():
        baseline = adapter([3, 5, 9]).hidden
        observed = adapter([3, 5, 9], capture_attention=True).hidden
    torch.testing.assert_close(observed, baseline, rtol=0, atol=0)


def test_cached_tokens_and_full_forward_same_injection(adapter):
    ids = [3, 5, 9, 12]
    inject = lambda h: .03 * torch.tanh(h)
    with torch.no_grad():
        whole = adapter(ids, inject).hidden
        cache, chunks = None, []
        for token in ids:
            output = adapter([token], inject, cache=cache, use_cache=True)
            cache = output.cache
            chunks.append(output.hidden)
    torch.testing.assert_close(torch.cat(chunks), whole, atol=5e-6, rtol=5e-6)


def test_cached_causal_shortconv_matches_teacher_forcing(adapter):
    from bucket_delta.config import MemoryConfig
    from bucket_delta.modules import DeltaReader
    config = MemoryConfig(hidden_size=16, writer_width=8, head_dim=4,
                          value_dim=8, key_dim=4, heads=2, cap_max=32., cap_frequency_scale=.32)
    reader = DeltaReader(config)
    with torch.random.fork_rng():
        torch.manual_seed(83)
        matrix = torch.randn(config.state_shape) * .05
    def injector(start, seen, token_ids):
        def apply(hidden):
            directions, gates, pool = reader.query_components(hidden, start)
            means = matrix.new_zeros(len(hidden), config.heads, config.stored_value_dim)
            residual, _ = reader.read(matrix.expand(len(hidden), *matrix.shape), directions,
                                      torch.ones(len(hidden)), torch.ones(len(hidden)),
                                      means=means, gates=gates)
            seen["pool"] = pool
            return residual
        return apply
    with torch.no_grad():
        full = adapter([3, 5, 9, 12], injector(None, {}, [3, 5, 9, 12])).hidden
        pool = cache = None
        parts = []
        for token in [3, 5, 9, 12]:
            seen = {}
            output = adapter([token], injector(pool, seen, [token]), cache=cache, use_cache=True)
            pool, cache = seen["pool"], output.cache
            parts.append(output.hidden)
    torch.testing.assert_close(torch.cat(parts), full, atol=5e-6, rtol=5e-6)


def test_checkpoint_output_and_gradient_equivalence(adapter):
    before = hook_count(adapter.base)
    ids = [3, 5, 9, 12]
    weight = torch.nn.Parameter(torch.randn(16, 16) * .01)
    def inject(hidden):
        return hidden @ weight
    plain = adapter(ids, inject).hidden
    adapter.logits(plain).square().sum().backward()
    expected = weight.grad.clone()
    weight.grad = None
    repeated = adapter(ids, inject, checkpoint=True).hidden
    adapter.logits(repeated).square().sum().backward()
    torch.testing.assert_close(plain, repeated, atol=0, rtol=0)
    torch.testing.assert_close(weight.grad, expected)
    assert hook_count(adapter.base) == before
    assert not adapter._attention_observer.enabled


def test_failed_injector_clears_capture_state_and_keeps_only_persistent_hooks(adapter):
    before = hook_count(adapter.base)
    def fail(hidden):
        raise RuntimeError("deliberate injector failure")
    with torch.no_grad(), pytest.raises(RuntimeError, match="deliberate"):
        adapter([3, 5, 9], fail, capture_attention=True)
    assert hook_count(adapter.base) == before
    assert not adapter._attention_observer.enabled
    assert adapter._attention_observer.total is None and not adapter._attention_observer.pending
    with torch.no_grad():
        assert adapter([3, 5, 9], capture_attention=True).attention_sum is not None


def test_capture_reuses_registered_hooks_and_releases_observations(adapter, monkeypatch):
    original_handles = tuple(adapter._attention_observer.handles)
    assert len(original_handles) == 4 * len(adapter.base.model.layers)
    def registration_forbidden(*args, **kwargs):
        raise AssertionError("source capture must reuse its hooks")
    monkeypatch.setattr(torch.nn.Module, "register_forward_hook", registration_forbidden)
    monkeypatch.setattr(torch.nn.Module, "register_forward_pre_hook", registration_forbidden)
    with torch.no_grad():
        for ids in ([3, 5, 9], [9, 12], [3, 5, 9]):
            result = adapter(ids, capture_attention=True)
            assert result.attention_sum.shape == (len(ids), len(ids))
            assert adapter._attention_observer.total is None
            assert not adapter._attention_observer.enabled
        adapter([3, 5, 9])
    assert tuple(adapter._attention_observer.handles) == original_handles


def test_validation_and_capture_scope(adapter):
    with pytest.raises(ValueError, match="no_grad"):
        adapter([3, 5], capture_attention=True)
    for ids in ([], [[3, 5]], [3.1], [True], [-1], [41]):
        with pytest.raises(ValueError):
            adapter(ids)
    with pytest.raises(ValueError, match="injector"):
        adapter([3, 5], lambda h: torch.zeros(1))
    with pytest.raises(ValueError, match="checkpointing"):
        adapter([3, 5], checkpoint=True, use_cache=True)
    with pytest.raises(ValueError, match="incoming"):
        adapter([3, 5], cache=object())


def test_local_loader_fails_closed_on_wrong_geometry(adapter, tmp_path):
    adapter.base.config.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="geometry"):
        FrozenQwen.from_pretrained(tmp_path)


def test_local_loader_requires_bound_safetensors(adapter, monkeypatch):
    from types import SimpleNamespace
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    calls = {}
    def load_config(path, **kwargs):
        calls["config"] = kwargs
        return adapter.base.config
    def load_tokenizer(path, **kwargs):
        calls["tokenizer"] = kwargs
        return SimpleNamespace(eos_token_id=2)
    def load_model(path, **kwargs):
        calls["model"] = kwargs
        return adapter.base
    monkeypatch.setattr(AutoConfig, "from_pretrained", load_config)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load_model)
    result = FrozenQwen.from_pretrained("unused-local-path", device="cpu", require_8b=False)
    assert result.eos == 2
    assert all(call["local_files_only"] is True for call in calls.values())
    assert calls["model"]["use_safetensors"] is True
    assert calls["model"]["torch_dtype"] == torch.bfloat16
    assert calls["model"]["attn_implementation"] == "sdpa"


def test_bfloat16_attention_keeps_native_qk_and_fp32_probability_sum(adapter):
    adapter.base.to(torch.bfloat16)
    observed = [dict() for _ in adapter.base.model.layers]
    handles = []
    for index, layer in enumerate(adapter.base.model.layers):
        def before(module, args, kwargs, index=index):
            observed[index]["rope"] = tuple(x.detach() for x in kwargs["position_embeddings"])
            observed[index]["mask"] = kwargs.get("attention_mask")
        def q_hook(module, args, output, index=index):
            observed[index]["q"] = output.detach()
        def k_hook(module, args, output, index=index):
            observed[index]["k"] = output.detach()
        handles.extend((layer.self_attn.register_forward_pre_hook(before, with_kwargs=True),
                        layer.self_attn.q_norm.register_forward_hook(q_hook),
                        layer.self_attn.k_norm.register_forward_hook(k_hook)))
    try:
        with torch.no_grad():
            actual = adapter([3, 5, 9, 12], capture_attention=True)
    finally:
        for handle in handles:
            handle.remove()
    native_sums, cast_before_sum, upcast_qk = [], [], []
    for layer, record in zip(adapter.base.model.layers, observed):
        cosine, sine = (part.unsqueeze(1) for part in record["rope"])
        rotate = lambda tensor: torch.cat((-tensor[..., tensor.shape[-1] // 2:],
                                          tensor[..., :tensor.shape[-1] // 2]), dim=-1)
        q, k = record["q"].transpose(1, 2), record["k"].transpose(1, 2)
        assert q.dtype == k.dtype == torch.bfloat16
        q = q * cosine + rotate(q) * sine
        k = k * cosine + rotate(k) * sine
        k = k.repeat_interleave(layer.self_attn.num_key_value_groups, dim=1)
        scores = (q @ k.transpose(-1, -2)) * layer.self_attn.scaling
        wrong_scores = (q.float() @ k.float().transpose(-1, -2)) * layer.self_attn.scaling
        mask = record["mask"]
        if mask is None:
            mask = torch.ones(4, 4, dtype=torch.bool).tril()
        if mask.dtype == torch.bool:
            scores, wrong_scores = scores.masked_fill(~mask, -torch.inf), wrong_scores.masked_fill(~mask, -torch.inf)
        else:
            scores, wrong_scores = scores + mask, wrong_scores + mask
        probabilities = scores.softmax(-1, dtype=torch.float32)
        native_sums.append(probabilities.sum(1)[0])
        cast_before_sum.append(probabilities.bfloat16().float().sum(1)[0])
        upcast_qk.append(wrong_scores.softmax(-1).sum(1)[0])
    torch.testing.assert_close(actual.attention_sum, sum(native_sums), atol=0, rtol=0)
    assert (actual.attention_sum - sum(cast_before_sum)).abs().max() > 1e-5
    assert (actual.attention_sum - sum(upcast_qk)).abs().max() > 1e-5
    assert actual.attention_sum.dtype == actual.hidden.dtype == torch.float32

