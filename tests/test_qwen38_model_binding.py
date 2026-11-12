"""CPU tests of the actual call binding and optional native adapter boundary.

TinyMcore has the audited forward signature and four-stream PLE layout. It is
deliberately a tiny fixture, not Qwen3.8 weights, native kernels or a GPU run.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from looped_delta_ngram.train.qwen38.backend import NativeForwardFrame
from looped_delta_ngram.train.qwen38.fusion import (
    ScopedUnigramFusion, UnigramFusionConfig, UnigramResidualFusion,
)
from looped_delta_ngram.train.qwen38.model_binding import (
    Qwen38ModelBinding, discover_qwen38_modules,
)
from looped_delta_ngram.train.qwen38.native_bridge import NativeSourceEncoder, build_native_read_batch
from looped_delta_ngram.train.qwen38.state import ActiveRowBank


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class TinyEmbedding(nn.Module):
    def __init__(self, host=False):
        super().__init__()
        self.cpu_offload, self.ngram_size, self.heads_per_ngram = host, 3, 8
        self.register_buffer("ngram_heads_offsets", torch.arange(16) * 4)
        self.register_buffer("ngram_heads_vocab_sizes", torch.full((16,), 4))
        table = torch.randn(64, 160) * .05
        self.register_buffer("table", table)
        self.ngram_embedding = nn.Embedding.from_pretrained(table.clone(), freeze=True)

    def _host_lookup(self, native_ids):
        return self.table[native_ids].flatten(-2)

    def forward(self, input_ids):
        native_ids = input_ids[..., None].remainder(4) + self.ngram_heads_offsets
        return (self._host_lookup(native_ids) if self.cpu_offload else
                self.ngram_embedding(native_ids).flatten(-2))


class TinyFourStreamPLE(nn.Module):
    hidden_size, hc_count = 2560, 4

    def __init__(self, host=False):
        super().__init__()
        self.ple_embedding = TinyEmbedding(host)

    def compute(self, hidden_states, input_ids):
        values = self.ple_embedding(input_ids)
        return values.repeat(1, 1, 4) * .3 + hidden_states * .01

    def forward(self, hidden_states, input_ids, packed_seq_params=None):
        assert packed_seq_params is None
        return self.compute(hidden_states.transpose(0, 1), input_ids).transpose(0, 1).contiguous()


class TinyLayer(nn.Module):
    def __init__(self, number, host=False):
        super().__init__()
        self.layer_number = number
        self.ple = TinyFourStreamPLE(host) if number == 2 else None

    def forward(self, hidden_states, **kwargs):
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(
                hidden_states, kwargs["input_ids"], kwargs.get("packed_seq_params"))
        return hidden_states, None


class TinyOutputLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(2560, 4, bias=False)
        self.calls = 0

    def forward(self, hidden_states, weight=None, runtime_gather_output=None):
        self.calls += 1
        return self.projection(hidden_states), None


class TinyMcore(nn.Module):
    def __init__(self, host=False):
        super().__init__()
        self.config = SimpleNamespace(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
            context_parallel_size=1, expert_model_parallel_size=1, sequence_parallel=False,
            hidden_size=2560, hc_count=4, ple_layer_ids=[2], task_type="causal_lm",
            recompute_granularity=None, recompute_method=None, mtp_num_layers=None)
        self.pre_process = self.post_process = True
        self.mtp_process = False
        self.embedding = nn.Embedding(4, 2560)
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([TinyLayer(1), TinyLayer(2, host)])
        self.output_layer = TinyOutputLayer()
        self.last_call, self.last_logits, self.output_override = None, None, None

    # Signature matches the cached mcore_bridge.model.gpt_model.GPTModel.
    def forward(self, input_ids, position_ids, attention_mask=None, decoder_input=None,
                labels=None, inference_context=None, packed_seq_params=None,
                extra_block_kwargs=None, runtime_gather_output=None, *, inference_params=None,
                loss_mask=None):
        assert all(v is None for v in (decoder_input, inference_context, packed_seq_params,
                                       extra_block_kwargs, runtime_gather_output, inference_params, loss_mask))
        self.last_call = {"input_ids": input_ids, "position_ids": position_ids,
                          "attention_mask": attention_mask, "labels": labels}
        hidden = self.embedding(input_ids).repeat(1, 1, 4).transpose(0, 1)
        for layer in self.decoder.layers:
            hidden, _ = layer(hidden, input_ids=input_ids, attention_mask=attention_mask)
        hidden = hidden.reshape(*hidden.shape[:2], 4, 2560).mean(2)
        # Small causal decoder mix makes an earlier addressed token influence
        # later CE, without implementing or claiming the native backbone.
        allowed = (~attention_mask[0, 0]).to(hidden.dtype)
        allowed = allowed / allowed.sum(-1, keepdim=True)
        hidden = torch.einsum("ts,sbh->tbh", allowed, hidden)
        logits, _ = self.output_layer(hidden, weight=None, runtime_gather_output=None)
        self.last_logits = logits.detach().transpose(0, 1).contiguous()
        if labels is None:
            return logits.transpose(0, 1).contiguous()
        if self.output_override is not None:
            return self.output_override(logits, labels)
        loss = F.cross_entropy(logits.transpose(0, 1).reshape(-1, 4), labels.flatten(),
                               reduction="none", ignore_index=-100).reshape_as(labels)
        # The reference filters native CE by labels. Native ignored values
        # need not already be zero; the binding must not count them.
        return loss + 13. * labels.eq(-100)


def make_frame(*, source=False):
    ids = torch.tensor([[0, 1, 2, 3]])
    present = torch.ones_like(ids, dtype=torch.bool)
    addressed = torch.tensor([[False, True, True, True]])
    labels = None if source else torch.tensor([[1, -100, 3, 0]])
    writes = addressed.clone() if source else torch.zeros_like(present)
    return NativeForwardFrame(ids, present, addressed, labels, writes, writes.clone(), 9)


def make_binding(*, host=False):
    torch.manual_seed(402)
    model = TinyMcore(host).requires_grad_(False).eval()
    _, ple, _ = discover_qwen38_modules(model)
    fusion = UnigramResidualFusion(UnigramFusionConfig("broadcast", "sigmoid",
        (.2, .3, .4, .5), None, "float32"))
    scope = ScopedUnigramFusion(ple, fusion)
    return model, fusion, scope, Qwen38ModelBinding(model, scope)


def test_discovers_global_layer_number_through_wrapper_without_registering_backbone():
    model, fusion, scope, _ = make_binding()
    model.decoder.layers = nn.ModuleList(list(reversed(model.decoder.layers)))
    wrapper = nn.Module()
    wrapper.module = model
    wrapper.eval()
    binding = Qwen38ModelBinding(wrapper, scope)
    assert binding.language_model is model
    assert binding.ple_module is model.decoder.layers[0].ple
    assert binding.output_layer is model.output_layer
    assert not isinstance(binding, nn.Module) and not hasattr(binding, "state_dict")
    assert not set(map(id, model.parameters())) & set(map(id, fusion.parameters()))


@pytest.mark.parametrize("problem", ["missing", "duplicate", "other_ple", "bad_ple", "head", "cycle"])
def test_discovery_rejects_ambiguous_or_incompatible_sites(problem):
    model, _, _, _ = make_binding()
    if problem == "missing":
        model.decoder.layers[1].layer_number = 3
    elif problem == "duplicate":
        model.decoder.layers[0].layer_number = 2
    elif problem == "other_ple":
        model.decoder.layers[0].ple = TinyFourStreamPLE()
    elif problem == "bad_ple":
        model.decoder.layers[1].ple.hc_count = 2
    elif problem == "head":
        model.output_layer = None
    else:
        model = nn.Module()
        object.__setattr__(model, "module", model)
    with pytest.raises(ValueError):
        discover_qwen38_modules(model)


def test_query_passes_shifted_labels_once_causal_positions_and_addressed_unigram_graph():
    model, fusion, scope, binding = make_binding()
    frame = make_frame()
    unigram = torch.randn(1, 4, 2560, requires_grad=True)
    original_state = {name: value.clone() for name, value in model.state_dict().items()}
    output = binding.query_forward(frame, unigram)
    assert model.last_call["labels"] is frame.labels
    assert model.last_call["input_ids"] is frame.input_ids
    assert model.last_call["position_ids"].tolist() == [[0, 1, 2, 3]]
    torch.testing.assert_close(model.last_call["attention_mask"],
        torch.ones(1, 1, 4, 4, dtype=torch.bool).triu(1))
    expected = F.cross_entropy(model.last_logits.flatten(0, 1), frame.labels.flatten(),
                               reduction="none", ignore_index=-100).reshape(1, 4)
    torch.testing.assert_close(output, expected)
    assert output.shape == (1, 4) and output.dtype == torch.float32 and output[0, 1] == 0
    output.sum().backward()
    assert unigram.grad[0, 0].count_nonzero() == 0
    assert unigram.grad[0, 1:].count_nonzero() > 0
    assert fusion.gate_logits.grad.count_nonzero() > 0
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original_state[name], rtol=0, atol=0)
    assert not binding.ple_module._forward_hooks and not scope._running


def test_source_stop_signal_propagates_unchanged_and_hook_cleanup_allows_next_query():
    model, fusion, scope, binding = make_binding()
    signal = RuntimeError("source pre-head stop")
    captured = []
    def before_head(module, args):
        captured.append(args[0])
        raise signal
    handle = binding.output_layer.register_forward_pre_hook(before_head)
    unigram = torch.randn(1, 4, 2560, requires_grad=True)
    try:
        with pytest.raises(RuntimeError) as error:
            binding.source_forward(make_frame(source=True), unigram)
        assert error.value is signal
    finally:
        handle.remove()
    assert model.output_layer.calls == 0 and model.last_call["labels"] is None
    assert captured[0].shape == (4, 1, 2560) and not captured[0].requires_grad
    assert not binding.ple_module._forward_hooks and not scope._running
    assert unigram.grad is None and fusion.gate_logits.grad is None
    assert binding.query_forward(make_frame(), unigram).shape == (1, 4)


@pytest.mark.parametrize("key,value", [
    ("tensor_model_parallel_size", 2), ("pipeline_model_parallel_size", 2),
    ("context_parallel_size", 2), ("expert_model_parallel_size", 2),
    ("expert_tensor_parallel_size", 2), ("virtual_pipeline_model_parallel_size", 2),
    ("sequence_parallel", True), ("recompute_granularity", "full"),
    ("recompute_granularity", "selective"), ("recompute_method", "uniform"),
    ("recompute_activations", True), ("gradient_checkpointing", True),
    ("packed_sequence", True), ("packed_sequences", True), ("packing", True),
    ("padding_free", True), ("packed_seq_params", object()), ("mtp_num_layers", 1),
    ("enable_cuda_graph", True), ("cuda_graph_impl", "local"),
    ("task_type", "embedding"), ("ple_layer_ids", [1]),
])
def test_unsupported_modes_fail_before_forward_and_installing_hooks(key, value):
    model, _, scope, binding = make_binding()
    setattr(model.config, key, value)
    with pytest.raises(ValueError):
        binding.query_forward(make_frame(), torch.zeros(1, 4, 2560))
    assert model.last_call is None and not binding.ple_module._forward_hooks
    with pytest.raises(ValueError):
        Qwen38ModelBinding(model, scope)


@pytest.mark.parametrize("change", ["train", "submodule_train", "unfreeze", "pre", "post", "mtp", "scope",
                                    "layer_recompute", "head_replaced"])
def test_binding_rechecks_frozen_eval_complete_model_and_scope_identity(change):
    model, _, scope, binding = make_binding()
    if change == "train":
        model.train()
    elif change == "submodule_train":
        model.output_layer.train()
    elif change == "unfreeze":
        next(model.parameters()).requires_grad_(True)
    elif change == "pre":
        model.pre_process = False
    elif change == "post":
        model.post_process = False
    elif change == "mtp":
        model.mtp_process = True
    elif change == "scope":
        scope.ple_module = TinyFourStreamPLE()
    elif change == "layer_recompute":
        model.decoder.layers[0].recompute_mlp = True
    else:
        model.output_layer = TinyOutputLayer().requires_grad_(False).eval()
    with pytest.raises(ValueError):
        binding.query_forward(make_frame(), torch.zeros(1, 4, 2560))
    assert model.last_call is None


def test_invalid_frames_and_reduced_or_nonfinite_outputs_fail_with_cleanup():
    model, _, scope, binding = make_binding()
    frame, uni = make_frame(), torch.zeros(1, 4, 2560)
    bad_frames = [replace(frame, labels=None), replace(frame, labels=frame.labels.float()),
        replace(frame, input_ids=frame.input_ids.expand(2, -1)),
        replace(frame, attention_mask=torch.tensor([[True, True, True, False]])),
        replace(frame, address_mask=frame.address_mask.float())]
    for invalid in bad_frames:
        with pytest.raises(ValueError):
            binding.query_forward(invalid, uni)
    with pytest.raises(ValueError, match="labels=None"):
        binding.source_forward(frame, uni)
    with torch.no_grad(), pytest.raises(RuntimeError, match="autograd"):
        binding.query_forward(frame, uni)
    for override in (lambda logits, labels: logits.sum(),
                     lambda logits, labels: torch.full_like(labels, float("nan"), dtype=torch.float32)):
        model.output_override = override
        with pytest.raises(ValueError):
            binding.query_forward(frame, uni)
        assert not binding.ple_module._forward_hooks and not scope._running
    # Ignore labels are filtered as in the reference, not included in finiteness
    # or reduction. This remains a graph-connected zero for an empty target set.
    model.output_override = None
    empty = replace(frame, labels=torch.full_like(frame.labels, -100))
    uni = uni.requires_grad_()
    loss = binding.query_forward(empty, uni)
    loss.sum().backward()
    assert loss.shape == (1, 4) and loss.count_nonzero() == 0 and uni.grad.count_nonzero() == 0


@pytest.mark.parametrize("host", [False, True])
def test_optional_real_adapter_source_capture_and_native_plus_unigram_gradients(host):
    native = pytest.importorskip("delta_ngram.qwen38_native")
    adapters = pytest.importorskip("delta_ngram.qwen38_adapter")
    model, fusion, scope, binding = make_binding(host=host)
    layout = native.Qwen38PLELayout(tuple(i * 4 for i in range(16)), (4,) * 16)
    frame, owners = make_frame(source=True), torch.tensor([9])
    delta = torch.randn(64, 160, requires_grad=True)
    bank = ActiveRowBank(torch.full((64,), 9), torch.arange(1, 65), delta,
                         torch.ones(64, dtype=torch.long), binding.ple_module.ple_embedding.table.clone())
    masks = torch.full((64,), .4, requires_grad=True)
    uni = torch.randn(1, 4, 2560, requires_grad=True)
    with adapters.Qwen38NativePLEAdapter(binding.ple_module, layout) as adapter:
        installed = dict(binding.ple_module._forward_hooks)
        source = NativeSourceEncoder(adapter, binding.output_layer)
        observation = source.encode(lambda: binding.source_forward(frame, uni),
            input_ids=frame.input_ids, valid_mask=frame.address_mask, write_mask=frame.write_mask,
            owner_ids=owners, bank=bank, masks=masks)
        assert observation.hidden.shape == (1, 4, 2560) and not observation.hidden.requires_grad
        assert model.output_layer.calls == 0 and not model.output_layer._forward_pre_hooks
        assert binding.ple_module._forward_hooks == installed and not scope._running
        assert delta.grad is None and uni.grad is None
        torch.testing.assert_close(observation.base.base_rows,
            binding.ple_module.ple_embedding.table[observation.base.native_ids], rtol=0, atol=0)
        query = make_frame()
        read = build_native_read_batch(bank, masks, owners, layout, detach=False)
        losses, _ = adapter.run_native(lambda: binding.query_forward(query, uni),
            input_ids=query.input_ids, valid_mask=query.address_mask, owner_ids=read.local_owner_ids,
            mode="query", state=read.state)
        losses.sum().backward()
        assert binding.ple_module._forward_hooks == installed and adapter._read.get() is None
    assert losses.shape == (1, 4) and losses[0, 1] == 0
    assert delta.grad.count_nonzero() > 0 and masks.grad.count_nonzero() > 0
    assert uni.grad[0, 0].count_nonzero() == 0 and uni.grad[0, 1:].count_nonzero() > 0
    assert fusion.gate_logits.grad.count_nonzero() > 0
    assert all(p.grad is None for p in model.parameters())
    assert not binding.ple_module._forward_hooks and not model.output_layer._forward_pre_hooks
