"""Bind an already loaded, explicitly frozen native mcore model to training.

This is a plain Python object, not a trainable/checkpointed backbone wrapper.
It uses the audited mcore-bridge GPTModel.forward keyword interface and its
native per-token CE. No weights, CUDA runtime, adapter or distributed schedule
are constructed here. The supplied fusion scope owns only its temporary hook.

The reference's language_model helper lives in an executable runtime-preflight
script, not an importable package API. Resolution below mirrors its transparent
module/language_model traversal and additionally validates the exact PLE site.
The reference forward passes already-shifted labels (including -100) unchanged
and selects labels != -100 afterward. We preserve this convention, returning
zero at ignored positions without shifting or reducing native CE.
"""
from __future__ import annotations
from typing import Any
import torch
from torch import Tensor, nn
from .backend import NativeForwardFrame

def discover_qwen38_modules(model: nn.Module) -> tuple[nn.Module, nn.Module, nn.Module]:
    """Return (language_model, second-layer PLE, output_layer) by public identity.

    ``layer_number`` is the global, one-based layer number, not a list index.
    Transparent ``module``/``language_model`` wrappers are accepted; pipeline
    model lists, cycles, missing or duplicate sites are rejected.
    """
    if not isinstance(model, nn.Module):
        raise TypeError('model must be one already loaded native nn.Module')
    language_model, seen = (model, set())
    while not (hasattr(language_model, 'decoder') and hasattr(language_model, 'output_layer')):
        if id(language_model) in seen:
            raise ValueError('cycle resolving the native language model')
        seen.add(id(language_model))
        language_model = getattr(language_model, 'module', getattr(language_model, 'language_model', None))
        if not isinstance(language_model, nn.Module):
            raise ValueError('cannot locate the native decoder and output_layer')
    layers = getattr(language_model.decoder, 'layers', None)
    if not isinstance(layers, (nn.ModuleList, list, tuple)) or not layers:
        raise ValueError('native decoder must expose nonempty layers')
    matches = [layer for layer in layers if getattr(layer, 'layer_number', None) == 2]
    if len(matches) != 1:
        raise ValueError('native decoder must contain exactly one layer_number == 2')
    ple, head = (getattr(matches[0], 'ple', None), language_model.output_layer)
    if not isinstance(ple, nn.Module) or not isinstance(head, nn.Module):
        raise ValueError('second-layer PLE and output_layer must be native nn.Modules')
    if getattr(ple, 'hidden_size', None) != 2560 or getattr(ple, 'hc_count', None) != 4 or (not isinstance(getattr(ple, 'ple_embedding', None), nn.Module)) or (not callable(getattr(ple, 'compute', None))):
        raise ValueError('second-layer PLE must expose the audited 2560-wide four-stream interface')
    if any((getattr(layer, 'ple', None) is not None and layer is not matches[0] for layer in layers)):
        raise ValueError('only the native second-layer PLE is supported')
    return (language_model, ple, head)

def _supported_config(config) -> None:
    if config is None:
        raise ValueError('native model must expose its execution config')
    for name in ('tensor_model_parallel_size', 'pipeline_model_parallel_size', 'context_parallel_size'):
        if type(getattr(config, name, None)) is not int or getattr(config, name) != 1:
            raise ValueError(f'unsupported {name}: this binding requires TP1/PP1/CP1')
    if getattr(config, 'expert_model_parallel_size', 1) not in (1, 4):
        raise ValueError('expert parallel size must be one or four')
    for name in ('expert_tensor_parallel_size', 'virtual_pipeline_model_parallel_size'):
        if getattr(config, name, None) not in (None, 1):
            raise ValueError(f'unsupported {name}')
    if getattr(config, 'sequence_parallel', None) is not False:
        raise ValueError('sequence_parallel must explicitly be disabled')
    if getattr(config, 'hidden_size', None) != 2560 or getattr(config, 'hc_count', None) != 4 or tuple(getattr(config, 'ple_layer_ids', ()) or ()) != (2,):
        raise ValueError('config must describe the audited 2560-wide four-stream second-layer PLE')
    if getattr(config, 'task_type', None) != 'causal_lm':
        raise ValueError('only native causal_lm per-token CE is supported')
    for name in ('recompute_granularity', 'recompute_method'):
        if getattr(config, name, None) is not None:
            raise ValueError(f'unsupported {name}: scoped reads cannot be replayed after forward')
    for name in ('recompute_activations', 'checkpoint_activations', 'gradient_checkpointing', 'packed_sequence', 'packed_sequences', 'packing', 'padding_free', 'enable_cuda_graph'):
        if getattr(config, name, False):
            raise ValueError(f'unsupported {name}')
    if getattr(config, 'packed_seq_params', None) is not None:
        raise ValueError('packed_seq_params are unsupported')
    if getattr(config, 'cuda_graph_impl', 'none') not in (None, 'none'):
        raise ValueError('cuda_graph_impl is unsupported by scoped reads')
    if getattr(config, 'mtp_num_layers', None) not in (None, 0):
        raise ValueError('MTP is unsupported')

class Qwen38ModelBinding:
    """Model callbacks for NativeTrainingBackend, with separately owned fusion.

    First call ``discover_qwen38_modules(model)`` to construct the fusion scope
    on the returned PLE. The caller must already have called requires_grad_(False)
    and eval() on the model; this binding checks but never changes these flags.
    The fusion's trainable parameters stay outside the frozen model and should
    be optimized/checkpointed independently.

    Unpacked [B,T] lanes with contiguous real prefixes and optional right padding
    are accepted. Each lane starts positions at zero and supplies a boolean
    [B,1,T,T] causal mask, with True meaning blocked. No inference/KV state or
    packed parameters are passed.
    Source calls run without gradients and let the encoder's pre-head stop
    exception escape unchanged, so the fusion scope always performs cleanup.
    Query calls retain autograd and return native floating [B,T] token losses.
    """

    def __init__(self, model: nn.Module, fusion_scope) -> None:
        language_model, ple, head = discover_qwen38_modules(model)
        if not callable(getattr(fusion_scope, 'run', None)):
            raise TypeError('fusion_scope must expose run(model_call, *, unigram, valid_mask)')
        if getattr(fusion_scope, 'ple_module', None) is not ple:
            raise ValueError("fusion scope must bind this model's second-layer PLE")
        self.model, self.language_model = (model, language_model)
        self.ple_module, self.output_layer, self.fusion_scope = (ple, head, fusion_scope)
        self._validate_model()

    def _validate_model(self) -> None:
        current = discover_qwen38_modules(self.model)
        if any((actual is not expected for actual, expected in zip(current, (self.language_model, self.ple_module, self.output_layer)))):
            raise ValueError('bound native module identity changed')
        if getattr(self.fusion_scope, 'ple_module', None) is not self.ple_module:
            raise ValueError('fusion scope PLE binding changed')
        _supported_config(getattr(self.language_model, 'config', None))
        for module in self.model.modules():
            if module.training:
                raise ValueError('native model and all submodules must already be in eval mode')
            config = getattr(module, 'config', None)
            if config is not None and config is not self.language_model.config:
                _supported_config(config)
            for name in ('gradient_checkpointing', 'checkpoint_activations', 'recompute_activations', 'recompute_input_layernorm', 'recompute_pre_mlp_layernorm', 'recompute_mlp', 'checkpoint_core_attention'):
                if getattr(module, name, False):
                    raise ValueError(f'unsupported native module {name}')
        if any((parameter.requires_grad for parameter in self.model.parameters())):
            raise ValueError('all native model parameters must already be frozen')
        if getattr(self.language_model, 'pre_process', None) is not True or getattr(self.language_model, 'post_process', None) is not True:
            raise ValueError('a complete native model with pre_process and post_process is required')
        if getattr(self.language_model, 'mtp_process', False) or getattr(self.language_model, 'mtp', None) is not None:
            raise ValueError('MTP is unsupported')

    def _inputs(self, frame: NativeForwardFrame, *, query: bool) -> dict[str, Any]:
        self._validate_model()
        if not isinstance(frame, NativeForwardFrame):
            raise TypeError('model callbacks require a NativeForwardFrame')
        ids = frame.input_ids
        if not isinstance(ids, Tensor) or ids.layout != torch.strided or ids.dtype != torch.long or (ids.ndim != 2) or (ids.shape[0] < 1) or (ids.shape[1] < 1) or bool((ids < 0).any()):
            raise ValueError('input_ids must be nonnegative int64 [B,T] with B, T > 0')
        for name in ('attention_mask', 'address_mask', 'write_mask', 'feature_mask'):
            value = getattr(frame, name)
            if not isinstance(value, Tensor) or value.layout != torch.strided or value.dtype != torch.bool or (value.shape != ids.shape) or (value.device != ids.device):
                raise ValueError(f'{name} must be boolean [B,T] on the input device')
        batch, t = ids.shape
        lengths = frame.attention_mask.long().sum(dim=1)
        expected_attention = torch.arange(t, device=ids.device)[None, :] < lengths[:, None]
        if bool((lengths < 1).any()) or int(lengths.max().item()) != t or not torch.equal(frame.attention_mask, expected_attention):
            raise ValueError('only unpadded prefixes with optional right padding are supported')
        if bool((frame.address_mask & ~frame.attention_mask).any()):
            raise ValueError('address_mask cannot include right-padded positions')
        if bool(((frame.write_mask | frame.feature_mask) & ~frame.address_mask).any()):
            raise ValueError('write/feature masks must be subsets of address_mask')
        for name in ('packed_seq_params', 'inference_context', 'inference_params'):
            if getattr(frame, name, None) is not None:
                raise ValueError(f'unsupported frame {name}')
        labels = frame.labels
        if query:
            if not isinstance(labels, Tensor) or labels.layout != torch.strided or labels.dtype != torch.long or (labels.shape != ids.shape) or (labels.device != ids.device) or bool(((labels < 0) & (labels != -100)).any()):
                raise ValueError('query labels must be already-shifted int64 [B,T], with -100 ignored')
            if bool((labels[~frame.attention_mask] != -100).any()):
                raise ValueError('padded query positions must ignore labels with -100')
        elif labels is not None:
            raise ValueError('source frames must have labels=None')
        positions = torch.arange(t, device=ids.device, dtype=torch.long).unsqueeze(0).expand(batch, t).contiguous()
        blocked = torch.ones((t, t), device=ids.device, dtype=torch.bool).triu(1)[None, None].expand(batch, 1, t, t).contiguous()
        return {'input_ids': ids, 'position_ids': positions, 'attention_mask': blocked, 'labels': labels}

    def source_forward(self, frame: NativeForwardFrame, unigram: Tensor):
        inputs = self._inputs(frame, query=False)
        with torch.no_grad():
            return self.fusion_scope.run(lambda: self.model(**inputs), unigram=unigram, valid_mask=frame.address_mask)

    def query_forward(self, frame: NativeForwardFrame, unigram: Tensor) -> Tensor:
        if not frame.inference_only and (not torch.is_grad_enabled() or torch.is_inference_mode_enabled()):
            raise RuntimeError('query_forward must preserve autograd for native and unigram reads')
        inputs = self._inputs(frame, query=True)
        output = self.fusion_scope.run(lambda: self.model(**inputs), unigram=unigram, valid_mask=frame.address_mask)
        if not isinstance(output, Tensor) or output.layout != torch.strided or output.shape != frame.labels.shape or (not output.is_floating_point()) or (output.device != frame.labels.device):
            raise ValueError('native model must return unreduced floating [B,T] CE')
        scored = frame.labels.ne(-100)
        if not bool(torch.isfinite(output.detach()[scored]).all()):
            raise ValueError('native CE contains nonfinite scored-token losses')
        return torch.where(scored, output.float(), 0.0)

    def logits_forward(self, frame: NativeForwardFrame, unigram: Tensor) -> Tensor:
        """Run a complete, unlabelled native forward for greedy inference."""
        if not isinstance(frame, NativeForwardFrame) or frame.inference_only is not True or frame.labels is not None:
            raise ValueError('logits_forward requires an explicit unlabelled inference frame')
        if torch.is_grad_enabled():
            raise RuntimeError('logits_forward requires disabled autograd')
        inputs = self._inputs(frame, query=False)
        batch, length = frame.input_ids.shape
        captured_head: list[Tensor] = []
        hook = None
        if batch == length and batch > 1:
            def _capture_head(module, args, head_output):
                value = head_output[0] if isinstance(head_output, tuple) else head_output
                if isinstance(value, Tensor):
                    captured_head.append(value.detach())
            hook = self.output_layer.register_forward_hook(_capture_head)
        try:
            output = self.fusion_scope.run(lambda: self.model(**inputs), unigram=unigram, valid_mask=frame.address_mask)
        finally:
            if hook is not None:
                hook.remove()
        if not isinstance(output, Tensor) or output.layout != torch.strided or output.ndim != 3 or not output.is_floating_point() or output.device != frame.input_ids.device:
            raise ValueError('native inference must return dense floating logits')
        if batch != length:
            if output.shape[:2] == (length, batch):
                output = output.transpose(0, 1)
        elif batch > 1 and output.shape[:2] == (batch, length):
            from .fusion import ScopedUnigramFusion
            declared_layout = getattr(self.language_model, 'layout', None)
            if declared_layout in ('BT', 'TB'):
                is_tb = declared_layout == 'TB'
            elif len(captured_head) == 1 and captured_head[0].shape == output.shape:
                head = captured_head[0]
                head_is_tb = isinstance(self.fusion_scope, ScopedUnigramFusion)
                same = torch.equal(output, head)
                swapped = torch.equal(output, head.transpose(0, 1))
                if same and swapped:
                    is_tb = False
                elif same and not swapped:
                    is_tb = head_is_tb
                elif swapped and not same:
                    is_tb = not head_is_tb
                else:
                    same_matches = int((output == head).sum().item())
                    swapped_matches = int((output == head.transpose(0, 1)).sum().item())
                    if same_matches == swapped_matches:
                        raise ValueError('ambiguous square [B,T,V] vs [T,B,V] logits layout')
                    post_head_transposed = swapped_matches > same_matches
                    is_tb = (not head_is_tb) if post_head_transposed else head_is_tb
            else:
                raise ValueError('cannot disambiguate square [B,T,V] vs [T,B,V] logits without output_layer observation')
            if is_tb:
                output = output.transpose(0, 1)
        if output.shape[:2] != (batch, length) or output.shape[2] < 1 or not bool(torch.isfinite(output).all()):
            raise ValueError('native inference logits must be finite [B,T,V]')
        return output
