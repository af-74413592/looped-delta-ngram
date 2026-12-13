"""One live prefill per observation, followed by the original tensor-parallel LM head."""
from contextlib import ExitStack
import math

import torch
from torch.nn import functional as F

from ..mean_slot.vllm_live import require
from ..mean_slot.vllm_snapshot import DEFAULT_VOCAB_SIZE

_WIDTH = 2560
_LAYERS = 48
_STREAMS = 4
_SHAPES = dict(layers=(1, _LAYERS, _STREAMS * _WIDTH), head=(1, _WIDTH),
               logits=(1, DEFAULT_VOCAB_SIZE))


def decode_probe(leader_row):
    """Unpack fixed-size FP32 buffers without requiring a tensor-aware RPC codec."""
    result = dict(leader_row)
    require(result.pop("rank") == 0, "expected rank zero probe")
    if not result["target_tokens"]:
        for name, shape in _SHAPES.items():
            raw = result[name]
            require(isinstance(raw, (bytes, bytearray, memoryview)) and len(raw) == 4 * math.prod(shape),
                    "invalid prompt observation buffer: " + name)
            result[name] = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(shape)
    return result


class _Capture:
    def __init__(self, active, length, targets):
        self.active = active
        self.length = length
        self.targets = targets
        self.layers = []
        self.hidden = None
        self.hooks = ExitStack()

    def layer(self, module, args, output):
        # Qwen4Exp delays the MLP residual addition until the following layer.
        # Materialize just the last row, without changing the pending tuple.
        residual, block, injection = output
        require(module.layer_idx == len(self.layers) and
                residual.shape == (self.length, _STREAMS * _WIDTH) and
                block.shape == (self.length, _WIDTH) and injection.shape == (self.length, _STREAMS),
                "unexpected decoder order or pending hyper-connection geometry")
        combined = module.mlp_hyper_connection.combine(residual[-1:], block[-1:], injection[-1:])
        self.layers.append(combined.detach())

    def backbone(self, module, args, output):
        self.hooks.close()
        if output is not None:
            require(output.shape == (len(self.active["input_ids"]), _WIDTH), "expected a single full prefill")
            # The first target is predicted at the final prompt position.
            self.hidden = output[self.length - 1:].detach().clone()


class LiveProbeMixin:
    """Extend the live worker's single-request query protocol with drift and NLL."""

    def mean_slot_probe_begin(self, prompt_length: int, targets: list[int]):
        self._live_check()
        active = self._live_rt.store.active
        require(getattr(self, "_mean_slot_probe", None) is None and self._vllm_idle()
                and not self._live_calls and active is not None and active["kind"] == "query",
                "expected one fresh live query")
        ids = active["input_ids"]
        require(type(prompt_length) is int and 0 < prompt_length <= len(ids)
                and isinstance(targets, list) and all(type(t) is int and 0 <= t < DEFAULT_VOCAB_SIZE for t in targets)
                and ids[prompt_length:] == targets[:-1], "unexpected prompt length or target suffix")
        layers = self._live_backbone.layers
        require(len(layers) == _LAYERS and self._live_backbone.vocab_size == DEFAULT_VOCAB_SIZE,
                "unexpected Qwen3.8 model shape")
        probe = _Capture(active, prompt_length, list(targets))
        try:
            if not targets and self.rank == 0:
                for layer in layers:
                    probe.hooks.callback(layer.register_forward_hook(probe.layer).remove)
            handle = self._live_backbone.register_forward_hook(probe.backbone, always_call=True)
            probe.hooks.callback(handle.remove)
        except BaseException:
            probe.hooks.close()
            raise
        self._mean_slot_probe = probe
        return dict(rank=self.rank)

    @torch.inference_mode()
    def mean_slot_probe_finish(self):
        """Call after live_finish validates positions, query boundaries and input IDs."""
        probe = getattr(self, "_mean_slot_probe", None)
        require(probe is not None, "no active observation")
        self._mean_slot_probe = None
        probe.hooks.close()
        self._live_check()
        store = self._live_rt.store
        require(store.active is None and not self._live_calls and self._vllm_idle() and
                store.slots[probe.active["slot"]].snapshot is probe.active["snapshot"]
                and probe.hidden is not None, "expected a finished unchanged live query")
        model = self.get_model()
        language_model = getattr(model, "language_model", model)
        # All ranks must enter each projection, including ranks that do not
        # receive the gathered vocabulary. Avoid a long sequence of FP32 logits.
        losses = []
        for index, hidden in enumerate(probe.hidden.split(32)):
            logits = language_model.compute_logits(hidden)
            if self.rank == 0:
                require(isinstance(logits, torch.Tensor) and logits.shape == (len(hidden), DEFAULT_VOCAB_SIZE),
                        "LM head must gather the complete vocabulary on rank zero")
                if probe.targets:
                    labels = torch.tensor(probe.targets[32 * index:32 * (index + 1)], device=logits.device)
                    losses.append(F.cross_entropy(logits.float(), labels, reduction="none"))
        if self.rank != 0:
            return dict(rank=self.rank)
        values = torch.cat(losses).cpu().tolist() if losses else []
        require(len(values) == len(probe.targets) and math.isfinite(sum(values)), "invalid target losses")
        result = dict(rank=0, prompt_tokens=probe.length, target_tokens=len(values), token_nll=values,
                      nll_sum=sum(values), nll=sum(values) / len(values) if values else None)
        if not values:
            require(len(probe.layers) == _LAYERS, "incomplete decoder observations")
            tensors = dict(layers=torch.stack(probe.layers, dim=1), head=probe.hidden, logits=logits)
            for name, tensor in tensors.items():
                require(tensor.shape == _SHAPES[name] and torch.isfinite(tensor).all(),
                        "invalid prompt observation: " + name)
                result[name] = tensor.float().cpu().numpy().tobytes()
        return result
