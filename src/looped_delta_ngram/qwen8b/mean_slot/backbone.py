"""Frozen Qwen backbone with a single residual injection boundary.

The only intervention is the existing residual boundary before decoder block
one. Source encoding and autoregressive QA use the same native Qwen forward.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class FrozenQwenPilot(nn.Module):
    def __init__(self, base, tokenizer, device, *, qa_checkpointing=False):
        super().__init__()
        if len(base.model.layers) < 2:
            raise ValueError("the block-one injection boundary requires at least two layers")
        self.base = base.to(device).eval()
        self.base.requires_grad_(False)
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.eos = tokenizer.eos_token_id
        if type(self.eos) is not int or self.eos < 0:
            raise ValueError("a valid tokenizer EOS is required")
        self.qa_checkpointing = bool(qa_checkpointing)

    @classmethod
    def from_pretrained(cls, model_path, device="cuda:0", *, qa_checkpointing=False):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        expected = ("qwen3", 4096, 36, 32, 8)
        actual = (config.model_type, config.hidden_size, config.num_hidden_layers,
                  config.num_attention_heads, config.num_key_value_heads)
        if actual != expected or getattr(config, "quantization_config", None):
            raise ValueError("mean_slot requires original unquantized Qwen3-8B geometry")
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa", low_cpu_mem_usage=True)
        return cls(base, tokenizer, device, qa_checkpointing=qa_checkpointing)

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def embeddings(self, ids):
        return self.base.get_input_embeddings()(torch.tensor(ids, device=self.device)).float()

    def logit(self, hidden):
        return self.base.lm_head(hidden.to(self.base.lm_head.weight.dtype)).float()

    def _forward(self, embeddings, cache, residual, base_override, capture_entry, *, use_cache):
        handle = None
        if residual is not None or base_override is not None or capture_entry is not None:
            def inject(module, positional, keyword):
                current = positional[0] if positional else keyword["hidden_states"]
                if capture_entry is not None:
                    capture_entry["base"] = current[0].float()
                chosen = current if base_override is None else base_override[None].to(current.dtype)
                if residual is not None:
                    if residual.shape != current.shape[1:]:
                        raise ValueError("residual must match the current token positions and hidden width")
                    chosen = chosen + residual[None].to(current.dtype)
                if positional:
                    return (chosen,) + positional[1:], keyword
                return positional, {**keyword, "hidden_states": chosen}
            handle = self.base.model.layers[1].register_forward_pre_hook(inject, with_kwargs=True)
        try:
            dtype = self.base.get_input_embeddings().weight.dtype
            output = self.base.model(inputs_embeds=embeddings[None].to(dtype),
                                     past_key_values=cache, use_cache=use_cache, return_dict=True)
            return output.last_hidden_state[0].float(), output.past_key_values
        finally:
            if handle is not None:
                handle.remove()

    def run_base(self, embeddings, cache=None, residual=None, base_override=None, capture_entry=None):
        # Only differentiable, full QA sequences use activation recomputation.
        # Source captures are no_grad; decoding has a cache and is no_grad too.
        recompute = (self.qa_checkpointing and torch.is_grad_enabled() and cache is None
                     and residual is not None and residual.requires_grad)
        if not recompute:
            return self._forward(embeddings, cache, residual, base_override, capture_entry, use_cache=True)
        if base_override is not None or capture_entry is not None:
            raise ValueError("QA recomputation cannot be combined with a diagnostic entry capture")
        def forward(emb, injected):
            # Reinstall the hook during backward recomputation; the original
            # forward's finally block removed it. No persistent hook or cache.
            return self._forward(emb, None, injected, None, None, use_cache=False)[0]
        hidden = checkpoint(forward, embeddings, residual, use_reentrant=False, preserve_rng_state=True)
        return hidden, None
