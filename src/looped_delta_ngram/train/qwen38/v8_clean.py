"""Single-card memory for Qwen3.8-Flash-Next's native PLE and unigram bank."""
from __future__ import annotations

import json
import math

import torch
from torch import nn

from .backend import NativeTrainingBackend
from .expert_code import FrozenRouterCodeProvider
from .fusion import UnigramFusionConfig, UnigramResidualFusion
from .model_binding import Qwen38ModelBinding, discover_qwen38_modules
from .online import OnlinePolicy
from .readout_binding import ScopedV8CleanReadout
from .source_features import V75SourceFeatures
from .source_observer import FrozenInputSuccessorLookup, V75SourceObserver
from .successor import SuccessorConfig
from .v75 import source_framing
from .writer import BankWriterConfig, TwoBankWriter


class V8CleanQwen38Addons(nn.Module):
    """Trainable source pools and two compact writers; both banks read their masked row."""

    readout_mode = "v8_clean"

    def __init__(self, features: V75SourceFeatures, *, vocab_size: int, accumulation: str, seed: int = 17):
        super().__init__()
        if not isinstance(features, V75SourceFeatures) or features.feature_dim != 4 * 2560:
            raise TypeError("V8 clean requires the four calibrated native source features")
        if type(seed) is not int:
            raise TypeError("seed must be an integer")
        self.initialization_seed = seed
        self.features = features
        score_bias = math.log(.05 / .95)
        native = BankWriterConfig(256, 128, 0., 1e-3, score_bias, "none",
                                  cap_shape="tanh", target_parameterization="base_plus_residual")
        unigram = BankWriterConfig(128, 128, 0., 1e-3, score_bias, "complete_target", cap_shape="tanh")
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.writer = TwoBankWriter(
                feature_dim=features.feature_dim, native_head_dim=32, unigram_head_dim=32,
                vocab_size=vocab_size, native=native, unigram=unigram,
                successor=SuccessorConfig("input_embedding", unigram_direct_bypass=True),
            )
        self.fusion = UnigramResidualFusion(UnigramFusionConfig(
            "broadcast", "fixed", (1., 1., 1., 1.), None, accumulation))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Reject incompatible checkpoints before copying the shared source pools.
        if any(key.startswith((prefix + "native_readout.", prefix + "unigram_readout."))
               for key in state_dict):
            raise ValueError("a multi-slot checkpoint cannot initialize V8 clean")
        self.writer._validate_target_semantics(state_dict, prefix + "writer.")
        for name in ("native", "unigram"):
            weight = state_dict.get(f"{prefix}writer.{name}.successor_projection.weight")
            expected = getattr(self.writer, name).successor_projection.weight
            if not isinstance(weight, torch.Tensor) or weight.shape != expected.shape:
                raise ValueError("V8 clean requires both E[next] projections")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def contract(self):
        score_update = {
            "block_score": "mean event score for this (owner, row) in the current block",
            "n": "post-write count of blocks touching this active row, starting at 1 after birth or rebirth",
            "touched_row": "(1 - w_n) * old_score + w_n * block_score",
            "untouched_row": "keep old_score",
        }
        contract = {
            "schema": "qwen38_v8_clean_method_v1", "seed": self.initialization_seed,
            "source_features": self.features.contract(), "writer": self.writer.contract(),
            "fusion": self.fusion.contract(), "readout": "v8_clean",
            "native": {"address": "owner and physical PLE row", "width": 160,
                       "score_update": {**score_update, "w_n": "1 if n == 1 else 0.02 / -expm1(n * log(0.98))"},
                       "write_step": .02, "state_cap": "c * norm(T0)", "read": "T0 + m * delta"},
            "unigram": {"address": "owner and token ID", "width": 2560,
                        "score_update": {**score_update, "w_n": "1 / n"},
                        "write_step": "1 / row block count", "target_cap": "smooth_tanh",
                        "read": "m * delta"},
            "frequency_kappa": 1024., "training_addressing": "exact",
        }
        return json.loads(json.dumps(contract, allow_nan=False))


def make_v8_clean_backend(addons: V8CleanQwen38Addons, model, adapter, *, attention_capture,
                          tokenizer, policy: OnlinePolicy, prior_probabilities,
                          prior_contract_sha256: str, caps_provider, bridge=None,
                          inference_only: bool = False, expert_provider: FrozenRouterCodeProvider | None = None):
    """Bind an already loaded, frozen native model. Expert borrowing is an explicit validation ablation."""
    if not isinstance(addons, V8CleanQwen38Addons) or not isinstance(policy, OnlinePolicy) or policy.readout != "v8_clean":
        raise ValueError("V8 clean requires single-card add-ons and readout='v8_clean'")
    if (policy.kappa != 1024. or policy.state_caps.native.mode != "native_relative"
            or policy.state_caps.unigram.mode != "none" or not callable(caps_provider)):
        raise ValueError("V8 clean requires kappa=1024, a native relative state cap and unigram target caps")
    if type(inference_only) is not bool or (inference_only and (addons.training or bridge is not None)):
        raise ValueError("inference_only requires addons.eval() and no training bridge")
    if expert_provider is not None:
        if not inference_only:
            raise ValueError("expert fallback is available only for V8 clean inference")
        if not isinstance(expert_provider, FrozenRouterCodeProvider):
            raise TypeError("expected a frozen native router code provider")
        evidence = expert_provider.threshold_evidence
        if evidence is None or evidence.origin != "native_dev_zero_observed_unsupported":
            raise ValueError("V8 clean expert validation requires a threshold calibrated on native DEV observations")
    features = addons.features
    if (getattr(attention_capture, "model", None) is not model
            or features.capture_identity_sha256 is None
            or getattr(getattr(attention_capture, "contract", None), "identity_sha256", None)
            != features.capture_identity_sha256):
        raise ValueError("source feature calibration must match this model's attention capture")
    if not inference_only and not all(p.requires_grad for p in (features.pool.rho_forward, features.pool.rho_backward)):
        raise ValueError("V8 clean training requires both attention pooling scalars")

    language_model, ple, head = discover_qwen38_modules(model)
    scope = ScopedV8CleanReadout(adapter, ple, fusion=addons.fusion)
    binding = Qwen38ModelBinding(model, scope)
    lookup = FrozenInputSuccessorLookup(language_model.embedding.word_embeddings, vocab_size=addons.writer.vocab_size)
    device = lookup.input_embedding.weight.device
    if any(proj.weight.device != device for proj in (ple.key_proj, ple.value_proj)):
        raise ValueError("native PLE projections and input embeddings must share a compute device")
    for tensor in (*addons.parameters(), *addons.buffers()):
        if tensor.is_floating_point() and (tensor.device != device or tensor.dtype != torch.float32):
            raise ValueError("V8 clean add-ons must use FP32 on the native input embedding device")
    if expert_provider is not None:
        expert_provider.bind(binding, adapter)
    return NativeTrainingBackend(
        adapter=adapter, output_layer=head, writer=addons.writer, feature_producer=features,
        policy=policy, prior_probabilities=prior_probabilities, prior_contract_sha256=prior_contract_sha256,
        framing=source_framing(tokenizer), source_forward=binding.source_forward, query_forward=binding.query_forward,
        fusion_identity="qwen38_v8_clean_split_readout_v1", execution_topology="single_process",
        bridge=bridge, caps_provider=caps_provider, source_observer=V75SourceObserver(attention_capture, lookup),
        read_scope=scope, expert_provider=expert_provider, inference_only=inference_only,
    )
