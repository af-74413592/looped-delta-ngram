"""An explicit V7.5-method counterpart for the native Qwen3.8 model.

This is not an 8B checkpoint conversion. Hidden/table widths, native T0 and
physical addressing belong to Qwen3.8; calibration and corpus artifacts must
be produced for that model. The writer/readout method is fixed here so a
three-feature or mixed-only fixture cannot be mistaken for the main recipe.
"""
from __future__ import annotations

import math
import json

import torch
from torch import nn

from .backend import SourceFraming
from .fusion import UnigramFusionConfig, UnigramResidualFusion
from .online import OnlinePolicy
from .retrieval import V75ReadoutGate
from .source_observer import FrozenSuccessorLookup, V75SourceObserver
from .successor import SuccessorConfig
from .writer import BankWriterConfig, TwoBankWriter


SOURCE_PREFIX = "<|im_start|>user\n"


def source_framing(tokenizer) -> SourceFraming:
    """Retokenize the frozen V7.5 prefix with the actual 3.8 tokenizer."""
    ids = tokenizer.encode(SOURCE_PREFIX, add_special_tokens=False)
    if not ids:
        raise ValueError("the fixed V7.5 source template must have native token IDs")
    return SourceFraming(tuple(ids), (), 0, False)


class V75Qwen38Addons(nn.Module):
    """Trainable additions with the V7.5 feature, target, score and read paths.

    The supplied feature producer must be a calibrated V75SourceFeatures.
    Native complete targets use an explicitly chosen cap coordinate system;
    unigram targets use the original smooth tanh cap. Caps themselves are
    supplied by a separate calibrated provider, never inferred from 8B.
    """

    def __init__(self, features, *, vocab_size: int, native_cap_mode: str,
                 accumulation: str, successor_mode: str = "v75_hidden", seed: int = 17):
        super().__init__()
        from .source_features import V75SourceFeatures
        if not isinstance(features, V75SourceFeatures) or features.feature_dim != 4 * 2560:
            raise TypeError("the V7.5 counterpart requires calibrated [H,R4,p_forward,p_backward]")
        if native_cap_mode not in ("complete_target", "residual_target"):
            raise ValueError("choose the native target cap coordinate system explicitly")
        if successor_mode not in ("v75_hidden", "wide_residual"):
            raise ValueError("next-token observations are required; wide_residual is a separate extension")
        if seed != 17 or type(seed) is not int:
            raise ValueError("the V7.5 counterpart uses the declared seed 17")
        self.features = features
        cfg = lambda mode: BankWriterConfig(128, 128, 1e-3, 1e-3,
            math.log(.05 / .95), mode, cap_shape="tanh")
        # Restore caller RNG exactly, as the source V7.5 module constructors do.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.writer = TwoBankWriter(feature_dim=4 * 2560, native_head_dim=32,
                unigram_head_dim=32, vocab_size=vocab_size,
                native=cfg(native_cap_mode), unigram=cfg("complete_target"),
                successor=SuccessorConfig(successor_mode))
        self.native_readout = V75ReadoutGate(4 * 2560 + 32, 2560, code_dim=64, seed=seed)
        self.unigram_readout = V75ReadoutGate(4 * 2560 + 32, 2560, code_dim=64, seed=seed)
        # Gamma is the learned read gate. The model-specific broadcast itself
        # adds no second trainable gate or narrow read projection.
        self.fusion = UnigramResidualFusion(UnigramFusionConfig(
            "broadcast", "fixed", (1., 1., 1., 1.), None, accumulation))

    def contract(self):
        result = {"schema": "qwen38_v75_corresponding_method_v1",
                "variant": ("v75_correspondence" if self.writer.successor_config.mode == "v75_hidden"
                            else "wide_successor_extension"),
                "source_features": self.features.contract(), "writer": self.writer.contract(),
                "native_readout": self.native_readout.contract(),
                "unigram_readout": self.unigram_readout.contract(), "fusion": self.fusion.contract(),
                "source_template": SOURCE_PREFIX, "source_history_tokens": 0,
                "source_reads": "masked mixed state, no occurrence routing or gamma",
                "query_reads": "K=2 occurrence routing and gamma with current m once",
                "native_model_adaptations": {
                    "hidden_width": 2560, "native_row_width": 160, "unigram_row_width": 2560,
                    "native_addressing": "16 observed physical bucket heads; no exact-key replacement",
                    "unigram_addressing": "native token IDs; zero base, no E prior",
                    "native_ema": "ordinary complete-row alpha=.99 about frozen T0",
                    "unigram_ema": "fixed alpha=.99 with per-row block-count bias correction",
                    "query_hidden": "mean of four pre-PLE residual streams",
                    "unigram_injection": "broadcast to four streams after native PLE convolution"},
                "training_mix": "four QA optimizer updates then one raw-text optimizer update",
                "long_stream": "separate explicit continuation/TBPTT and kappa-frequency contract",
                "state_cap": "optional separately bound extension; not original V7.5"}
        # All nested configuration is directly accepted by the strict JSON
        # checkpoint manifest, including dataclass tuples in generic modules.
        return json.loads(json.dumps(result, allow_nan=False, sort_keys=True))

    def bind(self, model, adapter, *, attention_capture, vocab_size: int):
        """Bind an already loaded native model; no GPU initialization or weight load."""
        from .model_binding import Qwen38ModelBinding, discover_qwen38_modules
        from .readout_binding import ScopedV75Readout
        if (getattr(attention_capture, "model", None) is not model
                or self.features.capture_identity_sha256 is None
                or getattr(getattr(attention_capture, "contract", None), "identity_sha256", None)
                    != self.features.capture_identity_sha256):
            raise ValueError("feature calibration must bind this model's actual attention capture identity")
        language_model, ple, output_layer = discover_qwen38_modules(model)
        input_embedding = getattr(getattr(language_model, "embedding", None), "word_embeddings", None)
        if input_embedding is None:
            raise ValueError("the native word-embedding module must be explicitly available")
        if vocab_size != self.writer.vocab_size:
            raise ValueError("bound vocabulary differs from the V7.5 writer")
        scope = ScopedV75Readout(adapter, ple, native_gate=self.native_readout,
            unigram_gate=self.unigram_readout, fusion=self.fusion)
        binding = Qwen38ModelBinding(model, scope)
        observer = V75SourceObserver(attention_capture,
            FrozenSuccessorLookup(input_embedding, output_layer, vocab_size=vocab_size))
        return binding, scope, observer


def validate_runtime_method(addons: V75Qwen38Addons, policy: OnlinePolicy, framing: SourceFraming):
    """Fail closed when constructing a main-method native backend."""
    if not isinstance(addons, V75Qwen38Addons) or policy.readout != "v75_slots":
        raise ValueError("main V7.5 method requires both-bank K=2 routing")
    if framing.history_tokens != 0 or framing.features_include_history or framing.suffix_ids:
        raise ValueError("V7.5 source frames have a fixed prefix and only the current body")
    if not framing.prefix_ids:
        raise ValueError("retokenized fixed source prefix is required")
    if policy.kappa != 1024.:
        raise ValueError("the Qwen3.8 long-stream extension keeps frequency kappa=1024")
    if not addons.features.pool.rho_forward.requires_grad or not addons.features.pool.rho_backward.requires_grad:
        raise ValueError("both V7.5 attention pooling scalars must remain trainable")


def make_v75_backend(addons: V75Qwen38Addons, model, adapter, *, attention_capture,
                     tokenizer, policy: OnlinePolicy, prior_probabilities,
                     prior_contract_sha256: str, caps_provider, bridge=None):
    """Construct the complete main-method backend from its required artifacts.

    Use this in an update-local backend factory. The caller owns the native
    model, attention capture lifetime, optimizer and immutable corpus priors.
    Native target-cap coordinates and calibrated per-event radii are explicit;
    the optional state projection remains separately identified in policy.
    No full-model loading or implicit numerical calibration occurs here.
    """
    from .backend import NativeTrainingBackend
    framing = source_framing(tokenizer)
    validate_runtime_method(addons, policy, framing)
    if not callable(caps_provider):
        raise TypeError("V7.5 target caps require an explicit calibrated cap provider")
    binding, scope, observer = addons.bind(model, adapter,
        attention_capture=attention_capture, vocab_size=addons.writer.vocab_size)
    return NativeTrainingBackend(adapter=adapter, output_layer=binding.output_layer,
        writer=addons.writer, feature_producer=addons.features, policy=policy,
        prior_probabilities=prior_probabilities, prior_contract_sha256=prior_contract_sha256,
        framing=framing, source_forward=binding.source_forward,
        query_forward=binding.query_forward, fusion_identity="qwen38_v75_contextual_readout_v1",
        execution_topology="single_process", bridge=bridge, caps_provider=caps_provider,
        source_observer=observer, read_scope=scope)
