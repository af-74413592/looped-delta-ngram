"""Historical two-slot V7.5 implementation for archived Qwen3.8 experiments.

This is not an 8B checkpoint conversion. Hidden/table widths, native T0 and
physical addressing belong to Qwen3.8; calibration and corpus artifacts must
be produced for that model. The writer/readout method is fixed here so a
three-feature or mixed-only fixture cannot be mistaken for the main recipe.
"""
from __future__ import annotations

import math
import json
import warnings

import torch
from torch import nn

from .backend import SourceFraming
from .fusion import UnigramFusionConfig, UnigramResidualFusion
from .online import OnlinePolicy
from .retrieval import V75NullReadout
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

    A fresh run supplies a newly constructed calibrated V75SourceFeatures;
    this constructor does not reset caller-owned pooling parameters.
    Native complete targets are T0 + f with an exactly zero-initialized f
    output layer and no target cap; a mandatory post-write state bound
    protects their residual about frozen T0. Unigram also has an exactly zero
    output layer, with the original smooth tanh cap and no state projection.
    Fresh initialization is the main
    path: native hidden 256, unigram hidden 128 plus a zero-initialized shared
    scalar E/U-next bypass. Compact and wide controls are explicit variants.
    """

    def __init__(self, features, *, vocab_size: int, accumulation: str, seed: int = 17,
                 writer_variant: str = "compact_bypass"):
        super().__init__()
        from .source_features import V75SourceFeatures
        if not isinstance(features, V75SourceFeatures) or features.feature_dim != 4 * 2560:
            raise TypeError("the V7.5 counterpart requires calibrated [H,R4,p_forward,p_backward]")
        if seed != 17 or type(seed) is not int:
            raise ValueError("the V7.5 counterpart uses the declared seed 17")
        if writer_variant not in ("compact_bypass", "compact", "wide"):
            raise ValueError("writer_variant must be compact_bypass, compact or wide")
        self.writer_variant, self.initialization_seed = writer_variant, seed
        unigram_hidden = 2560 if writer_variant == "wide" else 128
        direct_bypass = writer_variant == "compact_bypass"
        self.features = features
        native_cfg = BankWriterConfig(256, 128, 0., 1e-3, math.log(.05 / .95),
            "none", cap_shape="tanh", target_parameterization="base_plus_residual")
        unigram_cfg = BankWriterConfig(unigram_hidden, 128, 0., 1e-3,
            math.log(.05 / .95), "complete_target", cap_shape="tanh")
        # Restore caller RNG exactly, as the source V7.5 module constructors do.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.writer = TwoBankWriter(feature_dim=4 * 2560, native_head_dim=32,
                unigram_head_dim=32, vocab_size=vocab_size,
                native=native_cfg, unigram=unigram_cfg,
                successor=SuccessorConfig("v75_hidden", unigram_direct_bypass=direct_bypass))
        self.native_readout = V75NullReadout(4 * 2560 + 32, 2560, code_dim=64, seed=seed)
        self.unigram_readout = V75NullReadout(4 * 2560 + 32, 2560, code_dim=64, seed=seed)
        # Null selection suppresses a read; the selected value has no gamma.
        # The model-specific broadcast adds no trainable gate or projection.
        self.fusion = UnigramResidualFusion(UnigramFusionConfig(
            "broadcast", "fixed", (1., 1., 1., 1.), None, accumulation))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Features precede writer in module traversal; reject an old writer
        # before even those caller-owned pooling parameters can be changed.
        self.writer._validate_target_semantics(state_dict, prefix + "writer.")
        for bank in ("native_readout.", "unigram_readout."):
            keys = prefix + bank
            if (keys + "b_null" not in state_dict
                    or any(keys + old in state_dict for old in ("rho_a", "tau"))):
                raise ValueError("main readout checkpoint requires gamma-free null routing; legacy gamma checkpoints cannot be converted")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def contract(self):
        result = {"schema": "qwen38_v75_corresponding_method_v6",
                "variant": "v75_structure_" + self.writer_variant,
                "initialization": {"mode": "fresh_addons", "seed": self.initialization_seed,
                    "paper2_d1_warm_start": False,
                    "writer_hidden": "PyTorch Linear defaults; head embeddings normal std=.02",
                    "native_target_output": "T0 + f; f final weight and bias exactly zero",
                    "unigram_target_output": "final weight and bias exactly zero; direct scalar zero when enabled",
                    "writer_score_outputs": "normal std=.001; bias log(.05/.95)",
                    "successor_hidden_projections": "zero bias-free weights",
                    "direct_scalar": "zero when enabled; unconstrained linear parameter",
                    "readouts": "fresh seeded routing projections; per-bank b_null=-1; no rho_a or tau",
                    "feature_pool": "caller-supplied native calibration initialization",
                    "frozen_model": "reuse existing backbone, native T0 and native readout",
                    "resume": "explicit matching-method checkpoint only; no legacy gamma checkpoint conversion"},
                "source_features": self.features.contract(), "writer": self.writer.contract(),
                "native_readout": self.native_readout.contract(),
                "unigram_readout": self.unigram_readout.contract(), "fusion": self.fusion.contract(),
                "source_template": SOURCE_PREFIX, "source_history_tokens": 0,
                "source_reads": "masked mixed state, no occurrence routing or gamma",
                "query_reads": "hard/ST mixed, old, new, zero-null routing; current m times selected value once; no gamma",
                "native_read_precision": {
                    "required_protocol": "qwen38_contextual_split_native_base_fp32_delta_v1",
                    "base": "unchanged native BF16 projection of effective T0",
                    "delta": "source mixed or query selected residual projected separately in FP32 exactly once",
                    "output": "explicit cast after FP32 PLE body; measure signal survival on the real model",
                    "baseline": "same split numerical path; old native baseline/calibration is not assumed identical"},
                "native_model_adaptations": {
                    "hidden_width": 2560, "native_row_width": 160, "unigram_row_width": 2560,
                    "native_addressing": "16 observed physical bucket heads; no exact-key replacement",
                    "unigram_addressing": "native token IDs; zero base, no E prior",
                    "native_ema": "ordinary complete-row alpha=.99 about frozen T0",
                    "native_target": "T0 + learned residual; strict zero residual at fresh initialization",
                    "unigram_ema": "fixed alpha=.99 with per-row block-count bias correction",
                    "query_hidden": "mean of four pre-PLE residual streams",
                    "unigram_injection": "broadcast to four streams after native PLE convolution"},
                "training_mix": "four QA optimizer updates then one raw-text optimizer update",
                "long_stream": "separate explicit continuation/TBPTT and kappa-frequency contract",
                "target_hidden_widths": {"native": 256, "unigram": self.writer.unigram.config.hidden_dim},
                "score_hidden_widths": {"native": 128, "unigram": 128},
                "target_caps": {"native": "none", "unigram": "smooth_tanh"},
                "state_caps": {"native": "required c*norm(T0), including occurrence residuals",
                               "unigram": "none; bias-corrected convex mixture of capped targets"},
                "direct_target_bypass": self.writer.successor_config.unigram_direct_bypass}
        # All nested configuration is directly accepted by the strict JSON
        # checkpoint manifest, including dataclass tuples in generic modules.
        return json.loads(json.dumps(result, allow_nan=False, sort_keys=True))

    def bind(self, model, adapter, *, attention_capture, vocab_size: int, expert_provider=None):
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
        if expert_provider is not None:
            from .expert_code import FrozenRouterCodeProvider
            if not isinstance(expert_provider, FrozenRouterCodeProvider):
                raise TypeError("expert path requires the explicit clean native router provider")
            expert_provider.bind(binding, adapter)
        observer = V75SourceObserver(attention_capture,
            FrozenSuccessorLookup(input_embedding, output_layer, vocab_size=vocab_size))
        return binding, scope, observer


def validate_runtime_method(addons: V75Qwen38Addons, policy: OnlinePolicy, framing: SourceFraming):
    """Fail closed when constructing a main-method native backend."""
    if not isinstance(addons, V75Qwen38Addons) or policy.readout != "v75_slots":
        raise ValueError("main V7.5 method requires both-bank K=2 routing")
    if not all(isinstance(gate, V75NullReadout) for gate in (addons.native_readout, addons.unigram_readout)):
        raise ValueError("main native method requires gamma-free null routing in both banks")
    if framing.history_tokens != 0 or framing.features_include_history or framing.suffix_ids:
        raise ValueError("V7.5 source frames have a fixed prefix and only the current body")
    if not framing.prefix_ids:
        raise ValueError("retokenized fixed source prefix is required")
    if policy.kappa != 1024.:
        raise ValueError("the Qwen3.8 long-stream extension keeps frequency kappa=1024")
    if policy.state_caps.native.mode != "native_relative" or policy.state_caps.unigram.mode != "none":
        raise ValueError("main Qwen3.8 method requires native post-write relative state cap and no unigram state cap")
    if not addons.features.pool.rho_forward.requires_grad or not addons.features.pool.rho_backward.requires_grad:
        raise ValueError("both V7.5 attention pooling scalars must remain trainable")


def make_v75_backend(addons: V75Qwen38Addons, model, adapter, *, attention_capture,
                     tokenizer, policy: OnlinePolicy, prior_probabilities,
                     prior_contract_sha256: str, caps_provider, bridge=None, expert_provider=None,
                     expert_mode: str = "required"):
    """Construct the deprecated two-slot backend for historical runs.

    Use this in an update-local backend factory. The caller owns the native
    model, attention capture lifetime, optimizer and immutable corpus priors.
    Native state-cap coefficient c is explicit in policy. The cap provider
    supplies native_caps=None and calibrated unigram target radii only.
    The selected training run requires the frozen expert provider. Exact-only
    controls must explicitly request expert_mode="disabled_control". Native
    threshold evidence may declare an authorized exploratory/unregistered
    operating rule; missing scientific limits do not become a claimed pass.
    No full-model loading or implicit numerical calibration occurs here.
    """
    from .backend import NativeTrainingBackend
    from .expert_code import FrozenRouterCodeProvider
    warnings.warn("The two-slot Qwen3.8 backend is deprecated. Use make_v8_clean_backend for new runs.",
                  DeprecationWarning, stacklevel=2)
    if expert_mode == "required":
        if not isinstance(expert_provider, FrozenRouterCodeProvider):
            raise ValueError("main Qwen3.8 training requires a frozen expert provider")
        if expert_provider.threshold_evidence is None:
            raise ValueError("main Qwen3.8 expert training requires explicit native threshold provenance")
        expert_provider.contract()  # Reject stale model/mean/threshold identities before any forward.
    elif expert_mode == "disabled_control":
        if expert_provider is not None:
            raise ValueError("disabled_control cannot also install an expert provider")
    else:
        raise ValueError("expert_mode must be required or disabled_control")
    framing = source_framing(tokenizer)
    validate_runtime_method(addons, policy, framing)
    if not callable(caps_provider):
        raise TypeError("unigram target caps require an explicit calibrated cap provider")
    binding, scope, observer = addons.bind(model, adapter,
        attention_capture=attention_capture, vocab_size=addons.writer.vocab_size, expert_provider=expert_provider)
    backend = NativeTrainingBackend(adapter=adapter, output_layer=binding.output_layer,
        writer=addons.writer, feature_producer=addons.features, policy=policy,
        prior_probabilities=prior_probabilities, prior_contract_sha256=prior_contract_sha256,
        framing=framing, source_forward=binding.source_forward,
        query_forward=binding.query_forward, fusion_identity="qwen38_v75_contextual_split_readout_v3",
        execution_topology="single_process", bridge=bridge, caps_provider=caps_provider,
        source_observer=observer, read_scope=scope, expert_provider=expert_provider)
    backend.expert_execution_status = {"mode": expert_mode,
        "code_parameters": "frozen native backbone; no address-code optimizer",
        "threshold_origin": (None if expert_provider is None else expert_provider.threshold_evidence.origin),
        "registered_acceptance_status": "unregistered",
        "native_drift_status": "not_assessed_by_backend",
        "h200_cost_status": "not_measured_by_backend"}
    return backend
