"""Frozen sparse addresses with exact-first, owner/head-local residual fallback.

These codes are distinct from the learned V7.5 occurrence routing codes. The
address branch runs without online memory; discrete selection has no gradient.
The active candidate set still depends on prior budget/pruning decisions.
No model-specific router path, calibration or experimental result is inferred.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json

import torch
from torch import Tensor

from .row_index import positions_in_sorted_pairs
from .state import StateCapConfig, _clip_state_delta
from .expert_lookup import native_head_ids, search_expert_candidates
from .expert_storage import code_ids, code_storage_dtype, code_storage_view, stored_codes, take_code_rows


EXPERT_SOURCE_READ = "Source reads exact rows only. Writes register the latest source code on each active row."
EXPERT_QUERY_FALLBACK = ("Only QA and continuation queries may borrow on an exact miss, "
                         "within the same owner and, for native rows, the same head.")


def _sha(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class ExpertCodeConfig:
    layers: int
    units: int
    top_k: int
    min_overlap: int
    model_identity_sha256: str
    calibration_sha256: str
    evidence_8b_sha256: str
    eight_b_positive: bool = True
    only_after_exact_hit: bool = False

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.layers, self.units, self.top_k)):
            raise ValueError("expert code dimensions must be positive integers")
        if self.top_k > self.units:
            raise ValueError("top_k exceeds the per-layer code vocabulary")
        if type(self.min_overlap) is not int or not 0 <= self.min_overlap <= self.layers * self.top_k + 1:
            raise ValueError("min_overlap must lie in [0,Lk+1]; Lk+1 disables fallback")
        if any(not _sha(v) for v in (self.model_identity_sha256, self.calibration_sha256,
                                     self.evidence_8b_sha256)):
            raise ValueError("model, native calibration and positive 8B evidence identities are required")
        if self.eight_b_positive is not True or type(self.only_after_exact_hit) is not bool:
            raise ValueError("expert path requires positive 8B evidence and an explicit trigger")

    def contract(self):
        return {"schema": "qwen38_frozen_expert_address_v1", **asdict(self),
                "selection": "exact active address first; same owner and native head",
                "code": "stable top-k of centered frozen logits; one latest source code per active row",
                "address_gradient": "none; active set may depend on earlier pruning",
                "native_read": "donor residual after configured row routing and current mask once; fallback also bounded against receiver T0",
                "write": "exact addresses only", "source_read": EXPERT_SOURCE_READ,
                "expert_fallback": EXPERT_QUERY_FALLBACK}

    @property
    def identity_sha256(self):
        return hashlib.sha256(json.dumps(self.contract(), sort_keys=True,
            separators=(",", ":")).encode("ascii")).hexdigest()


def validate_codes(codes, config, *, shape=None, device=None):
    message = "expert codes must be sorted distinct int64 or uint16 per-layer local IDs"
    if (not isinstance(codes, Tensor) or codes.layout != torch.strided
            or codes.dtype not in (torch.int64, torch.uint16)
            or codes.ndim < 3 or codes.shape[-2:] != (config.layers, config.top_k)
            or codes.requires_grad or (shape is not None and codes.shape != (*shape, config.layers, config.top_k))
            or (device is not None and codes.device != device)):
        raise ValueError(message)
    # uint16 comparisons are not implemented on every supported device.
    # Bound widened validation scratch independently of active table size.
    chunk_rows = max(1, 262_144 // (config.layers * config.top_k))
    for block in codes.reshape(-1, config.layers, config.top_k).split(chunk_rows):
        values = code_ids(block)
        if (bool(((values < 0) | (values >= config.units)).any())
                or (config.top_k > 1 and bool((values[..., 1:] <= values[..., :-1]).any()))):
            raise ValueError(message)


def centered_topk_codes(logits: Tensor, means: Tensor, config: ExpertCodeConfig) -> Tensor:
    if (not isinstance(logits, Tensor) or logits.shape[-2:] != (config.layers, config.units)
            or logits.ndim < 3 or not logits.is_floating_point()
            or not isinstance(means, Tensor) or means.shape != (config.layers, config.units)
            or not means.is_floating_point() or means.device != logits.device
            or means.requires_grad or not bool(torch.isfinite(logits.detach()).all())
            or not bool(torch.isfinite(means).all())):
        raise ValueError("finite frozen centered router logits must match the calibrated dimensions")
    with torch.no_grad():
        # Stable sorting makes equal activation values choose the smaller ID.
        ranks = (logits.detach().float() - means.float()).argsort(dim=-1, descending=True, stable=True)
        # Transient source/query IDs remain indexable int64. Compression happens
        # at the persistent-bank boundary, after validation and event selection.
        return ranks[..., :config.top_k].sort(-1).values


@dataclass(frozen=True)
class ExpertBankIndex:
    owner_ids: Tensor
    row_ids: Tensor
    codes: Tensor
    _search_cache: object | None = field(default=None, init=False, repr=False, compare=False)
    _rows_cache: object | None = field(default=None, init=False, repr=False, compare=False)

    def validate(self, config):
        if (not isinstance(self.owner_ids, Tensor) or self.owner_ids.dtype != torch.int64
                or self.owner_ids.ndim != 1 or self.owner_ids.layout != torch.strided
                or not isinstance(self.row_ids, Tensor) or self.row_ids.shape != self.owner_ids.shape
                or self.row_ids.dtype != torch.int64 or self.row_ids.device != self.owner_ids.device
                or self.row_ids.layout != torch.strided
                or bool((self.owner_ids < 0).any()) or bool((self.row_ids < 0).any())):
            raise ValueError("expert addresses must be nonnegative int64 owner/row vectors")
        validate_codes(self.codes, config, shape=(len(self.row_ids),), device=self.row_ids.device)
        if len(self.row_ids) > 1:
            ordered = ((self.owner_ids[1:] > self.owner_ids[:-1]) |
                ((self.owner_ids[1:] == self.owner_ids[:-1]) & (self.row_ids[1:] > self.row_ids[:-1])))
            if not bool(ordered.all()):
                raise ValueError("expert addresses must be sorted and unique")

    @classmethod
    def empty(cls, config, *, device):
        ids = torch.empty(0, dtype=torch.int64, device=device)
        return cls(ids, ids.clone(), torch.empty(0, config.layers, config.top_k,
                                               dtype=code_storage_dtype(config.units), device=device))

    def align(self, rows, event_owners, event_rows, event_codes, config):
        """Latest event in source order wins; post-prune active rows are authoritative."""
        self.validate(config)
        validate_codes(event_codes, config, shape=(len(event_rows),), device=rows.device)
        if event_owners.shape != event_rows.shape or event_owners.dtype != torch.int64 or event_rows.dtype != torch.int64:
            raise ValueError("expert event owner/row IDs must align")
        active = torch.stack((rows.owner_ids, rows.row_ids), 1)
        old = positions_in_sorted_pairs(self.owner_ids, self.row_ids, active)
        dtype = code_storage_dtype(config.units)
        codes = torch.zeros(len(rows), config.layers, config.top_k, device=rows.device, dtype=dtype)
        code_bits = code_storage_view(codes)
        covered = old >= 0
        if bool(covered.any()):
            code_bits[covered] = code_storage_view(take_code_rows(self.codes, old[covered], dtype=dtype))
        positions = positions_in_sorted_pairs(rows.owner_ids, rows.row_ids, torch.stack((event_owners, event_rows), 1))
        # Reduce event indices, not code values: address metadata is detached.
        latest = torch.full((len(rows),), -1, dtype=torch.int64, device=rows.device)
        present = positions >= 0
        if bool(present.any()):
            event_numbers = torch.arange(len(event_rows), device=rows.device, dtype=torch.int64)
            latest.scatter_reduce_(0, positions[present], event_numbers[present], reduce="amax", include_self=True)
        changed = latest >= 0
        code_bits[changed] = code_storage_view(take_code_rows(event_codes, latest[changed], dtype=dtype))
        if not bool((covered | changed).all()):
            raise ValueError("an active memory row lacks its frozen expert address")
        # This allocation already owns every code; another full-table clone
        # would briefly double the newly packed payload without adding safety.
        return ExpertBankIndex(rows.owner_ids.detach().clone(), rows.row_ids.detach().clone(), codes)

    def check_rows(self, rows):
        tensors = (self.owner_ids, self.row_ids, self.codes, rows.owner_ids, rows.row_ids)
        try:
            signature = (tuple(id(tensor) for tensor in tensors), tuple(tensor._version for tensor in tensors))
        except RuntimeError:
            # Inference tensors do not expose mutation versions. Recheck those
            # every time rather than trusting an invalidation signal we lack.
            signature = None
        if signature is not None and self._rows_cache is not None and self._rows_cache[0] == signature:
            return
        if (not torch.equal(self.owner_ids, rows.owner_ids) or not torch.equal(self.row_ids, rows.row_ids)
                or self.codes.device != rows.device):
            raise ValueError("expert index differs from the current active row set")
        # Retain the metadata tensors so Python cannot recycle a cached id for
        # an unrelated tensor while this bank is alive. No value graph is held.
        object.__setattr__(self, "_rows_cache", None if signature is None else (signature, tensors))


@dataclass(frozen=True)
class ExpertCodeIndex:
    config: ExpertCodeConfig
    native: ExpertBankIndex
    unigram: ExpertBankIndex
    provider_identity_sha256: str | None = None

    def __post_init__(self):
        if not isinstance(self.config, ExpertCodeConfig):
            raise ValueError("expert index requires its frozen address configuration")
        for name in ("native", "unigram"):
            bank = getattr(self, name)
            if not isinstance(bank, ExpertBankIndex):
                raise ValueError("both expert banks must be explicit")
            bank.validate(self.config)
            packed = stored_codes(bank.codes, self.config.units)
            if packed is not bank.codes:
                object.__setattr__(self, name, replace(bank, codes=packed))
        if bool((self.native.row_ids == 0).any()) or self.native.codes.device != self.unigram.codes.device:
            raise ValueError("native padding is not a candidate; both banks must share a device")
        if self.provider_identity_sha256 is not None and not _sha(self.provider_identity_sha256):
            raise ValueError("expert provider identity must be a SHA256")

    @classmethod
    def empty(cls, config, *, device="cpu", provider_identity_sha256=None):
        return cls(config, *(ExpertBankIndex.empty(config, device=device) for _ in range(2)), provider_identity_sha256)

    def check_memory(self, memory_or_view):
        for name in ("native", "unigram"):
            rows = getattr(memory_or_view, name + "_rows", None)
            if rows is None:
                rows = getattr(memory_or_view, name).rows
            getattr(self, name).check_rows(rows)

    def updated(self, memory, events, codes):
        return ExpertCodeIndex(self.config, *(getattr(self, name).align(getattr(memory, name).rows,
            getattr(events, name).owner_ids, getattr(events, name).row_ids, codes[name], self.config)
            for name in ("native", "unigram")), self.provider_identity_sha256)

    def state_dict(self):
        return {"schema": "qwen38_expert_index_v2", "config": asdict(self.config),
                "provider_identity_sha256": self.provider_identity_sha256,
                **{name: {key: getattr(getattr(self, name), key).detach().to(device="cpu", copy=True)
                          for key in ("owner_ids", "row_ids", "codes")} for name in ("native", "unigram")}}

    @classmethod
    def from_state_dict(cls, value, *, device="cpu"):
        if (type(value) is not dict or set(value) != {"schema", "config", "native", "unigram", "provider_identity_sha256"}
                or value["schema"] not in ("qwen38_expert_index_v1", "qwen38_expert_index_v2")):
            raise ValueError("expert index checkpoint schema differs")
        config = ExpertCodeConfig(**value["config"])
        banks = []
        for name in ("native", "unigram"):
            row = value[name]
            if type(row) is not dict or set(row) != {"owner_ids", "row_ids", "codes"}:
                raise ValueError("expert index checkpoint fields differ")
            if any(not isinstance(tensor, Tensor) for tensor in row.values()):
                raise ValueError("expert index checkpoint values must be tensors")
            expected = torch.int64 if value["schema"] == "qwen38_expert_index_v1" else code_storage_dtype(config.units)
            if row["codes"].dtype != expected:
                raise ValueError("expert index checkpoint code storage dtype differs")
            # Validate legacy values before narrowing: casting first could wrap
            # malformed IDs into a seemingly valid compact code.
            ExpertBankIndex(**row).validate(config)
            banks.append(ExpertBankIndex(**{key: tensor.detach().to(device=device,
                dtype=code_storage_dtype(config.units) if key == "codes" else tensor.dtype, copy=True)
                for key, tensor in row.items()}))
        return cls(config, *banks, value["provider_identity_sha256"])

    def clone(self):
        return ExpertCodeIndex(self.config, *(ExpertBankIndex(**{
            key: getattr(getattr(self, name), key).detach().clone() for key in ("owner_ids", "row_ids", "codes")})
            for name in ("native", "unigram")), self.provider_identity_sha256)


def _head_ids(rows, layout):
    return native_head_ids(rows, layout)


def select_expert_rows(index, bank, view, owners, rows, query_codes, *, layout, eligible=None):
    """Return donor row IDs and fallback flags; exact active matches win ties.

    Small owner/head groups use bounded scanning; large groups use a lazy
    exact posting index. Cold build and warm lookup both require measurement.
    """
    if bank not in ("native", "unigram"):
        raise ValueError("unknown expert bank")
    index.check_memory(view)
    config, candidates = index.config, getattr(index, bank)
    validate_codes(query_codes, config, shape=(len(rows),), device=rows.device)
    if owners.shape != rows.shape or owners.dtype != torch.int64 or rows.dtype != torch.int64:
        raise ValueError("expert query owners and rows must align")
    active = getattr(view, bank + "_rows")
    positions = active._positions(active._queries(owners, rows))
    misses = positions < 0
    if eligible is not None:
        if eligible.dtype != torch.bool or eligible.shape != misses.shape or eligible.device != rows.device:
            raise ValueError("expert eligibility must be boolean per query")
        misses &= eligible
    if bank == "native":
        query_heads = _head_ids(rows, layout)
        misses &= query_heads >= 0
    else:
        query_heads = torch.zeros_like(rows)
    selected, fallback = rows.clone(), torch.zeros_like(misses)
    if config.min_overlap > config.layers * config.top_k or not len(candidates.row_ids):
        return selected, fallback
    with torch.no_grad():
        q_indices = misses.nonzero().flatten()
        chosen, best = search_expert_candidates(candidates, config, owners[q_indices],
            query_heads[q_indices], take_code_rows(query_codes, q_indices, dtype=torch.int64),
            layout=layout if bank == "native" else None)
        accept = best >= config.min_overlap
        selected[q_indices[accept]] = candidates.row_ids[chosen[accept]]
        fallback[q_indices[accept]] = True
    return selected, fallback


def expert_contextual_read(index, bank, view, owners, rows, hidden, gate, query_codes, *,
                           layout, eligible=None, receiver_base=None, native_state_cap=None,
                           return_selected_rows=False):
    """Optionally expose detached donor addresses alongside the unchanged read."""
    selected, fallback = select_expert_rows(index, bank, view, owners, rows, query_codes,
                                           layout=layout, eligible=eligible)
    result = view.contextual_read(bank, owners, selected, hidden, gate)
    if bank == "native":
        result = project_native_fallback(result, fallback, receiver_base, native_state_cap)
    return (result, selected.detach()) if return_selected_rows else result


def project_native_fallback(result, fallback, receiver_base, native_state_cap):
    """Clip only borrowed masked deltas to the frozen receiver's radius."""
    indices = fallback.nonzero().flatten()
    if not len(indices):
        return result
    if (not isinstance(native_state_cap, StateCapConfig) or native_state_cap.mode != "native_relative"
            or not isinstance(receiver_base, Tensor) or receiver_base.shape != result.shape):
        raise ValueError("native fallback requires the receiver T0 and explicit relative cap")
    clipped = _clip_state_delta(result[indices].double(), receiver_base[indices], native_state_cap)
    return result.index_copy(0, indices, clipped)


@dataclass(frozen=True)
class RouterLogitSite:
    module_path: str
    layout: str = "TB"
    capture: str = "gating"

    def __post_init__(self):
        if (type(self.module_path) is not str or not self.module_path or self.layout not in ("TB", "BT", "flat_TB")
                or self.capture not in ("gating", "module_output")):
            raise ValueError("each router-logit tensor module needs an explicit path and layout")


class _StopBeforeVocabularyHead(Exception):
    pass


class FrozenRouterCodeProvider:
    """Capture explicitly bound raw-logit modules in a clean frozen forward.

    Site outputs must be full unsharded logits, before routing top-k. A MoE
    router returning probabilities/indices is not a logit site. The caller
    supplies a verified module interface; paths are never guessed here.
    """

    def __init__(self, config, sites, means, *, threshold_evidence=None):
        if not isinstance(config, ExpertCodeConfig) or len(sites) != config.layers:
            raise ValueError("router sites must match the explicit expert configuration")
        if any(not isinstance(site, RouterLogitSite) for site in sites) or len({s.module_path for s in sites}) != len(sites):
            raise ValueError("router-logit sites must be distinct explicit modules")
        if (not isinstance(means, Tensor) or means.shape != (config.layers, config.units)
                or not means.is_floating_point() or means.requires_grad or not bool(torch.isfinite(means).all())):
            raise ValueError("frozen calibration means must match all router sites")
        self.config, self.sites, self.means = config, tuple(sites), means.detach().clone().float()
        self.binding, self.adapter = None, None
        if threshold_evidence is not None:
            from .expert_calibration import ExpertThresholdEvidence
            if not isinstance(threshold_evidence, ExpertThresholdEvidence):
                raise TypeError("native threshold evidence must use the validated immutable record")
        self.threshold_evidence = threshold_evidence
        self.contract()  # Validate native provenance before binding or forwarding.

    def contract(self):
        means_hash = hashlib.sha256(self.means.cpu().contiguous().numpy().tobytes()).hexdigest()
        result = {**self.config.contract(), "router_sites": [asdict(s) for s in self.sites],
                "means_sha256": means_hash, "forward": "separate frozen no-memory full causal prefix; no KV cache",
                "clean_ple_precision": "original native PLE path, outside the owned memory split scope; no external split wrapper"}
        if self.threshold_evidence is not None:
            self.threshold_evidence.validate_provider(self.config, self.sites, means_hash)
            result["native_threshold_evidence"] = self.threshold_evidence.state_dict()
        return result

    @property
    def identity_sha256(self):
        return hashlib.sha256(json.dumps(self.contract(), sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()

    def bind(self, binding, adapter):
        if getattr(binding, "ple_module", None) is not getattr(adapter, "ple_layer", None):
            raise ValueError("expert provider must bind the same native model and adapter")
        resolved = []
        for site in self.sites:
            module = binding.model.get_submodule(site.module_path)
            resolved.append(module)
            if site.capture == "gating" and not callable(getattr(module, "gating", None)):
                raise ValueError("native router must expose its raw-logit gating method")
        if len({id(module) for module in resolved}) != len(resolved):
            raise ValueError("router sites must resolve to distinct modules, not aliases")
        self._check_deterministic(binding)
        self.binding, self.adapter = binding, adapter
        return self

    @staticmethod
    def _check_deterministic(binding):
        for module in binding.model.modules():
            # Some native implementations update expert bias/counters even in
            # eval during grad-enabled memory reads. Reject this mode rather
            # than infer which router subclass honors a frozen-bias flag.
            if getattr(module, "enable_expert_bias", False):
                raise ValueError("expert code branch requires disabled dynamic expert bias")
            if (getattr(module, "router_replay_action", None) is not None
                    or getattr(getattr(module, "router_replay", None), "router_replay_action", None) is not None):
                raise ValueError("expert code branch does not permit router replay state")
            cfg = getattr(module, "config", None)
            if cfg is not None:
                if getattr(cfg, "moe_input_jitter_eps", None) is not None:
                    raise ValueError("expert code branch does not permit router input jitter")
                for name in ("moe_router_force_load_balancing", "moe_router_force_biased", "force_load_balancing"):
                    if getattr(cfg, name, False):
                        raise ValueError("expert code branch requires deterministic ordinary routing")
                if getattr(cfg, "moe_expert_capacity_factor", None) is not None:
                    raise ValueError("expert code branch does not permit token capacity dropping")
                if getattr(cfg, "moe_router_enable_expert_bias", False):
                    raise ValueError("expert code branch requires disabled dynamic expert bias")
                if getattr(cfg, "router_replay_action", None) is not None:
                    raise ValueError("expert code branch does not permit router replay state")

    def __call__(self, frame):
        if self.binding is None or self.adapter is None:
            raise RuntimeError("expert router provider must bind the native model first")
        if self.adapter._read.get() is not None or self.binding.fusion_scope._bound.get() is not None:
            raise RuntimeError("expert address forward must run outside every online-memory scope")
        if hasattr(self.adapter.ple_layer, "_delta_ngram_split_ple_precision"):
            raise RuntimeError("clean expert forward requires the original native PLE precision without a split wrapper")
        binding = self.binding
        self._check_deterministic(binding)
        clean = replace(frame, labels=None)
        inputs = binding._inputs(clean, query=False)
        if self.means.device != frame.input_ids.device:
            raise ValueError("calibration means must be placed on the native model device")
        batch, time = frame.input_ids.shape
        seen, handles, wrappers = {}, [], []
        def hook_for(number, site):
            def hook(module, args, output):
                if number in seen or not isinstance(output, Tensor):
                    raise ValueError("router-logit site must emit exactly one tensor once per forward")
                if site.layout == "TB":
                    expected = (time, batch, self.config.units)
                    value = output.transpose(0, 1)
                elif site.layout == "BT":
                    expected = (batch, time, self.config.units)
                    value = output
                else:
                    expected = (time * batch, self.config.units)
                    value = output.reshape(time, batch, self.config.units).transpose(0, 1)
                if output.shape != expected or not output.is_floating_point() or not bool(torch.isfinite(output).all()):
                    raise ValueError("router logits do not match the declared full-vocabulary layout")
                # Compress within each hook: do not retain all-layer logits.
                mean = self.means[number]
                ids = (value.float() - mean).argsort(dim=-1, descending=True, stable=True)[..., :self.config.top_k]
                seen[number] = ids.sort(-1).values.detach().clone()
            return hook
        def stop(module, args):
            raise _StopBeforeVocabularyHead()
        try:
            for number, site in enumerate(self.sites):
                module = binding.model.get_submodule(site.module_path)
                hook = hook_for(number, site)
                if site.capture == "module_output":
                    handles.append(module.register_forward_hook(hook))
                else:
                    previous, had_instance = module.gating, "gating" in module.__dict__
                    prior_instance = module.__dict__.get("gating")
                    def wrapped(*args, _previous=previous, _hook=hook, _module=module, **kwargs):
                        output = _previous(*args, **kwargs)
                        _hook(_module, args, output)
                        return output
                    module.gating = wrapped
                    wrappers.append((module, wrapped, had_instance, prior_instance))
            handles.append(binding.output_layer.register_forward_pre_hook(stop))
            with torch.no_grad():
                def clean_call():
                    try:
                        binding.model(**inputs)
                    except _StopBeforeVocabularyHead:
                        return None
                    raise RuntimeError("clean expert forward did not reach the vocabulary head")
                self.adapter.run_native(clean_call, input_ids=frame.input_ids, valid_mask=frame.address_mask,
                    owner_ids=torch.tensor([frame.owner_id], dtype=torch.int64, device=frame.input_ids.device),
                    mode="evidence", state=None)
            if len(seen) != self.config.layers:
                raise ValueError("clean expert forward missed an explicitly bound router-logit site")
            result = torch.stack([seen[i] for i in range(self.config.layers)], -2)
            validate_codes(result, self.config, shape=frame.input_ids.shape, device=frame.input_ids.device)
            return result
        finally:
            for handle in handles:
                handle.remove()
            displaced = False
            for module, wrapper, had_instance, prior_instance in reversed(wrappers):
                if module.__dict__.get("gating") is not wrapper:
                    displaced = True
                elif had_instance:
                    module.gating = prior_instance
                else:
                    delattr(module, "gating")
            if displaced:
                raise RuntimeError("expert router capture was displaced during its scoped forward")
