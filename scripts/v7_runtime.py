"""V7 write-budget memory and bounded rolling reader over the frozen V6 base.

V6 modules remain unchanged. The two arms construct exactly the same writer;
only the existing R/X target contract differs. All persistent values are raw:
the recomputed row mask is applied on reads, never compounded into storage.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, fields, is_dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from torch import Tensor, nn

from looped_delta_ngram.memory.v4 import smooth_target_cap
from looped_delta_ngram.memory.v6 import V6Memory
from looped_delta_ngram.memory.next_token import (FEATURE_MODE as NEXT_TOKEN_FEATURE_MODE,
    NEXT_TOKEN_SEMANTICS, event_successor_features, output_successors, zero_projection)
from looped_delta_ngram.model.frozen_qwen import FrozenQwenPilot
from train_v4_e01 import tensor_hash
from v6_runtime import V6Runner, build_runner as build_v6_runner
from v6_single_gate_runtime import SingleReadoutGate, SingleGateRunner
from v6_rolling_gate_runtime import (AppearanceSlot, RollingGateState,
    RollingReadoutGate, RollingResidual, RollingGatePilot)
from v7_budget import SCHEMA as WRITE_BUDGET_SCHEMA, TEMPERATURE_FLOOR, solve_write_budget
from v7_text_contract import render_question, text_contract, tokenize_source_blocks
from v7_full_frequency import FullKeyFrequency, SCHEMA as FULL_FREQUENCY_SCHEMA, SMOOTHING


RUNTIME_SCHEMA = "v7_convex_gate_independent_score_runtime_v5"
INITIALIZATION_SCHEMA = "v7_convex_gate_independent_score_initialization_v5"
GATE_OUTPUTS = ("alpha", "beta", "drop", "score")
GATE_INITIAL_PROBABILITIES = (.45, .45, .10)
NEARZERO_NORM_CAP_RATIO = 1e-12
WRITE_SEMANTICS = {
    "gate_old_input": "stopgrad(raw old row) in both old and target-old gate features; target remains differentiable",
    "gate_state_gradient": "local updated-row derivative mean(alpha)*I under detached source features; no global contraction guarantee",
    "mixed_code": "mean(alpha.detach)*old + mean(beta.detach*code)",
    "code_weight_sum": "mean(alpha.detach)*old_sum + mean(beta.detach)",
    "occurrence_value": "current block mean(smooth_cap(target)); no beta weighting",
    "occurrence_code": "current block mean(code); no beta weighting",
    "first_occurrence_cache": "raw occurrence value/code kept pending until second same-key write; no duplicated first-write read slot",
}
FIXED_EMA_RUNTIME_SCHEMA = "v7_fixed_bias_corrected_ema_runtime_v1"
FIXED_EMA_INITIALIZATION_SCHEMA = "v7_fixed_bias_corrected_ema_initialization_v1"
V75_RUNTIME_SCHEMA = "v75_first_input_then_output_next_token_runtime_v1"
V75_INITIALIZATION_SCHEMA = "v75_first_input_then_output_next_token_initialization_v1"
FIXED_EMA_WRITE_SEMANTICS = {
    "gate_old_input": "stopgrad(raw old row) in both old and target-old score features; target remains differentiable",
    "gate_state_gradient": "fixed (1-w_n)*I through the old row, with the full differentiable write chain retained",
    "write_weight": "w_n=(1-alpha)/(1-alpha**n), first w_1=1; n is this key's actual write-block count including this write",
    "within_block": "mean all collision-resolved same-key capped targets, then one EMA update and one count increment",
    "counter_reset": "reset on collision replacement or physical budget pruning, as for all per-key state",
    "mixed_value": "(1-w_n)*raw_delta + w_n*mean(smooth_cap(target)); no post-mix cap",
    "mixed_code": "(1-w_n)*old_code + w_n*mean(code), with full code gradient",
    "code_weight_sum": "(1-w_n)*old_sum + w_n",
    "occurrence_value": "current block mean(smooth_cap(target)); no EMA weighting",
    "occurrence_code": "current block mean(code); no EMA weighting",
    "first_occurrence_cache": "raw occurrence value/code kept pending until second same-key write; no duplicated first-write read slot",
}
_FULL_FREQUENCY_CACHE = OrderedDict()


def _validate_write_mode(write_mode, fixed_ema_alpha):
    if write_mode not in ("learned_simplex", "fixed_bias_corrected_ema"):
        raise ValueError("unsupported V7 write_mode: " + str(write_mode))
    if isinstance(fixed_ema_alpha, bool) or not isinstance(fixed_ema_alpha, (int, float)):
        raise ValueError("fixed_ema_alpha must be a finite number in [0, 1)")
    if not math.isfinite(fixed_ema_alpha) or not 0 <= fixed_ema_alpha < 1:
        raise ValueError("fixed_ema_alpha must be a finite number in [0, 1)")


def _validate_next_token_feature(write_mode, next_token_feature):
    if next_token_feature not in ("none", NEXT_TOKEN_FEATURE_MODE):
        raise ValueError("unsupported next_token_feature: " + str(next_token_feature))
    if next_token_feature != "none" and write_mode != "fixed_bias_corrected_ema":
        raise ValueError("V7.5 next-token features require fixed_bias_corrected_ema")


def fixed_ema_write_weight(counts, alpha=.99):
    """Bias-corrected EMA weight for positive per-key write-block counts."""
    _validate_write_mode("fixed_bias_corrected_ema", alpha)
    if not torch.is_tensor(counts) or counts.is_floating_point() or counts.dtype == torch.bool:
        raise ValueError("EMA counts must be an integer tensor")
    if bool((counts < 1).any()):
        raise ValueError("EMA counts must include the current write and be positive")
    if alpha == 0:
        return torch.ones_like(counts, dtype=torch.float64)
    # expm1 avoids cancellation for alpha near one; first-write identity is
    # explicit rather than depending on floating-point division rounding.
    weights = (1. - alpha) / -torch.expm1(counts.double() * math.log(alpha))
    return torch.where(counts == 1, torch.ones_like(weights), weights)


def _frequency_file_signature(paths):
    result = []
    for path in paths:
        stat = path.stat()
        result.append((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino))
    return tuple(result)


def _require_full_frequency_audit(frequencies):
    manifest = frequencies.manifest
    check = manifest.get("old_frequency_check")
    if (not isinstance(check, dict) or check.get("schema") != "v7_full_frequency_legacy_check_v1"
            or check.get("status") != "complete" or check.get("differences") != 0
            or check.get("all_old_counts_identical") is not True
            or check.get("all_nonzero_counts_identical") is not True
            or check.get("all_tracked_zero_counts_identical") is not True
            or check.get("complete_json_parsed") is not True
            or not check.get("base_frequency_sha256") or not check.get("base_receipt_sha256")
            or check.get("documents") != frequencies.documents or check.get("segment_length") != 128
            or check.get("normalization") != frequencies.normalization
            or check.get("vocabulary_sha256") != frequencies.vocabulary_sha256
            or check.get("smoothing") != SMOOTHING
            or check.get("pool_sha256") != manifest["pool"]["sha256"]
            or check.get("pool_manifest_sha256") != manifest["pool"]["manifest_sha256"]):
        raise ValueError("formal V7 requires a complete full-frequency legacy-count audit")
    fields = ("checked_old_nonzero", "checked_old_explicit_zero", "checked_old_tracked_keys",
              "checked_old_tracked_zero", "checked_old_count_entries")
    if any(type(check.get(name)) is not int or check[name] < 0 for name in fields):
        raise ValueError("invalid full-frequency audit cardinalities")
    if (check["checked_old_nonzero"] + check["checked_old_explicit_zero"] != check["checked_old_count_entries"]
            or (check.get("legacy_tracked_keys_present") is True
                and check["checked_old_nonzero"] + check["checked_old_tracked_zero"] != check["checked_old_tracked_keys"])):
        raise ValueError("inconsistent full-frequency audit cardinalities")


def load_full_frequency(path, normalizer=None):
    """Verify once per immutable artifact version; reuse mmap arrays in-process.

    Cache hits check only bound-file stat identities and the caller's tokenizer.
    World writes and reads retain this object and never reload or hash the table.
    """
    path = Path(path).resolve()
    expected_vocabulary = None if normalizer is None else normalizer.vocabulary_fingerprint()
    cache_key = str(path)
    cached = _FULL_FREQUENCY_CACHE.get(cache_key)
    if cached is not None:
        frequencies, paths, signature = cached
        if _frequency_file_signature(paths) == signature:
            if expected_vocabulary is not None and expected_vocabulary != frequencies.vocabulary_sha256:
                raise ValueError("full frequency tokenizer vocabulary differs from the runtime")
            _FULL_FREQUENCY_CACHE.move_to_end(cache_key)
            return frequencies
        del _FULL_FREQUENCY_CACHE[cache_key]
    frequencies = FullKeyFrequency.load(path, normalizer)
    _require_full_frequency_audit(frequencies)
    manifest = frequencies.manifest
    records = [manifest["normalized_pieces"], manifest["token_id_to_piece_id"],
               manifest["old_frequency_check"]["audit_file"]]
    records += [record[name] for record in manifest["orders"].values() for name in ("keys", "df")]
    paths = (path, *sorted({path.parent / record["file"] for record in records}))
    _FULL_FREQUENCY_CACHE[cache_key] = (frequencies, paths, _frequency_file_signature(paths))
    while len(_FULL_FREQUENCY_CACHE) > 4:
        _FULL_FREQUENCY_CACHE.popitem(last=False)
    return frequencies


def full_frequency_contract(frequencies):
    """Bind the manifest, every array and its original-corpus/count audit."""
    if not isinstance(frequencies, FullKeyFrequency):
        raise TypeError("formal V7 requires the complete sorted-array frequency table")
    _require_full_frequency_audit(frequencies)
    manifest = frequencies.manifest
    return json.loads(json.dumps({"schema": "v7_full_frequency_runtime_binding_v1",
        "table_schema": FULL_FREQUENCY_SCHEMA, "manifest_sha256": frequencies.source_sha256,
        "manifest_content_sha256": manifest["content_sha256"],
        "documents": frequencies.documents, "segment_length": 128, "normalization": frequencies.normalization,
        "vocabulary_sha256": frequencies.vocabulary_sha256, "smoothing": SMOOTHING,
        "missing_key_df": 0, "tracked_keys": None, "total_keys": len(frequencies.counts),
        "storage": "read-only sorted uint64 codes and uint32 df mmap; no full key dictionary",
        "pool": manifest["pool"], "tokenizer": manifest["tokenizer"],
        "normalized_pieces": manifest["normalized_pieces"], "token_id_to_piece_id": manifest["token_id_to_piece_id"],
        "orders": manifest["orders"], "old_frequency_check": manifest["old_frequency_check"]},
        sort_keys=True, allow_nan=False))


def _build_v6_with_full_frequency(config):
    """Use the frozen V6 constructor with a private loader binding only."""
    template = build_v6_runner
    if not isinstance(template, FunctionType):
        raise TypeError("the frozen V6 constructor must be a Python function")
    construct = FunctionType(template.__code__,
        {**template.__globals__, "KeyFrequency": SimpleNamespace(load=load_full_frequency)},
        name=template.__name__, argdefs=template.__defaults__, closure=template.__closure__)
    construct.__kwdefaults__ = template.__kwdefaults__
    return construct(config)


def v7_protocol_contract(*, write_mode="learned_simplex", fixed_ema_alpha=.99,
                         next_token_feature="none"):
    _validate_write_mode(write_mode, fixed_ema_alpha)
    _validate_next_token_feature(write_mode, next_token_feature)
    contract = {
        "schema": RUNTIME_SCHEMA, "budget": 10., "slots": 2,
        "writer_seed": 17, "gate_output_order": list(GATE_OUTPUTS),
        "threeway_initial_probabilities": list(GATE_INITIAL_PROBABILITIES),
        "threeway_initial_weights": "zeros; biases are log probabilities",
        "threeway_gate": "per-event softmax(alpha_logit, beta_logit, drop_logit)",
        "alpha": "mean_event(alpha probability); alpha+beta+drop=1 per event",
        "score": "latest block mean independent raw score logit, with gradient",
        "score_initialization": "copy original V6 beta output weights and bias into the independent score column",
        "mixed_value": "mean(alpha)*raw_delta + mean(beta*smooth_cap(target)); no post-mix cap",
        "target_cap": "unchanged smooth_target_cap: C*tanh(norm/C)*target/norm, identity derivative at zero",
        **WRITE_SEMANTICS, "code_cap_scaling": False,
        "write_budget_schema": WRITE_BUDGET_SCHEMA,
        "temperature": "max(population_std(scores), 1.0).detach; equal, singleton and empty scores use 1.0",
        "temperature_floor": TEMPERATURE_FLOOR,
        "old_v7_checkpoint_compatible": False,
        "score_shift": "z_prime = raw_score - min(raw_scores).detach + T; only the budget uses shifted scores, beta and additions stay raw",
        "q": "q>=0; S<=B; q*(S-B)=0; binding active-set formula uses z_prime with differentiable q",
        "unbound_budget": "F<=B gives q=0 in the same clamp((z_prime-q*p)/T,0,1) formula; retain ordinary clamp boundary derivative",
        "budget_plateau": "finite legal saturated interval midpoint with zero subgradient; empty table returns empty mask",
        "budget_rounding": "conservative directed rounding; disclose deficit from min(F,B), separate from unused budget",
        "zero_mask": "physically remove key, value, code, public and pending occurrence slots, and counters",
        "source_read": "mask*raw_mixed; no routing or gamma",
        "qa_read": "gamma*mask*selected_slot", "read_code_dim": 64,
        "routing_temperature": 1., "initial_bias_gap": 1., "opening_warmup_updates": 0,
        "force_mixed": "mixed slot only; learned gamma remains enabled",
        "soft_read_training": False, "added_losses": [], "added_kappa": False,
        "frequency_table": {"schema": FULL_FREQUENCY_SCHEMA,
            "coverage": "all normalized 1-3 grams in the original fixed natural40M segments",
            "missing_key_df": 0, "smoothing": SMOOTHING,
            "legacy_counts": "all stored counts and all tracked zero counts verified identical",
            "storage": "sorted mmap arrays; no dataset-specific frequency extension"},
        "text_contract": text_contract(),
    }
    if write_mode == "fixed_bias_corrected_ema":
        for name in ("threeway_initial_probabilities", "threeway_initial_weights", "threeway_gate"):
            del contract[name]
        contract.update(schema=FIXED_EMA_RUNTIME_SCHEMA,
            write_mode=write_mode, fixed_ema_alpha=float(fixed_ema_alpha),
            gate_output_order=["score"], alpha="fixed EMA decay; not a learned output",
            score_initialization="preserve original V6 beta output weights and bias as the sole score output",
            score_shift="z_prime = raw_score - min(raw_scores).detach + T; only the budget uses shifted scores",
            learned_retention_outputs=False, **FIXED_EMA_WRITE_SEMANTICS)
    if next_token_feature != "none":
        contract.update(schema=V75_RUNTIME_SCHEMA, next_token_feature=next_token_feature,
                        next_token_semantics=dict(NEXT_TOKEN_SEMANTICS))
    return contract


def distribution(value):
    """Detached distribution with fixed quantiles; no per-row host transfers."""
    value = value.detach().float().reshape(-1)
    if not value.numel():
        return {"count": 0, "quantiles": None}
    levels = value.new_tensor([0., .01, .1, .25, .5, .75, .9, .99, 1.])
    quantiles = torch.quantile(value, levels).cpu().tolist()
    return {"count": value.numel(), "mean": float(value.mean().cpu()),
            "std": float(value.std(correction=0).cpu()),
            "quantile_levels": [0., .01, .1, .25, .5, .75, .9, .99, 1.],
            "quantiles": quantiles}


def gate_key_type_summary(memory, tokenizer, world, observations):
    """Detached event distributions, classified from normalized token keys.

    Complete focal-name token sequences take precedence over relation/time
    sequences. Partial name pieces are not guessed to be entity keys. Every
    collision-resolved event is counted once, including later-pruned rows.
    """
    from v7_question_contract import (SLOT_RETENTION_RELATIONS as RELATIONS,
        SLOT_RETENTION_TRAIN_PHRASES as TRAIN_PHRASES, SLOT_RETENTION_TEST_PHRASES as TEST_PHRASES)

    def pieces(text):
        return memory.normalizer(tokenizer.encode(" " + str(text), add_special_tokens=False))

    metadata = world.get("metadata", {})
    focal = metadata.get("focal_entity")
    names = [pieces(focal)] if focal else []
    relations = set(metadata.get("present_relations", ()))
    years = set()
    for event in metadata.get("source_events", ()):
        relations.update(relation for relation in RELATIONS if relation in event)
        if event.get("relation") in RELATIONS:
            relations.add(event["relation"])
        if event.get("year") is not None:
            years.add(str(event["year"]))
    terms = set(years)
    for relation in relations:
        for phrase in (RELATIONS.get(relation, relation),
                       *TRAIN_PHRASES.get(relation, ()), *TEST_PHRASES.get(relation, ())):
            terms.update(phrase.split())
    cues = [pieces(term) for term in sorted(terms)]

    def contains(key, sequence):
        return bool(sequence) and any(key[i:i + len(sequence)] == sequence
            for i in range(len(key) - len(sequence) + 1))

    groups = {name: [] for name in ("focal_name", "relation_or_time", "other")}
    for keys, probabilities in observations:
        indices = {name: [] for name in groups}
        for index, key in enumerate(keys):
            name = ("focal_name" if any(contains(key, term) for term in names) else
                    "relation_or_time" if any(contains(key, term) for term in cues) else "other")
            indices[name].append(index)
        for name, selected in indices.items():
            if selected:
                groups[name].append(probabilities[selected])
    result = {}
    for name, values in groups.items():
        value = torch.cat(values) if values else memory._zero_row.new_empty((0, 3))
        result[name] = {}
        for index, gate in enumerate(("alpha", "beta", "drop")):
            sample = value[:, index]
            boundaries = sample.new_tensor([i / 20 for i in range(1, 20)])
            bins = torch.bucketize(sample.contiguous(), boundaries, right=True)
            result[name][gate] = {**distribution(sample),
                "histogram_bin_edges": [i / 20 for i in range(1, 20)],
                "histogram_counts": torch.bincount(bins, minlength=20).cpu().tolist()}
    return result


@torch.no_grad()
def row_norm_diagnostics(values, caps):
    """Compact observations of actual tensors, without a full FP64 copy.

    FP32 max scaling avoids square underflow/overflow. Only the per-row
    scaling factors and resulting norms use FP64; no diagnostic enters the
    training graph. Near-zero means norm/cap <= the reported fixed threshold.
    """
    value = values.detach().float()
    caps = caps.detach().double()
    native = value.norm(dim=-1)
    maximum = value.abs().amax(dim=-1)
    scale = maximum.clamp_min(torch.finfo(value.dtype).tiny)
    stable = scale.double() * (value / scale[:, None]).norm(dim=-1).double()
    ratio = stable / caps
    finite_components = torch.isfinite(value).all(dim=-1)
    finite_native, finite_stable = torch.isfinite(native), torch.isfinite(stable)
    finite_ratio = torch.isfinite(ratio)
    low = lambda v, mask: torch.where(mask, v, torch.full_like(v, torch.inf)).min()
    high = lambda v, mask: torch.where(mask, v, torch.full_like(v, -torch.inf)).max()
    numbers = torch.stack((finite_components.sum().double(), finite_native.sum().double(),
        finite_stable.sum().double(), (native == 0).sum().double(), (maximum == 0).sum().double(),
        ((native == 0) & (maximum > 0) & finite_components).sum().double(),
        ((ratio <= NEARZERO_NORM_CAP_RATIO) & finite_ratio).sum().double(),
        low(stable, finite_stable), high(stable, finite_stable),
        low(ratio, finite_ratio), high(ratio, finite_ratio), finite_ratio.sum().double(),
        ((ratio <= NEARZERO_NORM_CAP_RATIO) & (maximum > 0) & finite_ratio).sum().double())).cpu().tolist()
    count = len(value)
    return {"rows": count, "all_components_finite": numbers[0] == count,
        "all_finite": numbers[0] == numbers[1] == numbers[2] == numbers[11] == count,
        "nonfinite_component_rows": count - int(numbers[0]),
        "native_nonfinite_norm_rows": count - int(numbers[1]),
        "stable_nonfinite_norm_rows": count - int(numbers[2]),
        "native_zero_norm_rows": int(numbers[3]), "exact_zero_component_rows": int(numbers[4]),
        "native_zero_with_nonzero_components_rows": int(numbers[5]),
        "nearzero_rows": int(numbers[6]), "nearzero_nonzero_rows": int(numbers[12]),
        "nearzero_norm_cap_ratio_threshold": NEARZERO_NORM_CAP_RATIO,
        "stable_norm_min": numbers[7] if numbers[2] else None,
        "stable_norm_max": numbers[8] if numbers[2] else None,
        "stable_norm_over_cap_min": numbers[9] if numbers[11] else None,
        "stable_norm_over_cap_max": numbers[10] if numbers[11] else None}


def summarize_norm_diagnostics(blocks):
    result = {"blocks": len(blocks), "nearzero_norm_cap_ratio_threshold": NEARZERO_NORM_CAP_RATIO,
        "method": "FP32 max-scaled L2 with FP64 per-row scale product; original FP32 norm also observed",
        "scope": "actual capped targets and updated mixed rows before budget pruning; repeated writes counted per block",
        "gradient_scope": "forward tensor diagnostics only; final parameter gradients are checked separately by train_update"}
    for name in ("target", "mixed"):
        rows = [block[name] for block in blocks]
        aggregate = {"rows": sum(row["rows"] for row in rows),
            "all_components_finite": all(row["all_components_finite"] for row in rows),
            "all_finite": all(row["all_finite"] for row in rows)}
        for field in ("nonfinite_component_rows", "native_nonfinite_norm_rows", "stable_nonfinite_norm_rows",
                      "native_zero_norm_rows", "exact_zero_component_rows", "native_zero_with_nonzero_components_rows",
                      "nearzero_rows", "nearzero_nonzero_rows"):
            aggregate[field] = sum(row[field] for row in rows)
        for field in ("stable_norm_min", "stable_norm_max", "stable_norm_over_cap_min", "stable_norm_over_cap_max"):
            values = [row[field] for row in rows if row[field] is not None]
            aggregate[field] = (min(values) if field.endswith("min") else max(values)) if values else None
        result[name] = aggregate
    return result


def state_fingerprint(state):
    """Hash every tensor byte, including small changes hidden by Tensor repr."""
    digest = hashlib.sha256()

    def visit(value):
        if isinstance(value, Tensor):
            tensor = value.detach().cpu().contiguous()
            digest.update(b"tensor")
            digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
            flat = tensor.reshape(-1)
            # A singleton strided view can count as contiguous while its byte
            # reinterpretation still requires a unit stride.
            if flat.stride(-1) != 1:
                flat = flat.clone(memory_format=torch.contiguous_format)
            digest.update(flat.view(torch.uint8).numpy().tobytes())
        elif is_dataclass(value):
            digest.update(type(value).__qualname__.encode())
            for item in fields(value):
                digest.update(item.name.encode())
                visit(getattr(value, item.name))
        elif isinstance(value, dict):
            digest.update(b"dict")
            for key in sorted(value, key=repr):
                visit(key)
                visit(value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(type(value).__name__.encode())
            digest.update(str(len(value)).encode())
            for item in value:
                visit(item)
        else:
            digest.update(json.dumps(value, sort_keys=True, allow_nan=False).encode())
            digest.update(b"\0")

    visit(state)
    return digest.hexdigest()


class V7ReadoutGate(RollingReadoutGate):
    def __init__(self, feature_dim, hidden_size, *, code_dim=64, seed=17):
        # The old rolling constructor deliberately rejects gap <=2. V7's gap
        # is 1, so initialize the shared scalar/code gate directly.
        SingleReadoutGate.__init__(self, feature_dim, hidden_size, code_dim=code_dim, seed=seed)
        self.slots, self.temperature = 2, 1.
        self.bias_mixed = nn.Parameter(torch.tensor(1.))
        self.bias_occurrence = nn.Parameter(torch.tensor(0.))
        self.force_mixed = False

    def route(self, codes, hidden, available):
        result = super().route(codes, hidden, available)
        active = getattr(self, "_read_path_active", None)
        if active is not None:
            active["selected"] = result[1].detach()
        return result

    def openings(self, codes, hidden):
        result = super().openings(codes, hidden)
        active = getattr(self, "_read_path_active", None)
        if active is not None:
            active["openings"] = result[0].detach()
        return result

    def reset_stats(self):
        super().reset_stats()
        self._opening_histogram = None
        self._ell_histogram = None

    @torch.no_grad()
    def _record(self, openings, ell, hits):
        super()._record(openings, ell, hits)
        if not hits.any():
            return
        # Include tails as separate bins; ell is the inherited pre-sigmoid
        # opening score. The post-sigmoid/pre-clamp score is also reported.
        opening_bins = torch.linspace(0., 1., 21, device=openings.device)[1:-1]
        ell_bins = openings.new_tensor([-20., -10., -5., -2., -1., 0., 1., 2., 3., 4., 5., 10., 20.])
        gh = torch.bincount(torch.bucketize(openings[hits], opening_bins), minlength=20)
        eh = torch.bincount(torch.bucketize(ell[hits], ell_bins), minlength=14)
        self._opening_histogram = gh if self._opening_histogram is None else self._opening_histogram + gh
        self._ell_histogram = eh if self._ell_histogram is None else self._ell_histogram + eh

    def stats(self):
        result = super().stats()
        result.update(opening_bin_edges=[i / 20 for i in range(1, 20)],
            opening_histogram=None if self._opening_histogram is None else self._opening_histogram.cpu().tolist(),
            ell_bin_edges=[-20., -10., -5., -2., -1., 0., 1., 2., 3., 4., 5., 10., 20.],
            ell_histogram=None if self._ell_histogram is None else self._ell_histogram.cpu().tolist())
        if result["ell_min"] is not None:
            f = lambda x: -self.delta + (1 + 2 * self.delta) * torch.sigmoid(torch.tensor(x)).item()
            result["pre_clamp_score_min"] = f(result["ell_min"])
            result["pre_clamp_score_max"] = f(result["ell_max"])
        return result


@dataclass
class V7State(RollingGateState):
    scores: dict[tuple[int, int], Tensor] = field(default_factory=dict)
    masks: dict[tuple[int, int], Tensor] = field(default_factory=dict)
    pending_appearance_slots: dict[tuple[int, int], AppearanceSlot] = field(default_factory=dict)
    alpha_values: list[Tensor] = field(default_factory=list)
    drop_values: list[Tensor] = field(default_factory=list)
    alpha_logits: list[Tensor] = field(default_factory=list)
    beta_logits: list[Tensor] = field(default_factory=list)
    drop_logits: list[Tensor] = field(default_factory=list)
    score_logits: list[Tensor] = field(default_factory=list)
    same_key_cosines: list[Tensor] = field(default_factory=list)
    budget_history: list[dict] = field(default_factory=list)
    norm_history: list[dict] = field(default_factory=list)

    def fork(self):
        original = super().fork()
        return V7State(**vars(original), scores=dict(self.scores), masks=dict(self.masks),
            pending_appearance_slots=dict(self.pending_appearance_slots),
            alpha_values=list(self.alpha_values), drop_values=list(self.drop_values),
            alpha_logits=list(self.alpha_logits), beta_logits=list(self.beta_logits),
            drop_logits=list(self.drop_logits), score_logits=list(self.score_logits),
            same_key_cosines=list(self.same_key_cosines), budget_history=list(self.budget_history),
            norm_history=list(self.norm_history))

    def detach(self):
        result = super().detach()
        result.scores = {row: value.detach() for row, value in self.scores.items()}
        result.masks = {row: value.detach() for row, value in self.masks.items()}
        result.pending_appearance_slots = {
            row: AppearanceSlot(slot.block_id, slot.value.detach(), slot.code.detach())
            for row, slot in self.pending_appearance_slots.items()}
        result.alpha_values = [v.detach() for v in self.alpha_values]
        result.drop_values = [v.detach() for v in self.drop_values]
        result.alpha_logits = [v.detach() for v in self.alpha_logits]
        result.beta_logits = [v.detach() for v in self.beta_logits]
        result.drop_logits = [v.detach() for v in self.drop_logits]
        result.score_logits = [v.detach() for v in self.score_logits]
        result.same_key_cosines = [v.detach() for v in self.same_key_cosines]
        return result

    def storage_stats(self):
        result = super().storage_stats()
        extra = sum(v.numel() * v.element_size() for d in (self.scores, self.masks) for v in d.values())
        result["logical_bytes_by_component"]["scores_and_masks"] = extra
        result["logical_table_tensor_bytes"] += extra
        pending = {"pending_occurrence_values": [s.value for s in self.pending_appearance_slots.values()],
                   "pending_occurrence_codes": [s.code for s in self.pending_appearance_slots.values()]}
        for name, tensors in pending.items():
            logical = sum(v.numel() * v.element_size() for v in tensors)
            result["logical_bytes_by_component"][name] = logical
            result["logical_table_tensor_bytes"] += logical
        result["pending_occurrence_slots"] = len(self.pending_appearance_slots)
        # Recompute unique storage including all table components.
        values = [v for d in (self.delta, self.codes, self.weight_sums, self.scores, self.masks) for v in d.values()]
        values += [v for slots in self.appearance_slots.values() for s in slots for v in (s.value, s.code)]
        values += [v for tensors in pending.values() for v in tensors]
        stores = {(str(v.device), v.untyped_storage().data_ptr()): v.untyped_storage().nbytes() for v in values}
        result["unique_table_tensor_storage_bytes"] = sum(stores.values())
        return result


class V7Memory(V6Memory):
    budget = 10.
    write_mode = "learned_simplex"
    fixed_ema_alpha = .99

    def empty(self, owner="content_only"):
        return V7State(owner=owner)

    def _apply_budget(self, result):
        rows = sorted(result.delta)
        if not rows:
            return result
        scores = torch.stack([result.scores[row] for row in rows])
        frequencies = torch.tensor([self.frequencies.probability(result.row_keys[row]) for row in rows],
                                   device=scores.device, dtype=torch.float64)
        projection = solve_write_budget(scores, frequencies, budget=self.budget)
        retained = (projection.m.detach() > 0).cpu().tolist()
        with torch.no_grad():
            temperature = float(projection.T.cpu())
            adjusted = projection.shifted_scores.detach() - projection.q.detach().double() * frequencies.double()
            lower = adjusted[projection.m == 0]
            middle = adjusted[(projection.m > 0) & (projection.m < 1)]
            upper = adjusted[projection.m == 1]
            gap = lambda a, b: None if not a.numel() or not b.numel() else float((b.min() - a.max()).cpu())
            result.budget_history.append({"block": result.commits["D1"], "bound": projection.bound,
                "rows_before": len(rows), "rows_after": sum(retained),
                "frequency_sum_before": float(projection.frequency_sum.cpu()),
                "weighted_sum": float(projection.weighted_sum.cpu()),
                "q": float(projection.q.detach().cpu()), "T": temperature,
                "T_at_floor": temperature == TEMPERATURE_FLOOR,
                "score_min": float(projection.score_min.cpu()),
                "budget_slack": float(self.budget - projection.weighted_sum.cpu()),
                "complementarity_residual_after_rounding": float((projection.q.detach() * (projection.weighted_sum - self.budget)).abs().cpu()),
                "rounding_deficit": float(projection.rounding_deficit.cpu()),
                "active_rows": int(projection.active.sum().cpu()), "upper_rows": int(projection.upper.sum().cpu()),
                "score_distribution_before": distribution(scores),
                "shifted_score_distribution_before": distribution(projection.shifted_scores),
                "mask_distribution_before": distribution(projection.m),
                "lower_adjusted_score_gap": gap(lower, middle if middle.numel() else upper),
                "upper_adjusted_score_gap": gap(middle if middle.numel() else lower, upper)})
        row_dicts = (result.delta, result.row_keys, result.row_caps, result.counts, result.codes,
            result.weight_sums, result.appearance_slots, result.pending_appearance_slots,
            result.last_block_ids, result.scores, result.masks)
        for index, row in enumerate(rows):
            if retained[index]:
                result.masks[row] = projection.m[index].clone()
            else:
                for mapping in row_dicts:
                    mapping.pop(row, None)
        return result

    def write(self, state, stage, token_ids, hidden, observed_embeddings, *, feature_quadruples=None,
              next_output_embeddings=None):
        if stage != "D1" or not isinstance(state, V7State):
            raise ValueError("V7 requires D1 writes into a fresh V7State")
        tokens = list(token_ids)
        expected = (len(tokens), self.config.hidden_size)
        if tuple(hidden.shape) != expected or tuple(observed_embeddings.shape) != expected:
            raise ValueError(f"writer features must have shape {expected}")
        if feature_quadruples is None or tuple(feature_quadruples.shape) != (len(tokens), 4*self.config.hidden_size):
            raise ValueError("V7 requires the V6 bidirectional feature quadruples")
        use_next = getattr(self, "next_token_feature", "none") != "none"
        if use_next and (next_output_embeddings is None or tuple(next_output_embeddings.shape) != expected):
            raise ValueError("V7.5 requires next_output_embeddings aligned to the source block")
        if not use_next and next_output_embeddings is not None:
            raise ValueError("next_output_embeddings require the explicit V7.5 feature mode")
        result = state.fork()
        all_events = self.events_for(tokens)
        winners = {(head, bucket): key for _, head, bucket, key in all_events}
        events = [event for event in all_events if event[3] == winners[(event[1], event[2])]]
        result.collision_dropped_events += len(all_events) - len(events)
        result.commits["D1"] += 1
        if not events:
            return self._apply_budget(result)
        rows = sorted(winners)
        mapping = {row: i for i, row in enumerate(rows)}
        device = self._zero_row.device
        inverse = torch.tensor([mapping[(h, b)] for _, h, b, _ in events], device=device)
        positions = torch.tensor([p for p, _, _, _ in events], device=device)
        heads = torch.tensor([h for _, h, _, _ in events], device=device)
        same = [state.row_keys.get(row) == winners[row] for row in rows]
        old = torch.stack([state.delta.get(row, self._zero_row) if keep else self._zero_row for row, keep in zip(rows, same)])
        count_values = [state.counts.get(row, 0) if keep else 0 for row, keep in zip(rows, same)]
        counts = old.new_tensor(count_values)
        caps_by_row = [self.cap_for_key(winners[row]) for row in rows]
        row_caps = old.new_tensor(caps_by_row)
        caps = row_caps[inverse]
        dtype = self.W1.head_embedding.weight.dtype
        features = torch.cat((feature_quadruples[positions].to(dtype), self.W1.head_embedding(heads)), -1)
        if use_next:
            extra = event_successor_features(observed_embeddings, next_output_embeddings,
                                             positions, counts[inverse]).to(dtype)
            target_head = self.W1.target_head
            preactivation = target_head[0](features) + self.W1.next_token_projection(extra)
            raw_target = target_head[2](target_head[1](preactivation)).float()
        else:
            raw_target = self.W1.target_head(features).float()
        target = smooth_target_cap(raw_target, caps)
        old_for_gate = old[inverse].detach()
        logits = self.W1.gate_head(torch.cat((features, old_for_gate.to(dtype),
            (target-old_for_gate).to(dtype), counts[inverse].to(dtype).log1p()[:, None]), -1)).float()
        fixed_ema = self.write_mode == "fixed_bias_corrected_ema"
        expected_outputs = 1 if fixed_ema else len(GATE_OUTPUTS)
        if logits.shape != (len(events), expected_outputs):
            raise ValueError(f"V7 {self.write_mode} requires {expected_outputs} gate outputs")
        multiplicity = torch.bincount(inverse, minlength=len(rows)).to(old.dtype)
        mean = lambda v: v.new_zeros((len(rows),) + v.shape[1:]).index_add(0, inverse, v) / multiplicity.reshape((-1,) + (1,)*(v.ndim-1))
        occurrence_values = mean(target)
        if fixed_ema:
            # Count distinct write blocks, never event multiplicity. Updating
            # the block mean once gives each key exactly one EMA step.
            current_counts = torch.tensor([n + 1 for n in count_values], device=device, dtype=torch.long)
            beta_means = fixed_ema_write_weight(current_counts, self.fixed_ema_alpha).to(old.dtype)
            alpha_means = 1. - beta_means
            alpha, beta = alpha_means[inverse], beta_means[inverse]
            drop = torch.zeros_like(beta)
            additions = beta_means[:, None] * occurrence_values
            score_means = mean(logits[:, 0])
        else:
            alpha, beta, drop = logits[:, :3].softmax(dim=-1).unbind(dim=-1)
            additions = mean(beta[:, None] * target)
            alpha_means, score_means = mean(alpha), mean(logits[:, 3])
            beta_means = mean(beta.detach())
        observation_buffer = getattr(self, "_gate_event_buffer", None)
        if observation_buffer is not None:
            observation_buffer.append((tuple(event[3] for event in events),
                torch.stack((alpha, beta, drop), dim=-1).detach()))
        # A convex combination of the old row, capped targets and the zero
        # drop value stays within the same cap without a norm/division path.
        updated = alpha_means[:, None] * old + additions
        result.norm_history.append({"block": result.commits["D1"],
            "target": row_norm_diagnostics(target, caps),
            "mixed": row_norm_diagnostics(updated, row_caps)})
        gate = self.W1.readout_gate
        codes = gate.encode(features)
        alpha_code_means = alpha_means.detach()
        occurrence_codes = mean(codes)
        code_additions = (beta_means[:, None] * occurrence_codes if fixed_ema
                          else mean(beta.detach()[:, None] * codes))
        block_id = state.commits["D1"]
        for i, row in enumerate(rows):
            if row in state.row_keys and not same[i]:
                result.collision_replacements += 1
            old_code = state.codes[row] if same[i] else codes.new_zeros(gate.code_dim)
            old_sum = state.weight_sums[row] if same[i] else codes.new_zeros(())
            result.delta[row] = updated[i].clone()
            result.row_keys[row] = winners[row]
            result.row_caps[row] = caps_by_row[i]
            result.counts[row] = (state.counts.get(row, 0) if same[i] else 0) + 1
            result.scores[row] = score_means[i].clone()
            result.codes[row] = alpha_code_means[i] * old_code + code_additions[i]
            result.weight_sums[row] = alpha_code_means[i] * old_sum + beta_means[i]
            result.last_block_ids[row] = block_id
            current = AppearanceSlot(block_id, occurrence_values[i].clone(), occurrence_codes[i].clone())
            if not same[i]:
                result.appearance_slots.pop(row, None)
                # Do not expose a duplicate candidate on the first write. Keep
                # the unweighted source representation for a later recurrence.
                result.pending_appearance_slots[row] = current
                continue
            previous = state.appearance_slots.get(row, ())
            if state.counts[row] == 1:
                if row not in state.pending_appearance_slots:
                    raise RuntimeError("first occurrence raw slot is missing from V7 state")
                previous = (state.pending_appearance_slots[row],)
            result.pending_appearance_slots.pop(row, None)
            result.appearance_slots[row] = (previous + (current,))[-gate.slots:]
        keep = torch.tensor(same, device=device, dtype=torch.bool)
        if keep.any():
            result.same_key_cosines.append(torch.nn.functional.cosine_similarity(old[keep], updated[keep], dim=-1).detach())
        result.events["D1"] += len(events)
        result.beta_values["D1"].append(beta.detach())
        if not fixed_ema:
            result.alpha_logits.append(logits[:, 0].detach())
            result.beta_logits.append(logits[:, 1].detach())
            result.drop_logits.append(logits[:, 2].detach())
        result.score_logits.append(logits[:, 0 if fixed_ema else 3].detach())
        result.alpha_values.append(alpha.detach())
        result.drop_values.append(drop.detach())
        result.cap_observations.append((raw_target.detach().norm(dim=-1), caps.detach()))
        return self._apply_budget(result)

    def read(self, state, token_ids, start=0, allowed_orders=(1, 2, 3)):
        traces = self.read_trace(state, token_ids, start=start, allowed_orders=allowed_orders)
        if not traces:
            return self._zero_row.new_empty((0, self.config.row_dim))
        return torch.stack([self._zero_row if t["row"] is None else
            state.masks[t["row"]] * state.delta[t["row"]] for t in traces])

    def gated_read(self, state, token_ids, start=0, allowed_orders=(1, 2, 3)):
        traces = self.read_trace(state, token_ids, start=start, allowed_orders=allowed_orders)
        gate = self.W1.readout_gate
        zero_value, zero_code = self._zero_row, gate.code_projection.weight.new_zeros(gate.code_dim)
        values, codes, masks = [], [], []
        for item in traces:
            row = item["row"]
            slots = () if row is None else state.appearance_slots.get(row, ())
            scale = 0. if row is None else state.masks[row]
            values.append(torch.stack([zero_value if row is None else state.delta[row]] +
                [s.value for s in slots] + [zero_value] * (gate.slots-len(slots))) * scale)
            codes.append(torch.stack([zero_code if row is None else state.codes[row]] +
                [s.code for s in slots] + [zero_code] * (gate.slots-len(slots))))
            masks.append([True] + [True]*len(slots) + [False]*(gate.slots-len(slots)))
        values = torch.stack(values) if values else zero_value.new_empty((0, gate.slots+1, len(zero_value)))
        codes = torch.stack(codes) if codes else zero_code.new_empty((0, gate.slots+1, len(zero_code)))
        available = torch.tensor(masks, device=zero_value.device, dtype=torch.bool).reshape(-1, gate.slots+1)
        hits = torch.tensor([t["row"] is not None for t in traces], device=zero_value.device, dtype=torch.bool)
        residual = RollingResidual(values, codes, hits, gate, available)
        observer = getattr(self, "_read_path_observer", None)
        if observer is not None:
            from v7_read_path_age import observed_residual
            return observed_residual(residual, observer, traces, state)
        return residual

    @torch.no_grad()
    def diagnostics(self, state):
        rows = sorted(state.delta)
        cat = lambda values: torch.cat([v.reshape(-1) for v in values]) if values else self._zero_row.new_empty(0)
        fill = cat([state.delta[r].norm()/state.row_caps[r] for r in rows])
        frequency_sum = sum(self.frequencies.probability(state.row_keys[r]) for r in rows)
        probabilities = torch.stack((cat(state.alpha_values), cat(state.beta_values["D1"]),
                                     cat(state.drop_values)), dim=-1)
        saturation = {"threshold": .999,
            "event_fraction_at_threshold": float((probabilities.max(-1).values >= .999).float().mean()) if probabilities.numel() else None,
            "event_fraction_exact_one": float((probabilities.max(-1).values == 1.).float().mean()) if probabilities.numel() else None,
            "probability_fraction_exact_zero": float((probabilities == 0.).float().mean()) if probabilities.numel() else None}
        return {"schema": "v7_world_write_diagnostics_v3", "surviving_rows": len(rows),
            "write_mode": self.write_mode,
            "fixed_ema_alpha": self.fixed_ema_alpha if self.write_mode == "fixed_bias_corrected_ema" else None,
            "coefficient_semantics": ("fixed per-key block coefficients: alpha=1-w_n, beta=w_n, drop=0; no learned retention logits"
                if self.write_mode == "fixed_bias_corrected_ema" else "learned per-event alpha/beta/drop simplex"),
            "frequency_sum": frequency_sum, "budget": self.budget,
            "budget_bound_any_block": any(b["bound"] for b in state.budget_history),
            "T_at_floor_fraction": sum(b["T_at_floor"] for b in state.budget_history) / len(state.budget_history) if state.budget_history else None,
            "norm_blocks": state.norm_history, "norm_summary": summarize_norm_diagnostics(state.norm_history),
            "budget_blocks": state.budget_history, "fill": distribution(fill),
            "z": distribution(cat(list(state.scores.values()))), "m": distribution(cat(list(state.masks.values()))),
            "beta": distribution(cat(state.beta_values["D1"])), "alpha": distribution(cat(state.alpha_values)),
            "drop": distribution(cat(state.drop_values)),
            "alpha_logit": distribution(cat(state.alpha_logits)), "beta_logit": distribution(cat(state.beta_logits)),
            "drop_logit": distribution(cat(state.drop_logits)), "score_logit": distribution(cat(state.score_logits)),
            "threeway_saturation": saturation,
            "same_key_old_new_cosine": distribution(cat(state.same_key_cosines)),
            "storage": state.storage_stats()}


class V7Runner(SingleGateRunner):
    def write_encoded_block(self, state, ids, hidden, embeddings, *, feature_quadruples):
        if getattr(self.memory, "next_token_feature", "none") == "none":
            return super().write_encoded_block(state, ids, hidden, embeddings,
                                               feature_quadruples=feature_quadruples)
        return self.memory.write_block(state, ids, hidden, embeddings,
            feature_quadruples=feature_quadruples,
            next_output_embeddings=output_successors(self.pilot, ids))

    def source_blocks(self, world):
        # Render the original public text once before tokenization. Splitting
        # exact IDs afterwards preserves the 128-token bound and cache keys;
        # chunk boundaries must not create additional space/name tokens.
        return tokenize_source_blocks(self.pilot.tokenizer, world["blocks"],
                                      max_block_tokens=self.max_block_tokens)

    def target_encoding(self, question):
        return super().target_encoding(render_question(question, arm=self.readout_arm))

    def question_loss(self, state, question, *, action_supervised=True):
        # The inherited CE diagnostic also computes answer character offsets
        # from question['answer']/Recall text. Give it the same idempotent view
        # as target_encoding, so leading spaces and numeric canonicalization
        # cannot shift its answer-token slice relative to the actual target.
        return super().question_loss(state, render_question(question, arm=self.readout_arm),
                                     action_supervised=action_supervised)

    @torch.no_grad()
    def generate_question(self, state, question, limit=256):
        # Preserve the original generator and its return contract; add a full
        # check over V7 state that the legacy tensor/repr check cannot cover.
        before = state_fingerprint(state)
        from v7_read_path_age import ReadPathObserver
        index = getattr(self, "_read_path_source_index", None)
        observer = ReadPathObserver(index) if index is not None else None
        if observer is None:
            result = super().generate_question(state, question, limit=limit)
        else:
            if getattr(self.memory, "_read_path_observer", None) is not None:
                raise RuntimeError("nested generation read observers are unsupported")
            self.memory._read_path_observer = observer
            try:
                result = super().generate_question(state, question, limit=limit)
            finally:
                del self.memory._read_path_observer
        if state_fingerprint(state) != before:
            raise RuntimeError("decoding changed the historical V7 memory state")
        if observer is not None:
            result["read_path_observation"] = observer.finish(result, self.pilot.tokenizer, arm=self.readout_arm)
        return result

    def write_world(self, world):
        self._read_path_source_index = None
        collect = getattr(self, "collect_key_gate_diagnostics", False)
        observations = [] if collect else None
        self.memory._gate_event_buffer = observations
        capture = trace = None
        try:
            if world.get("metadata", {}).get("controlled_task_revision") == "v7_slot_retention_controlled_v1":
                from v7_slot_retention_trace import SlotRetentionCapture
                with SlotRetentionCapture(self, world) as capture:
                    state = super().write_world(world)
                trace = capture.finish(state)
            else:
                state = super().write_world(world)
        finally:
            self.memory._gate_event_buffer = None
        self.last_write_diagnostics = {**self.memory.diagnostics(state),
            "world_id": world.get("id"), "family": world.get("family", world.get("kind")),
            "difficulty": world.get("difficulty")}
        if collect:
            self.last_write_diagnostics["gate_by_key_type"] = gate_key_type_summary(
                self.memory, self.pilot.tokenizer, world, observations)
            self.last_write_diagnostics["gate_key_type_contract"] = {
                "scope": "all collision-resolved write events before budget pruning",
                "classification": "complete normalized focal name sequence; else relation/time word sequence; else other",
                "histogram": "20 bins on [0,1]; boundary goes to right bin; 1 belongs to final bin",
                "partial_name_tokens": "other unless matching a relation/time cue"}
        if trace is not None:
            from v7_slot_retention_trace import audit_question, summarize_trace
            from v7_read_path_age import source_index, fixed_potential_audit
            self._read_path_source_index = source_index(trace)
            self.last_write_diagnostics["slot_retention_trace"] = summarize_trace(trace)
            self.last_write_diagnostics["slot_retention_by_question"] = {
                q["id"]: {**audit_question(self, world, q, trace),
                    "read_path_age": fixed_potential_audit(self, world, q, self._read_path_source_index,
                        arm=self.readout_arm)}
                for q in world["questions"] if q.get("memory_role") in ("latest", "slot", "retain")}
        return state

    def set_readout_condition(self, condition):
        if condition not in ("normal", "force_mixed"):
            raise ValueError("soft-read requires a separately validated static-code binding")
        self.writer.readout_gate.force_mixed = condition == "force_mixed"
        self.writer.readout_gate.force_open = False
        self.readout_condition = condition


def attach_v7(runner, *, code_dim=64, seed=17,
              write_mode="learned_simplex", fixed_ema_alpha=.99, next_token_feature="none"):
    _validate_write_mode(write_mode, fixed_ema_alpha)
    _validate_next_token_feature(write_mode, next_token_feature)
    if type(runner) is not V6Runner or type(runner.memory) is not V6Memory or type(runner.pilot) is not FrozenQwenPilot:
        raise TypeError("V7 attaches once to a fresh ordinary V6 runner")
    if runner.memory.frequencies is None:
        raise ValueError("V7 requires the frozen key-frequency estimates even when IDF caps are disabled")
    writer = runner.writer
    if hasattr(writer, "readout_gate"):
        raise ValueError("writer already contains a reader")
    before = {name: v.detach().clone() for name, v in writer.state_dict().items()}
    last = writer.gate_head[-1]
    if last.out_features != 1:
        raise ValueError("V7 requires the original single-output V6 gate at attachment")
    fixed_ema = write_mode == "fixed_bias_corrected_ema"
    if not fixed_ema:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            expanded = nn.Linear(last.in_features, len(GATE_OUTPUTS), device="cpu", dtype=last.weight.dtype)
        expanded = expanded.to(last.weight.device)
        with torch.no_grad():
            expanded.weight[:3].zero_()
            expanded.bias[:3].copy_(expanded.bias.new_tensor([math.log(p) for p in GATE_INITIAL_PROBABILITIES]))
            expanded.weight[3].copy_(last.weight[0])
            expanded.bias[3].copy_(last.bias[0])
        writer.gate_head[-1] = expanded
    config = runner.memory.config
    writer.add_module("readout_gate", V7ReadoutGate(4*config.hidden_size+config.head_dim,
        config.hidden_size, code_dim=code_dim, seed=seed).to(runner.pilot.device))
    if next_token_feature != "none":
        first = writer.target_head[0]
        writer.add_module("next_token_projection", zero_projection(config.hidden_size,
            config.writer_width, device=first.weight.device, dtype=first.weight.dtype))
    preserved = {}
    for name, value in before.items():
        actual = writer.state_dict()[name]
        if not fixed_ema and name in ("gate_head.2.weight", "gate_head.2.bias"):
            actual = actual[3:4]
        if not torch.equal(value, actual):
            raise RuntimeError("V7 changed original initialization: " + name)
        preserved[name] = actual
    runner.memory.__class__ = V7Memory
    runner.memory.write_mode = write_mode
    runner.memory.fixed_ema_alpha = float(fixed_ema_alpha)
    runner.memory.next_token_feature = next_token_feature
    runner.memory.initialization_receipt = {"schema": INITIALIZATION_SCHEMA,
        "v6_common_sha256": tensor_hash(before.items()), "v7_common_sha256": tensor_hash(preserved.items()),
        "v7_full_sha256": tensor_hash(writer.state_dict().items()),
        "gate_output_order": list(GATE_OUTPUTS),
        "threeway_initial_probabilities": list(GATE_INITIAL_PROBABILITIES),
        "threeway_weights_zero": True, "legacy_gate_output_preserved_as": "independent_score",
        "simplex_gate_replaces_legacy_beta_behavior": True, "old_v7_checkpoint_compatible": False,
        **WRITE_SEMANTICS, "write_budget_schema": WRITE_BUDGET_SCHEMA, "temperature_floor": TEMPERATURE_FLOOR,
        "seed": seed, "all_v6_tensors_preserved": True}
    if fixed_ema:
        receipt = runner.memory.initialization_receipt
        for name in ("threeway_initial_probabilities", "threeway_weights_zero",
                     "simplex_gate_replaces_legacy_beta_behavior"):
            del receipt[name]
        receipt.update(schema=FIXED_EMA_INITIALIZATION_SCHEMA,
            write_mode=write_mode, fixed_ema_alpha=float(fixed_ema_alpha),
            gate_output_order=["score"], learned_retention_outputs=False,
            **FIXED_EMA_WRITE_SEMANTICS)
    if next_token_feature != "none":
        runner.memory.initialization_receipt.update(schema=V75_INITIALIZATION_SCHEMA,
            next_token_feature=next_token_feature, next_token_semantics=dict(NEXT_TOKEN_SEMANTICS),
            next_token_added_parameters=sum(p.numel() for p in writer.next_token_projection.parameters()))
    runner.pilot.__class__ = RollingGatePilot
    runner.__class__ = V7Runner
    runner._gate_encoding_depth = 0
    runner.last_write_diagnostics = None
    runner.set_readout_condition("normal")
    return runner


def build_runner(config):
    if config.get("seed", 17) != 17:
        raise ValueError("V7 uses the frozen seed 17")
    write_mode = config.get("write_mode", "learned_simplex")
    fixed_ema_alpha = config.get("fixed_ema_alpha", .99)
    _validate_write_mode(write_mode, fixed_ema_alpha)
    next_token_feature = config.get("next_token_feature", "none")
    _validate_next_token_feature(write_mode, next_token_feature)
    # Reject unsupported/incomplete frequency inputs before loading model weights.
    frequencies = load_full_frequency(config["frequencies"])
    runner, pool_contract = _build_v6_with_full_frequency(config)
    try:
        if runner.memory.frequencies is not frequencies:
            raise RuntimeError("V7 construction did not retain the verified full-frequency table")
        attach_v7(runner, seed=17, write_mode=write_mode, fixed_ema_alpha=fixed_ema_alpha,
                  next_token_feature=next_token_feature)
        contract = v7_protocol_contract(write_mode=write_mode, fixed_ema_alpha=fixed_ema_alpha,
                                        next_token_feature=next_token_feature)
        return runner, {**pool_contract, "schema": contract["schema"],
            "v7": contract, "v7_initialization": runner.memory.initialization_receipt,
            "v7_frequency": full_frequency_contract(frequencies)}
    except BaseException:
        runner.close()
        raise
