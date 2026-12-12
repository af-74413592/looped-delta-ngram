"""Native DEV operating thresholds, separate from registered acceptance gates.

The zero-observed-unsupported rule is an operating heuristic for the authorized
exploratory run. Its labels concern donor source support, not answer truth or
semantic wrong-row ground truth. Missing scientific limits never become a
fabricated pass. Provider/model identity and threshold provenance stay strict.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json
import math

def _sha(value):
    return type(value) is str and len(value) == 64 and all((c in '0123456789abcdef' for c in value))

def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')).hexdigest()

def expert_address_identity(*, model_identity_sha256, layers, units, top_k, means_sha256, router_sites, only_after_exact_hit=False):
    """Bind the native code space before selecting a threshold; no 8B cutoff."""
    if not _sha(model_identity_sha256) or not _sha(means_sha256):
        raise ValueError('native model and mean identities must be SHA256 values')
    if any((type(v) is not int or v < 1 for v in (layers, units, top_k))) or top_k > units or type(only_after_exact_hit) is not bool:
        raise ValueError('native code dimensions and trigger must be explicit')
    sites = [asdict(site) if hasattr(site, '__dataclass_fields__') else dict(site) for site in router_sites]
    if len(sites) != layers or any((set(site) != {'module_path', 'layout', 'capture'} for site in sites)):
        raise ValueError('native router sites must match every code layer')
    return _digest({'schema': 'qwen38_native_expert_calibration_address', 'model_identity_sha256': model_identity_sha256, 'layers': layers, 'units': units, 'top_k': top_k, 'means_sha256': means_sha256, 'router_sites': sites, 'only_after_exact_hit': only_after_exact_hit, 'code': 'stable top-k centered frozen clean-native logits', 'candidates': 'current active rows, same owner and native head, exact misses only'})

@dataclass(frozen=True)
class NativeDevExpertObservation:
    sample_id: str
    best_overlap: int
    source_support: str

    def __post_init__(self):
        if type(self.sample_id) is not str or not self.sample_id.strip():
            raise ValueError('DEV observations require a stable sample identity')
        if type(self.best_overlap) is not int or self.best_overlap < -1:
            raise ValueError('DEV overlap must be an integer; -1 means no candidate')
        if self.source_support not in ('supported', 'unsupported', 'unclear', 'no_candidate'):
            raise ValueError('DEV source support must be an explicit supported/unsupported/unclear label')
        if (self.best_overlap == -1) != (self.source_support == 'no_candidate'):
            raise ValueError('no-candidate observations must have overlap -1')

@dataclass(frozen=True)
class ExpertThresholdEvidence:
    address_identity_sha256: str
    maximum_overlap: int
    origin: str
    execution_direction: str
    dev_manifest_sha256: str | None = None
    label_definition: str | None = None
    observations: tuple[NativeDevExpertObservation, ...] = ()
    overlap_fraction: float | None = None

    def __post_init__(self):
        if not _sha(self.address_identity_sha256) or type(self.maximum_overlap) is not int or self.maximum_overlap < 1:
            raise ValueError('native threshold evidence identity and maximum overlap are required')
        if type(self.execution_direction) is not str or not self.execution_direction.strip():
            raise ValueError('record the explicit direction to execute with unregistered acceptance limits')
        if type(self.observations) is not tuple or any((not isinstance(x, NativeDevExpertObservation) for x in self.observations)):
            raise ValueError('DEV observations must be an immutable tuple')
        if len({x.sample_id for x in self.observations}) != len(self.observations):
            raise ValueError('DEV observation identities must be unique')
        if any((x.best_overlap > self.maximum_overlap for x in self.observations)):
            raise ValueError('DEV overlap exceeds the bound native code dimensions')
        if self.origin == 'native_dev_zero_observed_unsupported':
            if not _sha(self.dev_manifest_sha256) or not self.observations or type(self.label_definition) is not str or (not self.label_definition.strip()) or (self.overlap_fraction is not None):
                raise ValueError('native DEV threshold requires actual observations, labels and manifest identity')
        elif self.origin == 'native_code_fraction_unregistered':
            if self.dev_manifest_sha256 is not None or self.label_definition is not None or self.observations or isinstance(self.overlap_fraction, bool) or (not isinstance(self.overlap_fraction, (int, float))) or (not math.isfinite(self.overlap_fraction)) or (not 0 <= self.overlap_fraction <= 1):
                raise ValueError('explicit exploratory threshold requires a native-code fraction, not an inherited integer')
        else:
            raise ValueError('unsupported native threshold origin')

    @property
    def min_overlap(self):
        cached = self.__dict__.get('_cached_min_overlap')
        if cached is not None:
            return cached
        if self.origin == 'native_code_fraction_unregistered':
            value = math.ceil(self.maximum_overlap * self.overlap_fraction)
        else:
            unsupported = [x.best_overlap for x in self.observations if x.source_support == 'unsupported']
            value = max(unsupported) + 1 if unsupported else self.maximum_overlap + 1
        object.__setattr__(self, '_cached_min_overlap', value)
        return value

    def state_dict(self):
        cutoff = self.min_overlap
        candidates = [x for x in self.observations if x.best_overlap >= 0]
        determinate = [x for x in candidates if x.source_support != 'unclear']
        unsupported = [x for x in determinate if x.source_support == 'unsupported']
        accepted = [x for x in candidates if x.best_overlap >= cutoff]
        accepted_determinate = [x for x in accepted if x.source_support != 'unclear']
        wrong = sum((x.source_support == 'unsupported' for x in accepted_determinate))
        return {
            'schema': 'qwen38_expert_threshold_evidence',
            'address_identity_sha256': self.address_identity_sha256,
            'maximum_overlap': self.maximum_overlap,
            'origin': self.origin,
            'execution_direction': self.execution_direction,
            'dev_manifest_sha256': self.dev_manifest_sha256,
            'label_definition': self.label_definition,
            'observations': [
                {'sample_id': x.sample_id, 'best_overlap': x.best_overlap, 'source_support': x.source_support}
                for x in self.observations
            ],
            'overlap_fraction': self.overlap_fraction,
            'min_overlap': cutoff,
            'threshold_operator': '>=',
            'threshold_rule': 'smallest integer above every determinate unsupported DEV overlap' if self.origin == 'native_dev_zero_observed_unsupported' else 'ceil(native L*k * explicit fraction)',
            'registered_acceptance_status': 'unregistered',
            'quality_gate_status': 'not_assessed',
            'observations_summary': {
                'eligible_exact_misses': len(self.observations),
                'with_candidate': len(candidates),
                'determinate': len(determinate),
                'label_coverage': len(determinate) / len(candidates) if candidates else None,
                'unsupported_trials': len(unsupported),
                'accepted': len(accepted),
                'accepted_determinate': len(accepted_determinate),
                'unsupported_accepted': wrong,
                'observed_false_accept_rate': wrong / len(unsupported) if unsupported else None,
                'unsupported_fraction_of_determinate_accepts': wrong / len(accepted_determinate) if accepted_determinate else None,
                'fallback_can_accept': cutoff <= self.maximum_overlap,
                'negative_evidence_status': 'observed' if unsupported else 'not_observed',
            },
            'limits': 'Source-support proxy only; neither semantic wrong-row truth nor answer error. No registered FPR/drift bound, confidence certificate or H200 cost acceptance is inferred.',
        }

    @property
    def identity_sha256(self):
        cached = self.__dict__.get('_cached_identity_sha256')
        if cached is None:
            cached = _digest(self.state_dict())
            object.__setattr__(self, '_cached_identity_sha256', cached)
        return cached

    @classmethod
    def from_state_dict(cls, value):
        if type(value) is not dict:
            raise ValueError('native threshold evidence must be a JSON object')
        fields = {name: value.get(name) for name in cls.__dataclass_fields__}
        try:
            fields['observations'] = tuple((NativeDevExpertObservation(**x) for x in fields['observations']))
            result = cls(**fields)
        except (TypeError, KeyError) as error:
            raise ValueError('native threshold evidence fields differ') from error
        if result.state_dict() != value:
            raise ValueError('native threshold evidence derived counts, cutoff or schema differ')
        return result

    def validate_provider(self, config, sites, means_sha256):
        actual = expert_address_identity(model_identity_sha256=config.model_identity_sha256, layers=config.layers, units=config.units, top_k=config.top_k, means_sha256=means_sha256, router_sites=sites, only_after_exact_hit=config.only_after_exact_hit)
        if actual != self.address_identity_sha256 or config.layers * config.top_k != self.maximum_overlap or config.min_overlap != self.min_overlap or (config.calibration_sha256 != self.identity_sha256):
            raise ValueError('expert threshold evidence identity differs from native model, sites, means or cutoff')
