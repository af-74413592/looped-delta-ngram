"""Native threshold provenance and default expert-on training admission."""
import copy
from dataclasses import replace
import hashlib
import json

import pytest
import torch

from looped_delta_ngram.train.qwen38.expert_calibration import (
    ExpertThresholdEvidence, NativeDevExpertObservation, expert_address_identity,
)
from looped_delta_ngram.train.qwen38.expert_code import FrozenRouterCodeProvider, RouterLogitSite
from looped_delta_ngram.train.qwen38.v75 import make_v75_backend
from test_qwen38_expert_independent import config


def example_evidence():
    # Synthetic observations test the rule; they are not native-model results.
    return ExpertThresholdEvidence("a" * 64, 480,
        "native_dev_zero_observed_unsupported", "execute exploratory native run",
        "d" * 64, "complete source-world support contribution of the selected donor",
        (NativeDevExpertObservation("negative", 42, "unsupported"),
         NativeDevExpertObservation("positive", 64, "supported"),
         NativeDevExpertObservation("uncertain", 100, "unclear"),
         NativeDevExpertObservation("empty", -1, "no_candidate")))


def test_native_dev_operating_rule_reports_real_denominators_without_claiming_acceptance():
    evidence = example_evidence()
    assert evidence.min_overlap == 43
    state = evidence.state_dict()
    counts = state["observations_summary"]
    assert counts["eligible_exact_misses"] == 4 and counts["with_candidate"] == 3
    assert counts["label_coverage"] == pytest.approx(2 / 3)
    assert counts["unsupported_trials"] == 1 and counts["unsupported_accepted"] == 0
    assert counts["accepted"] == 2 and counts["accepted_determinate"] == 1
    assert counts["observed_false_accept_rate"] == 0.
    assert state["registered_acceptance_status"] == "unregistered"
    assert state["quality_gate_status"] == "not_assessed"
    restored = ExpertThresholdEvidence.from_state_dict(json.loads(json.dumps(state)))
    assert restored == evidence and restored.identity_sha256 == evidence.identity_sha256


@pytest.mark.parametrize("field", ["min_overlap", "observations_summary", "threshold_rule"])
def test_forged_derived_receipt_is_rejected(field):
    state = example_evidence().state_dict()
    state[field] = 0 if field != "threshold_rule" else "copied old cutoff"
    with pytest.raises(ValueError, match="derived"):
        ExpertThresholdEvidence.from_state_dict(state)


def test_unclear_or_missing_negative_evidence_is_not_a_zero_false_accept_certificate():
    base = example_evidence()
    for rows in [(NativeDevExpertObservation("only-unclear", 470, "unclear"),),
                 (NativeDevExpertObservation("only-supported", 470, "supported"),)]:
        evidence = replace(base, observations=rows)
        summary = evidence.state_dict()["observations_summary"]
        assert evidence.min_overlap == 481
        assert summary["observed_false_accept_rate"] is None
        assert not summary["fallback_can_accept"]
    capped = replace(base, observations=(NativeDevExpertObservation("negative-max", 480, "unsupported"),))
    assert capped.min_overlap == 481


def test_explicit_unregistered_execution_uses_native_code_fraction_and_stays_unassessed():
    evidence = ExpertThresholdEvidence("a" * 64, 480,
        "native_code_fraction_unregistered", "user explicitly requested execution", overlap_fraction=.5)
    assert evidence.min_overlap == 240
    state = evidence.state_dict()
    assert state["quality_gate_status"] == "not_assessed"
    assert state["observations_summary"]["observed_false_accept_rate"] is None
    with pytest.raises(ValueError, match="fraction"):
        replace(evidence, overlap_fraction=None)
    with pytest.raises(ValueError, match="direction"):
        replace(evidence, execution_direction="")


def test_provider_requires_matching_native_evidence_and_rejects_later_identity_mutation():
    cfg = config()
    sites = (RouterLogitSite("router0"), RouterLogitSite("router1"))
    means = torch.zeros(2, 8)
    address = expert_address_identity(model_identity_sha256=cfg.model_identity_sha256,
        layers=cfg.layers, units=cfg.units, top_k=cfg.top_k, router_sites=sites,
        means_sha256=hashlib.sha256(means.numpy().tobytes()).hexdigest())
    evidence = ExpertThresholdEvidence(address, 4, "native_dev_zero_observed_unsupported",
        "synthetic authorized run", "d" * 64, "synthetic source-support labels",
        (NativeDevExpertObservation("negative", 0, "unsupported"),))
    calibrated = replace(cfg, calibration_sha256=evidence.identity_sha256)
    provider = FrozenRouterCodeProvider(calibrated, sites, means, threshold_evidence=evidence)
    assert provider.contract()["native_threshold_evidence"]["min_overlap"] == 1
    for bad in [replace(calibrated, min_overlap=2), replace(calibrated, model_identity_sha256="e" * 64),
                replace(calibrated, calibration_sha256="b" * 64)]:
        with pytest.raises(ValueError, match="identity"):
            FrozenRouterCodeProvider(bad, sites, means, threshold_evidence=evidence)
    provider.means[0, 0] = 1.
    with pytest.raises(ValueError, match="identity"):
        provider.contract()


def test_main_backend_default_never_silently_trains_without_expert_or_native_provenance():
    # Validation happens before model binding, tokenizer or any model forward.
    kwargs = dict(attention_capture=None, tokenizer=None, policy=None,
        prior_probabilities=None, prior_contract_sha256="f" * 64, caps_provider=None)
    with pytest.raises(ValueError, match="requires a frozen expert provider"):
        make_v75_backend(None, None, None, **kwargs)
    provider = FrozenRouterCodeProvider(config(), (RouterLogitSite("r0"), RouterLogitSite("r1")), torch.zeros(2, 8))
    with pytest.raises(ValueError, match="native threshold provenance"):
        make_v75_backend(None, None, None, expert_provider=provider, **kwargs)
    with pytest.raises(ValueError, match="disabled_control"):
        make_v75_backend(None, None, None, expert_mode="disabled_control", expert_provider=provider, **kwargs)
