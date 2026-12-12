"""Native expert ablations require native identities, with no cross-model gate."""
from dataclasses import replace

import pytest

from looped_delta_ngram.qwen38.mean_slot.expert_code import ExpertCodeConfig


def config():
    return ExpertCodeConfig(layers=2, units=8, top_k=2, min_overlap=2,
                            model_identity_sha256="a" * 64,
                            calibration_sha256="b" * 64)


def test_native_ablation_config_needs_only_native_model_and_calibration():
    value = config()
    contract = value.contract()
    assert "evidence_8b_sha256" not in contract
    assert "eight_b_positive" not in contract
    assert value.only_after_exact_hit is False
    assert replace(value, only_after_exact_hit=True).identity_sha256 != value.identity_sha256
    assert replace(value, min_overlap=5).min_overlap > value.layers * value.top_k
    for field in ("model_identity_sha256", "calibration_sha256"):
        assert replace(value, **{field: "c" * 64}).identity_sha256 != value.identity_sha256


@pytest.mark.parametrize("field", ["model_identity_sha256", "calibration_sha256"])
@pytest.mark.parametrize("invalid", [None, "", "a" * 63, "g" * 64])
def test_native_identity_binding_remains_mandatory(field, invalid):
    with pytest.raises(ValueError, match="model and native calibration identities"):
        replace(config(), **{field: invalid})


@pytest.mark.parametrize("invalid", [0, 1, None, "false"])
def test_native_trigger_requires_an_actual_boolean(invalid):
    with pytest.raises(ValueError, match="boolean trigger"):
        replace(config(), only_after_exact_hit=invalid)


def test_frozen_provider_identity_cache_hits_and_detects_mutation(monkeypatch):
    import hashlib
    import torch
    from looped_delta_ngram.qwen38.mean_slot.expert_calibration import (
        ExpertThresholdEvidence,
        NativeDevExpertObservation,
        expert_address_identity,
    )
    from looped_delta_ngram.qwen38.mean_slot.expert_code import FrozenRouterCodeProvider, RouterLogitSite

    sites = (RouterLogitSite("layer0.router"), RouterLogitSite("layer1.router"))
    means = torch.zeros(2, 8, dtype=torch.float32)
    means_sha = hashlib.sha256(means.numpy().tobytes()).hexdigest()
    addr_sha = expert_address_identity(
        model_identity_sha256="a" * 64, layers=2, units=8, top_k=2,
        means_sha256=means_sha, router_sites=sites,
    )
    evidence = ExpertThresholdEvidence(
        address_identity_sha256=addr_sha,
        maximum_overlap=4,
        origin="native_dev_zero_observed_unsupported",
        execution_direction="test",
        dev_manifest_sha256="d" * 64,
        label_definition="proxy",
        observations=(
            NativeDevExpertObservation("s0", 1, "unsupported"),
            NativeDevExpertObservation("s1", 3, "supported"),
        ),
    )
    cfg = ExpertCodeConfig(2, 8, 2, evidence.min_overlap, "a" * 64, evidence.identity_sha256)
    provider = FrozenRouterCodeProvider(cfg, sites, means, threshold_evidence=evidence)
    expected = provider.identity_sha256

    calls = 0
    original_contract = provider.contract

    def counted_contract():
        nonlocal calls
        calls += 1
        return original_contract()

    monkeypatch.setattr(provider, "contract", counted_contract)
    for _ in range(10):
        assert provider.identity_sha256 == expected
    assert calls == 0

    provider.means.add_(1.0)
    with pytest.raises(ValueError, match="expert threshold evidence identity differs"):
        _ = provider.identity_sha256
    assert calls == 1

    provider_plain = FrozenRouterCodeProvider(cfg, sites, torch.zeros(2, 8, dtype=torch.float32))
    before = provider_plain.identity_sha256
    provider_plain.means[0, 0] = 5.0
    assert provider_plain.identity_sha256 != before
