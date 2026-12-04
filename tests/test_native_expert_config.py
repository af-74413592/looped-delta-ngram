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
