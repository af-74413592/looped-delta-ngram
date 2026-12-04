"""Verify scaling formulas against real modules and actual saved tensors."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_qwen38_scaling import (
    actual_parameter_count, actual_row_census, analytic_report, main, parameter_census,
    expert_code_census, persistent_row_components, row_census, saved_tensor_probe,
)


@pytest.mark.parametrize("native,unigram,bypass,total", [
    (128, 128, False, 8_606_154),
    (256, 128, False, 10_269_386),
    (256, 128, True, 10_269_387),
    (256, 2560, False, 47_707_594),
])
def test_parameter_formula_matches_real_meta_modules(native, unigram, bypass, total):
    analytic = parameter_census(native, unigram, unigram_direct_bypass=bypass)
    actual = actual_parameter_count(native, unigram, unigram_direct_bypass=bypass)
    assert actual == analytic["total"] == total
    assert analytic["unigram"]["direct_scalar"] == int(bypass)


def test_default_census_matches_the_main_addon_constructor():
    import torch
    from looped_delta_ngram.train.qwen38.source_features import V75SourceFeatures
    from looped_delta_ngram.train.qwen38.v75 import V75Qwen38Addons

    features = V75SourceFeatures(torch.zeros(16, 16), .2, .3,
        calibration_identity_sha256="b" * 64, capture_identity_sha256="a" * 64)
    with torch.device("meta"):
        addons = V75Qwen38Addons(features, vocab_size=4, accumulation="float32")
    assert sum(parameter.numel() for parameter in addons.parameters()) == 10_269_387
    assert actual_parameter_count() == parameter_census()["total"] == 10_269_387
    assert addons.writer.successor_config.unigram_direct_bypass is True


@pytest.mark.parametrize("value", [0, 1, None, "true"])
def test_analytic_and_actual_census_require_explicit_boolean_bypass(value):
    with pytest.raises(ValueError, match="boolean"):
        parameter_census(unigram_direct_bypass=value)
    with pytest.raises(ValueError, match="boolean"):
        actual_parameter_count(unigram_direct_bypass=value)


@pytest.mark.parametrize("width", [160, 2560])
def test_row_formula_matches_real_validated_tensor_payloads(width):
    assert actual_row_census(width, rows=3) == row_census(width)
    assert sum(persistent_row_components(width).values()) == row_census(width)["persistent_tensor_bytes_per_row"]
    assert persistent_row_components(width)["base_rows_fp32_including_dense_unigram_zero_base"] == 4 * width
    assert persistent_row_components(width)["cached_prior_fp64"] == 8


def test_actual_backward_saved_inputs_do_not_repeat_wide_features_per_head():
    probe = saved_tensor_probe(tokens=9, feature_dim=40, heads=16, head_dim=3, successor_hidden=8)
    shapes = lambda name: [entry["shape"] for entry in probe[name]["saved_tensors"]]
    assert [144, 43] in shapes("routing_dense")
    assert [144, 43] not in shapes("routing_factorized")
    assert [9, 40] in shapes("routing_factorized")
    assert [144, 2561] in shapes("successor_dense")
    assert [144, 2561] not in shapes("successor_factorized")
    assert shapes("successor_factorized").count([9, 2561]) == 2
    assert probe["successor_factorized"]["unique_nonparameter_saved_storage_bytes"] < probe["successor_dense"]["unique_nonparameter_saved_storage_bytes"]


def test_expert_census_matches_real_compact_tensor_storage_without_hiding_index_cost():
    import torch
    report = expert_code_census(rows=3)
    compact = torch.zeros(3, 48, 10, dtype=torch.uint16)
    original = compact.to(torch.int64)
    assert report["uint16_code_bytes"] == compact.untyped_storage().nbytes() == 2_880
    assert report["int64_code_bytes"] == original.untyped_storage().nbytes() == 11_520
    million = expert_code_census()
    assert million["uint16_code_bytes_per_row"] == 960
    assert million["uint16_code_bytes"] == 960_000_000
    assert million["int64_code_bytes"] == 3_840_000_000
    assert million["uint16_codes_with_address_bytes"] == 976_000_000
    assert million["posting_payload_examples_not_total_cache_bytes"]["one_int32_row_number_per_code_entry"] == 1_920_000_000
    assert analytic_report(native_rows=10, unigram_rows=7)["frozen_expert_codes_optional"]["active_rows"] == 17


@pytest.mark.parametrize("kwargs", [{"units": 65_537}, {"top_k": 513}, {"rows": -1}, {"layers": True}])
def test_expert_census_rejects_invalid_dimensions(kwargs):
    with pytest.raises(ValueError, match="uint16"):
        expert_code_census(**kwargs)


def test_analytic_cli_writes_parseable_reviewable_receipt(tmp_path):
    destination = tmp_path / "census.json"
    main(["--output", str(destination)])
    actual = json.loads(destination.read_text(encoding="utf-8"))
    assert actual == analytic_report()
    assert actual["schema"] == "qwen38_scaling_census_v3"
    assert actual["main_native256_unigram128_bypass"]["total"] == 10_269_387
    assert actual["compact_native256_unigram128"]["total"] == 10_269_386
    assert actual["wide_control_native256_unigram2560"]["total"] == 47_707_594
    assert actual["main_parameter_saving_vs_wide"] == 37_438_207
    assert actual["main_fp32_parameter_gradient_adam_byte_saving_vs_wide"] == 37_438_207 * 16
    assert actual["historical_width_expansion_parameter_increase"] == 39_101_440
    assert actual["source_block"]["dense_routing_linear_input_bytes"] == 84_148_224
    assert actual["row_payloads"]["unigram"]["persistent_tensor_bytes_per_row"] == 41_812
    assert "cpu_verification" not in actual
