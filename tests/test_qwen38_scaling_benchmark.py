"""Verify scaling formulas against real modules and actual saved tensors."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_qwen38_scaling import (
    actual_parameter_count, actual_row_census, analytic_report, main, parameter_census,
    persistent_row_components, row_census, saved_tensor_probe,
)


@pytest.mark.parametrize("native,unigram,total", [(128, 128, 8_606_156), (256, 2560, 47_707_596)])
def test_parameter_formula_matches_real_meta_modules(native, unigram, total):
    assert actual_parameter_count(native, unigram) == parameter_census(native, unigram)["total"] == total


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


def test_analytic_cli_writes_parseable_reviewable_receipt(tmp_path):
    destination = tmp_path / "census.json"
    main(["--output", str(destination)])
    actual = json.loads(destination.read_text(encoding="utf-8"))
    assert actual == analytic_report()
    assert actual["parameter_increase"] == 39_101_440
    assert actual["source_block"]["dense_routing_linear_input_bytes"] == 84_148_224
    assert actual["row_payloads"]["unigram"]["persistent_tensor_bytes_per_row"] == 41_812
    assert "cpu_verification" not in actual
