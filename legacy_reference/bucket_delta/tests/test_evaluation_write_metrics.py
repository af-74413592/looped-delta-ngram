import copy
import json

import pytest

from bucket_delta.evaluation import aggregate_write_metrics, evaluate_records
from test_evaluation import FakeRunner, record


def summary(*, events=2, value_events=1, blocks=1, raw_mean=2., raw_max=2.,
            capped_mean=.5, capped_max=.5, above=1., bound=1., configured=(.5, .06)):
    result = {"beta_mode": "fixed", "beta_configured": configured,
        "write_events_measured": events, "write_budget_blocks": blocks,
        "beta_mean": list(configured) if events else None,
        "beta_gt_099_fraction": [0., 0.] if events else None,
        "beta_lt_001_fraction": [0., 0.] if events else None,
        "beta_exact_0_or_1_fraction": [0., 0.] if events else None,
        "beta_logit_abs_max": None,
        "write_value_events": value_events,
        "write_value_raw_ratio_mean": raw_mean if value_events else None,
        "write_value_raw_ratio_max": raw_max if value_events else None,
        "write_value_capped_ratio_mean": capped_mean if value_events else None,
        "write_value_capped_ratio_max": capped_max if value_events else None,
        "write_value_above_cap_fraction": above if value_events else None,
        "budget_bound_fraction": bound if blocks else None}
    for name in ("q", "T", "mass"):
        result[f"budget_{name}_mean"] = 1. if blocks else None
        result[f"budget_{name}_max"] = 2. if blocks else None
    return result


def test_fixed_beta_and_value_cap_summary_use_separate_event_denominators():
    first = summary()
    second = summary(events=6, value_events=3, blocks=3, raw_mean=4., raw_max=8.,
        capped_mean=.75, capped_max=.95, above=1 / 3, bound=0.)
    empty = summary(events=0, value_events=0, blocks=0)
    original = copy.deepcopy([first, second, empty])
    result = aggregate_write_metrics(iter([first, second, empty]))
    assert result["beta_mode"] == "fixed" and result["beta_configured"] == [.5, .06]
    assert result["write_events_measured"] == 8 and result["beta_mean"] == pytest.approx([.5, .06])
    assert result["beta_logit_abs_max"] is None
    assert result["beta_gt_099_fraction"] == [0., 0.]
    assert result["write_value_events"] == 4
    assert result["write_value_raw_ratio_mean"] == 3.5
    assert result["write_value_capped_ratio_mean"] == .6875
    assert result["write_value_above_cap_fraction"] == .5
    assert result["write_value_raw_ratio_max"] == 8.
    assert result["write_value_capped_ratio_max"] == .95
    assert result["write_budget_blocks"] == 4 and result["budget_bound_fraction"] == .25
    assert [first, second, empty] == original
    json.dumps(result, allow_nan=False)


def test_zero_events_preserve_fixed_configuration_but_not_fake_measurements():
    result = aggregate_write_metrics([{}, summary(events=0, value_events=0, blocks=0),
        summary(events=0, value_events=0, blocks=0, configured=[.5, .06])])
    assert result["beta_mode"] == "fixed" and result["beta_configured"] == [.5, .06]
    assert result["write_events_measured"] == result["write_value_events"] == 0
    for name in ("beta_mean", "beta_gt_099_fraction", "beta_lt_001_fraction", "beta_exact_0_or_1_fraction",
                 "beta_logit_abs_max", "write_value_raw_ratio_mean", "write_value_raw_ratio_max",
                 "write_value_capped_ratio_mean", "write_value_capped_ratio_max", "write_value_above_cap_fraction"):
        assert result[name] is None


def test_missing_value_diagnostics_do_not_use_beta_event_count_as_coverage():
    write = summary(events=17)
    write = {key: value for key, value in write.items() if not key.startswith("write_value_")}
    result = aggregate_write_metrics([write])
    assert result["write_events_measured"] == 17 and result["write_value_events"] == 0
    assert result["write_value_raw_ratio_mean"] is None and result["write_value_capped_ratio_max"] is None
    assert result["write_value_above_cap_fraction"] is None


@pytest.mark.parametrize("change", [{"beta_mode": "learned", "beta_configured": None},
    {"beta_configured": [.5, .07]}, {"beta_configured": (.06, .5)},
    {"beta_configured": [.5]}, {"beta_configured": .5}])
def test_aggregation_rejects_conflicting_beta_semantics(change):
    second = summary()
    second.update(change)
    with pytest.raises(ValueError, match="differing beta"):
        aggregate_write_metrics([summary(), second])


def test_no_observations_have_no_invented_beta_configuration():
    result = aggregate_write_metrics([{}])
    assert result["beta_mode"] is None and result["beta_configured"] is None
    assert result["beta_logit_abs_max"] is None and result["write_value_events"] == 0


def test_tuple_and_JSON_list_configuration_aggregate_as_same_perhead_values():
    native = summary()
    loaded = json.loads(json.dumps(summary(events=6, configured=(.5, .06))))
    assert isinstance(native["beta_configured"], tuple)
    assert isinstance(loaded["beta_configured"], list)
    original = copy.deepcopy([native, loaded])
    result = aggregate_write_metrics([native, loaded])
    assert result["beta_configured"] == [.5, .06]
    assert result["beta_mean"] == pytest.approx([.5, .06])
    assert result["beta_mean"][0] != result["beta_mean"][1]
    assert result["beta_logit_abs_max"] is None
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert [native, loaded] == original


def test_fixed_value_diagnostics_reach_whole_evaluation_and_tag_summary():
    writes = [summary(), summary(events=6, value_events=3, raw_mean=4., raw_max=8.,
        capped_mean=.75, capped_max=.95, above=1 / 3, configured=[.5, .06])]
    class Logged(FakeRunner):
        def write_metrics(self):
            return writes[self.writes - 1]
    rows, total = evaluate_records(Logged(), [record("a"), record("b")], generate=False)
    assert rows[0]["write"]["beta_logit_abs_max"] is None
    assert rows[1]["write"]["write_value_events"] == 3
    assert total["write"]["write_value_events"] == 4
    assert total["write"]["write_value_raw_ratio_mean"] == 3.5
    assert total["write"]["beta_configured"] == [.5, .06]
    assert total["write"]["beta_mean"] == pytest.approx([.5, .06])
    assert total["by_tag"]["memory"]["write"] == total["write"]
    assert "effective rates" in total["metric_contract"]["write"]


def test_real_tiny_runner_fixed_beta_and_value_cap_metrics_in_evaluation():
    from bucket_delta.audit import tiny_runner
    runner = tiny_runner()
    rows, total = evaluate_records(runner, [record()], generate=False)
    write = rows[0]["write"]
    assert write["beta_mode"] == "fixed" and write["beta_configured"] == list(runner.memory.config.fixed_write_beta)
    for h, base in enumerate(write["beta_configured"]):
        assert base <= write["beta_min"][h] <= write["beta_mean"][h] <= write["beta_max"][h]
        assert write["beta_max"][h] == pytest.approx(1.)
        assert total["write"]["beta_min"][h] == write["beta_min"][h]
        assert total["write"]["beta_max"][h] == write["beta_max"][h]
    assert write["beta_logit_abs_max"] is None
    assert write["write_value_events"] > 0
    assert 0. < write["write_value_capped_ratio_max"] <= write["write_value_raw_ratio_max"]
    assert write["write_value_above_cap_fraction"] == 0.
    assert total["write"]["write_value_events"] == write["write_value_events"]
