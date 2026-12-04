"""Detached event-weighted beta and block-weighted budget instrumentation."""
import json
from types import SimpleNamespace
import weakref

import pytest
import torch

from bucket_delta.diagnostics import WriteMetrics
from bucket_delta.memory import MemoryState, WriteResult
from test_runner_audit import tiny_runner


def write_fixture(beta, logits, *, bound, q, temperature, mass, ratios=None):
    beta = torch.tensor(beta, dtype=torch.float64, requires_grad=True)
    logits = torch.tensor(logits, dtype=torch.float64, requires_grad=True)
    budget = SimpleNamespace(bound=bound,
        q=torch.tensor(float(q), requires_grad=True),
        T=torch.tensor(float(temperature), requires_grad=True),
        weighted_sum=torch.tensor(float(mass), requires_grad=True))
    diagnostics = {name: torch.tensor(values, dtype=torch.float64, requires_grad=True) * 1.
                   for name, values in zip(('raw_ratio', 'capped_ratio'), ratios)} if ratios is not None else None
    return WriteResult(MemoryState(), beta, (), budget, logits,
                       value_diagnostics=diagnostics, beta_mode='learned', beta_configured=None)


def test_beta_head_statistics_use_event_counts_and_budget_uses_block_counts():
    stats = WriteMetrics(2, torch.device("cpu"))
    # Different event counts are intentional: averaging block means would be
    # wrong. Exact .99/.01 boundaries are excluded from strict thresholds.
    first = write_fixture([[1., 0.], [.99, .01]], [[100., -100.], [4., -4.]],
                          bound=False, q=0, temperature=1, mass=.25)
    second = write_fixture([[.5, .995]], [[0., 8.]],
                           bound=True, q=3, temperature=5, mass=.5)
    stats.add(first)
    stats.add(second)
    row = stats.summary()
    assert row['beta_mode'] == 'learned' and row['beta_configured'] is None
    assert row["write_events_measured"] == 3 and row["write_budget_blocks"] == 2
    assert row["beta_mean"] == pytest.approx([2.49 / 3, 1.005 / 3])
    assert row["beta_min"] == [.5, 0.] and row["beta_max"] == [1., .995]
    assert row["beta_gt_099_fraction"] == pytest.approx([1 / 3, 1 / 3])
    assert row["beta_lt_001_fraction"] == pytest.approx([0, 1 / 3])
    assert row["beta_exact_0_or_1_fraction"] == pytest.approx([1 / 3, 1 / 3])
    assert row["beta_logit_abs_max"] == [100., 100.]
    assert row["budget_bound_fraction"] == .5
    assert row["budget_q_mean"] == 1.5 and row["budget_q_max"] == row["budget_q_last"] == 3
    assert row["budget_T_mean"] == 3 and row["budget_T_max"] == row["budget_T_last"] == 5
    assert row["budget_mass_mean"] == .375 and row["budget_mass_max"] == row["budget_mass_last"] == .5
    json.dumps(row, allow_nan=False)


def test_accumulation_retains_no_input_tensors_or_autograd_graphs():
    stats = WriteMetrics(2, torch.device("cpu"))
    write = write_fixture([[.2, .8]], [[-1.4, 1.4]], bound=True, q=2, temperature=1, mass=.5,
                          ratios=([2.], [.8]))
    references = [weakref.ref(value) for value in (write, write.state, write.beta, write.beta_logits,
                                                 write.budget.q, write.budget.T, write.budget.weighted_sum)]
    references.extend(weakref.ref(value) for value in write.value_diagnostics.values())
    stats.add(write)
    del write
    assert all(reference() is None for reference in references)
    for value in vars(stats).values():
        if torch.is_tensor(value):
            assert not value.requires_grad and value.grad_fn is None
    assert stats.summary()["write_events_measured"] == 1


def test_reset_and_empty_write_do_not_invent_zero_beta_observations():
    stats = WriteMetrics(2, torch.device("cpu"))
    stats.add(write_fixture([[1., 0.]], [[100., -100.]], bound=True, q=9, temperature=3, mass=.3))
    stats.reset()
    empty = WriteResult(MemoryState(), torch.empty(0, 2), (), None,
                        beta_configured=(.97, .08))
    stats.add(empty)
    row = stats.summary()
    assert row["write_events_measured"] == row["write_budget_blocks"] == 0
    assert row['beta_mode'] == 'fixed' and row['beta_configured'] == [.97, .08]
    assert all(value is None for key, value in row.items()
               if key.startswith(('beta_', 'budget_')) and key not in ('beta_mode', 'beta_configured'))
    assert row['write_value_events'] == 0
    assert all(value is None for key, value in row.items() if key.startswith('write_value_') and key != 'write_value_events')
    json.dumps(row, allow_nan=False)


def test_runner_collects_both_heads_and_budget_without_retaining_source_state():
    runner = tiny_runner()
    with torch.no_grad():
        # This output controls the budget score, never beta.
        runner.memory.writer.gate_mlp[-1].weight.zero_()
        runner.memory.writer.gate_mlp[-1].bias.fill_(100.)
    runner.reset_write_metrics()
    state = runner.write_sources(["aba", "cab"])
    reference = weakref.ref(state)
    rows = [weakref.ref(row.matrix) for row in state.rows.values()]
    measured = runner.write_metrics()
    assert measured['beta_mode'] == 'fixed' and measured['beta_configured'] == list(runner.memory.config.fixed_write_beta)
    for low, mean, high, base in zip(measured['beta_min'], measured['beta_mean'],
                                      measured['beta_max'], measured['beta_configured']):
        assert base - 1e-6 <= low <= mean <= high <= 1. + 1e-6
        assert high == pytest.approx(1., abs=1e-5)
    assert all(value > 0 for value in measured["beta_gt_099_fraction"])
    assert measured["beta_lt_001_fraction"] == [0., 0.]
    assert measured["beta_logit_abs_max"] is None
    assert measured["write_budget_blocks"] == 2
    assert measured["write_events_measured"] > 0
    assert measured['write_value_events'] == measured['write_events_measured']
    assert 0 < measured['write_value_capped_ratio_max'] <= 1.
    assert measured['write_value_capped_ratio_max'] <= measured['write_value_raw_ratio_max']
    del state
    assert reference() is None and all(ref() is None for ref in rows)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('configured,above,below', [
    ((.5, .06), [0., 0.], [0., 0.]),
    ((.99, .01), [0., 0.], [0., 0.]),
    ((.995, .005), [1., 0.], [0., 1.])])
def test_fixed_beta_preserves_configuration_and_strict_thresholds_without_logits(dtype, configured, above, below):
    stats = WriteMetrics(2, torch.device('cpu'))
    stats.add(WriteResult(MemoryState(), torch.tensor([configured] * 3, dtype=dtype), (), None,
                          beta_configured=configured))
    row = stats.summary()
    assert row['beta_mode'] == 'fixed' and row['beta_configured'] == list(configured)
    assert row['beta_mean'] == pytest.approx(configured)
    assert row['beta_gt_099_fraction'] == above
    assert row['beta_lt_001_fraction'] == below
    assert row['beta_logit_abs_max'] is None


def test_write_value_ratios_use_their_own_event_coverage_and_preserve_missing_values():
    stats = WriteMetrics(2, torch.device('cpu'))
    stats.add(write_fixture([[.5, .5]] * 2, [[0., 0.]] * 2,
        bound=False, q=0, temperature=1, mass=.1, ratios=([.5, 1.], [.4, .6])))
    stats.add(write_fixture([[.5, .5]], [[0., 0.]],
        bound=False, q=0, temperature=1, mass=.1, ratios=([4.], [.9])))
    # A legacy/missing diagnostics block cannot count as a measured zero.
    stats.add(write_fixture([[.5, .5]] * 7, [[0., 0.]] * 7,
        bound=False, q=0, temperature=1, mass=.1))
    result = stats.summary()
    assert result['write_events_measured'] == 10 and result['write_value_events'] == 3
    assert result['write_value_raw_ratio_mean'] == pytest.approx(5.5 / 3)
    assert result['write_value_capped_ratio_mean'] == pytest.approx(1.9 / 3)
    assert result['write_value_above_cap_fraction'] == pytest.approx(1 / 3)
    assert result['write_value_raw_ratio_max'] == 4.
    assert result['write_value_capped_ratio_max'] == .9
    stats.reset()
    reset = stats.summary()
    assert reset['beta_mode'] is reset['beta_configured'] is None
    assert reset['write_value_events'] == 0 and reset['write_value_raw_ratio_mean'] is None
    json.dumps(result, allow_nan=False)


def test_write_accumulator_rejects_mixed_beta_configuration():
    stats = WriteMetrics(2, torch.device('cpu'))
    stats.add(WriteResult(MemoryState(), torch.empty(0, 2), (), None, beta_configured=(.5, .06)))
    with pytest.raises(ValueError, match='differing beta'):
        stats.add(WriteResult(MemoryState(), torch.empty(0, 2), (), None, beta_configured=(.5, .08)))


def test_configured_zero_source_metrics_survive_reset_without_inventing_observations():
    stats = WriteMetrics(2, torch.device('cpu'), beta_mode='fixed', beta_configured=(.97, .08))
    stats.add(WriteResult(MemoryState(), torch.tensor([[.97, .08]] * 2), (), None,
                          beta_configured=(.97, .08)))
    assert stats.summary()['write_events_measured'] == 2
    stats.reset()
    row = stats.summary()
    assert row['beta_mode'] == 'fixed' and row['beta_configured'] == [.97, .08]
    assert row['write_events_measured'] == row['write_value_events'] == 0
    assert row['beta_mean'] is row['beta_logit_abs_max'] is None
    assert row['write_value_raw_ratio_mean'] is None
    runner = tiny_runner()
    runner.reset_write_metrics()
    runner.write_sources([])
    empty = runner.write_metrics()
    assert empty['beta_mode'] == 'fixed' and empty['beta_configured'] == list(runner.memory.config.fixed_write_beta)
    assert empty['write_events_measured'] == empty['write_value_events'] == 0
    assert empty['beta_mean'] is empty['beta_logit_abs_max'] is None


def test_beta_configuration_list_tuple_roundtrip_does_not_retain_mutable_inputs_or_outputs():
    configured = [.5, .06]
    stats = WriteMetrics(2, torch.device('cpu'), beta_mode='fixed', beta_configured=configured)
    configured[1] = .08
    assert stats.beta_metadata == ('fixed', (.5, .06))
    for value in ((.5, .06), json.loads('[0.5,0.06]')):
        stats.add(WriteResult(MemoryState(), torch.tensor([[.5, .06]]), (), None,
                              beta_configured=value))
    row = stats.summary()
    assert row['write_events_measured'] == 2
    assert row['beta_configured'] == [.5, .06]
    assert json.loads(json.dumps(row, allow_nan=False)) == row
    row['beta_configured'][0] = .9
    stats.reset()
    assert stats.summary()['beta_configured'] == [.5, .06]
    assert stats.summary()['beta_mean'] is None


@pytest.mark.parametrize('configured', [.5, (.5,), (.5, float('nan'))])
def test_beta_configuration_requires_finite_per_head_values(configured):
    with pytest.raises(ValueError, match='per head'):
        WriteMetrics(2, torch.device('cpu'), beta_mode='fixed', beta_configured=configured)


def test_query_statistics_cover_qa_and_all_raw_prediction_blocks():
    runner = tiny_runner(checkpoint_reader=True)
    with torch.no_grad():
        runner.memory.reader.gate.weight.normal_(std=.8)
    qa = runner.qa_loss({"source_blocks": ["aba"], "question": {
        "question": "a?", "answer": "b", "needs_recall": False}})
    assert len(qa.metrics["read_scopes"]["all_positions"]["query_head_norms"]["mean"]) == 2
    assert qa.metrics["read_scopes"]["all_positions"]["positions"] == qa.metrics["input_tokens"]
    qa.loss.backward()
    runner.memory.zero_grad(set_to_none=True)
    recorded = []
    original = runner.score_tokens
    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        recorded.append(dict(result.metrics))
        return result
    runner.score_tokens = record
    raw = runner.raw_loss({"prediction_block_tokens": 3, "prefix_tokens": 2,
        "episode": {"kind": "document", "articles": [{
            "token_ids": [97, 98, 97, 99, 97, 98, 98, 99, 97, 99, 98]}]}})
    assert len(recorded) == raw.metrics["scored_blocks"] == 3
    positions = sum(row["read_scopes"]["all_positions"]["positions"] for row in recorded)
    merged = raw.metrics["read_scopes"]["all_positions"]
    assert merged["positions"] == positions
    expected = [sum(row["read_scopes"]["all_positions"]["query_head_norms"]["sum"][head]
                    for row in recorded) / positions for head in range(2)]
    assert merged["query_head_norms"]["mean"] == pytest.approx(expected)
    assert merged["query_head_norms"]["quantiles_available"] is False
    assert "p50" not in merged["query_head_norms"]
    assert "prefix_hits" in raw.metrics["read_scopes"]
    raw.loss.backward()
    # Activation replay does not issue a second metrics collection.
    assert len(recorded) == 3
    json.dumps(raw.metrics, allow_nan=False)
