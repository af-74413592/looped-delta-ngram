from bucket_delta.audit import tiny_runner
from bucket_delta.smoke import initial_geometry


def test_real_runner_geometry_counts_committed_keys_before_first_update():
    runner = tiny_runner()
    row = initial_geometry(runner, {"source_blocks": ["aba", "ababa"]})
    assert row["hit_positions"] > 0 and row["residual_max_abs"] > 0
    assert all(n > 0 for n in row["nonzero_write_keys_per_head"])
    assert all(1 / runner.memory.config.key_dim - 1e-5 <= x <= 1 + 1e-5
               for x in row["spread_statistic_only_per_head"])
    assert len(row["pre_normalization_z_norm_first_six"]) == row["source_chunk_tokens"]
    assert all(.45 < g < .55 for g in row["gate_mean"])


def test_fixed_world_four_questions_one_write_replay_matches_labeled_training_pairs():
    from copy import deepcopy
    from unittest.mock import patch

    import pytest
    import torch

    from bucket_delta.key_diagnostics import TrainingKeyCosines, merge_training_key_cosines
    from bucket_delta.smoke import FixedWorldProbe, parameter_digest
    from test_key_diagnostics import fixture

    runner = tiny_runner()
    runner.memory.reader.mu.copy_(torch.linspace(-.14, .14, runner.memory.config.hidden_size))
    _, base = fixture()
    base.update(world_id='same_world', split='train')
    examples = []
    for i in range(4):
        sample = deepcopy(base)
        sample['question_id'] = str(i)
        if i % 2:
            sample['question'].update(query={'entity': 'Bob', 'relation': 'home', 'time': 2021},
                                      answer='Lima', support_block_indices=[1], support_event_ids=['e1'])
        examples.append(sample)
    fixed = FixedWorldProbe(runner, examples)
    digest = parameter_digest(runner.memory)
    metrics = runner.write_metrics()
    rng = torch.get_rng_state().clone()
    # All four questions share one replay of the same two source blocks.
    calls = []
    original = runner.__class__.write_block
    def count(self, state, ids, **kwargs):
        calls.append(len(ids))
        return original(self, state, ids, **kwargs)
    with patch.object(runner.__class__, 'write_block', count):
        initial, step0 = fixed.measure(runner, 0)
    assert len(calls) == 2
    _, replay = fixed.measure(runner, 1)
    assert replay['mean_abs_per_head'] == step0['mean_abs_per_head']
    assert step0['v10_single_normalization_control']['mean_abs_per_head'] != step0['mean_abs_per_head']
    assert step0['pair_count'] == 12 and step0['count_per_head'] == [12, 12]
    assert initial['residual_max_abs'] > 0 and replay['same_pairs_as_step0']
    assert replay['pair_identities_sha256'] == step0['pair_identities_sha256']
    assert parameter_digest(runner.memory) == digest and runner.write_metrics() == metrics
    assert torch.equal(torch.get_rng_state(), rng) and all(p.grad is None for p in runner.memory.parameters())
    with torch.no_grad():
        runner.memory.reader.W2.weight[0].mul_(2.)
    _, altered = fixed.measure(runner, 2)
    assert altered['same_pairs_as_step0'] and altered['mean_abs_per_head'] != replay['mean_abs_per_head']
    normal = []
    with torch.no_grad():
        for sample in examples:
            obs = TrainingKeyCosines(runner, sample)
            runner.write_sources(sample['source_blocks'], key_observer=obs.observe_write)
            normal.append(obs.summary())
    per_question = merge_training_key_cosines(normal)['target_vs_other_entity']
    assert per_question['count_per_head'] == altered['count_per_head']
    assert per_question['mean_abs_per_head'] == pytest.approx(altered['mean_abs_per_head'], abs=2e-6)
