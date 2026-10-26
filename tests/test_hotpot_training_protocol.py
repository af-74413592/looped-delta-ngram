"""The paired real-data experiment has one intentional model difference."""
from pathlib import Path

from looped_delta_ngram.config import load_config
from looped_delta_ngram.train.schedule import schedule, gate_warmup
from looped_delta_ngram.train.stages import make_stage_plan


def test_hotpot_pair_shares_initialization_data_optimizer_and_schedule(monkeypatch):
    monkeypatch.delenv('LDN_EXPERIMENT_ROOT', raising=False)
    root = Path(__file__).resolve().parents[1] / 'configs'
    first = load_config(root / 'hotpot_m1_train.yaml', 'train')
    second = load_config(root / 'hotpot_m1_h1_train.yaml', 'train')
    assert {key for key in first.keys() | second.keys() if first.get(key) != second.get(key)} == {'input_mode', 'out'}
    assert first['initialization'] == 'm1' and 'checkpoint' not in first
    assert first['retrieval_space'] == 'full_table'
    assert first['max_tokens'] == 64
    assert first['eval_episodes_per_family'] == 64
    assert first['data'].endswith('hotpot_bridge_v1_train1600_val64_test256.json')
    plan = make_stage_plan(first)
    assert (plan.start, plan.end, plan.sampler_seed) == (0, 3200, 271828)
    assert [schedule(first['retrieval'], step - 1, plan.schedule_updates)[0]
            for step in (1, 800, 801, 1600, 1601, 3200)] == ['dense', 'dense', 'mixed', 'mixed', 'hard', 'hard']
    assert gate_warmup('learned', 799, plan.schedule_updates, plan.warmup_enabled)
    assert not gate_warmup('learned', 800, plan.schedule_updates, plan.warmup_enabled)
