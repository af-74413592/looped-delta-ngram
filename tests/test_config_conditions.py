"""Public config/condition contracts that were introduced by the package boundary."""
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

from looped_delta_ngram.config import load_config
from looped_delta_ngram.eval.conditions import CONDITIONS, get_condition
from looped_delta_ngram.memory import LoopedMemory, MemoryConfig
from looped_delta_ngram.utils.io import resolve_saved_asset


def test_config_paths_do_not_depend_on_current_directory(tmp_path, monkeypatch):
    config = tmp_path/'config.yaml'
    config.write_text('experiment_root: assets\ncheckpoint: runs/old/final_addons.pt\nout: results/new\n', encoding='utf-8')
    monkeypatch.chdir(tmp_path.parent)
    value = load_config(config, 'eval')
    assert value['checkpoint'] == str(tmp_path/'assets/runs/old/final_addons.pt')
    assert value['out'] == str(tmp_path/'assets/results/new')
    assert 'gate_policy' not in value
    monkeypatch.setenv('LDN_EXPERIMENT_ROOT', str(tmp_path/'external'))
    assert load_config(config, 'eval')['out'] == str(tmp_path/'external/results/new')


def test_config_rejects_typos_and_wrong_list_types(tmp_path):
    path = tmp_path/'config.yaml'
    for text, error in [('out: result\nwiter_lr: 0.001\n', 'unknown'),
                        ('out: result\nconditions: correct\n', 'nonempty list'),
                        ('out: result\nmax_tokens: 0\n', 'positive integer')]:
        path.write_text(text, encoding='utf-8')
        with pytest.raises(ValueError, match=error):
            load_config(path, 'train')


@pytest.mark.parametrize('option', ["skip_evaluation: 'false'", "diagnostics: 1", 'input_mode: recompoze',
                                   'checkpoint_interval: 3', 'no_d2: true', 'updates: 5',
                                   'temperature: .nan', 'conditions: [unknown]', "gate_warmup: 'false'",
                                   'retrieval_space: written_only', 'retrieval_space: true'])
def test_training_rejects_silent_protocol_changes(tmp_path, option):
    path = tmp_path/'bad.yaml'
    path.write_text('out: result\n'+option+'\n', encoding='utf-8')
    with pytest.raises(ValueError):
        load_config(path, 'train')


@pytest.mark.parametrize('stage,initialization', [('fresh', 'm1'), ('mixed', 'm1'),
                                               ('mixed', 'checkpoint'), ('continue', 'checkpoint'),
                                               ('curriculum', 'checkpoint')])
def test_training_accepts_supported_initialization_policies(tmp_path, stage, initialization):
    path = tmp_path/'initialization.yaml'
    path.write_text(f'out: result\nstage: {stage}\ninitialization: {initialization}\n', encoding='utf-8')
    value = load_config(path, 'train')
    assert value['initialization'] == initialization


@pytest.mark.parametrize('options', ['stage: fresh\ninitialization: checkpoint',
                                    'stage: continue\ninitialization: m1',
                                    'stage: curriculum\ninitialization: m1',
                                    'stage: mixed\ninitialization: random',
                                    'stage: mixed\ninitialization: m1\ncheckpoint: runs/old/final.pt'])
def test_training_rejects_ambiguous_or_unsupported_initialization(tmp_path, options):
    path = tmp_path/'initialization.yaml'
    path.write_text('out: result\n'+options+'\n', encoding='utf-8')
    with pytest.raises(ValueError):
        load_config(path, 'train')


def test_mixed_m1_example_is_explicit_and_has_no_parent_checkpoint(monkeypatch):
    monkeypatch.delenv('LDN_EXPERIMENT_ROOT', raising=False)
    path = Path(__file__).resolve().parents[1]/'configs/mixed_m1_train.yaml'
    value = load_config(path, 'train')
    assert value['stage'] == 'mixed' and value['initialization'] == 'm1'
    assert 'checkpoint' not in value
    assert value['model'].endswith('models/Qwen3-0.6B') or value['model'].endswith('models\\Qwen3-0.6B')
    assert value['writer_bundle'].endswith('legacy_m1')
    assert (value['seed'], value['stage_seed'], value['updates'], value['gate_policy']) == (17, 271828, 160, 'learned')
    assert value['retrieval'] == 'hard' and value['gate_warmup'] is False
    assert value['eval_interval'] == 80 and value['eval_episodes_per_family'] == 4
    assert value['data'].endswith('mixed_reasoning_v2.json')
    assert value['retrieval_space'] == 'registered'
    assert value['out'].endswith('mixed_m1_v1_160')


def test_mixed_h1_example_changes_only_input_mode_and_output(monkeypatch):
    monkeypatch.delenv('LDN_EXPERIMENT_ROOT', raising=False)
    root = Path(__file__).resolve().parents[1]/'configs'
    reference = load_config(root/'mixed_m1_train.yaml', 'train')
    h1 = load_config(root/'mixed_m1_h1_train.yaml', 'train')
    self_keys = {key for key in reference.keys() | h1.keys() if reference.get(key) != h1.get(key)}
    assert self_keys == {'input_mode', 'out'}
    assert reference['input_mode'] == 'recompose' and h1['input_mode'] == 'hidden_feedback'
    assert h1['out'].endswith('mixed_m1_h1_v1_160')
    assert h1['retrieval_space'] == 'registered'
    assert reference['device'] == h1['device'] == 'cuda:0'
    assert h1['retrieval'] == 'hard' and h1['gate_warmup'] is False


def test_historical_asset_resolution_uses_run_origin(tmp_path):
    checkpoint = tmp_path/'old/runs/experiment/final_addons.pt'
    assert resolve_saved_asset('models/base', checkpoint) == tmp_path/'old/models/base'
    assert resolve_saved_asset('bundle', checkpoint, tmp_path/'override') == tmp_path/'override/bundle'
    absolute = tmp_path/'model'
    assert resolve_saved_asset(absolute, checkpoint) == absolute
    with pytest.raises(ValueError, match='explicit root'):
        resolve_saved_asset('models/base', tmp_path/'elsewhere/final.pt')


@pytest.mark.parametrize('name', CONDITIONS)
def test_condition_flags_restore_after_failure_and_preserve_other_flags(name):
    pilot = SimpleNamespace(no_d2=True, no_d3=False, no_recall=False)
    original = vars(pilot).copy()
    condition = get_condition(name)
    with pytest.raises(RuntimeError, match='deliberate'):
        with condition.apply(pilot):
            if condition.disabled_flag:
                assert getattr(pilot, condition.disabled_flag) is True
            assert pilot.no_d2 is True
            raise RuntimeError('deliberate')
    assert vars(pilot) == original


def test_zero_retains_registry_and_counters_but_removes_only_historical_values():
    memory = LoopedMemory(MemoryConfig(hidden_size=8, row_dim=8, num_heads=2, buckets=5,
                                       key_dim=4, head_dim=2, writer_width=6))
    original = memory.empty('episode')
    original.delta[(0, 1)] = torch.ones(8, requires_grad=True)
    original.counts[(0, 1)] = 3
    original.commits['D1'] = 1
    value, audit = get_condition('zero').before_questions(original)
    assert value is not original and value.delta[(0, 1)].count_nonzero() == 0
    assert original.delta[(0, 1)].count_nonzero() == 8
    assert value.counts == original.counts and value.commits == original.commits
    assert audit['before_first_question'] and audit['later_question_D1_and_reply_D3_remain_enabled']


def test_mismatch_changes_whole_color_words_only():
    facts = ['Mira has a red key.', 'A redwood box is yellow.']
    assert get_condition('mismatch').facts(facts) == ['Mira has a blue key.', 'A redwood box is red.']
    assert facts == ['Mira has a red key.', 'A redwood box is yellow.']
