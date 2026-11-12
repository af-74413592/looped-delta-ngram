"""Fixed EMA mode must reach saved training/evaluation contracts explicitly."""
import copy
import json
from pathlib import Path
import sys

import pytest
from looped_delta_ngram.memory.v4 import KeyFrequency
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import train_v7_curriculum as training
from test_v6_runtime import tiny_runner
from test_v7_curriculum_training import inputs, argv, protocol_file
from v7_runtime import attach_v7, FIXED_EMA_RUNTIME_SCHEMA, FIXED_EMA_INITIALIZATION_SCHEMA


def fixed_runner():
    runner = tiny_runner('R')
    runner.memory.frequencies = KeyFrequency(1, {})
    return attach_v7(runner, code_dim=4, write_mode='fixed_bias_corrected_ema', fixed_ema_alpha=.99)


def test_fixed_initialization_has_score_only_and_explicit_contract():
    runner = fixed_runner()
    receipt = training.initialization_receipt(runner)
    assert receipt['schema'] == FIXED_EMA_INITIALIZATION_SCHEMA
    assert receipt['gate_output_order'] == ['score']
    assert runner.writer.gate_head[-1].out_features == 1
    assert receipt['v6_common_sha256'] == receipt['v7_common_sha256']
    receipt = runner.memory.initialization_receipt
    receipt['fixed_ema_alpha'] = .95
    with pytest.raises(ValueError, match='fixed EMA runtime'):
        training.initialization_receipt(runner)


def test_fixed_contract_rejects_wrong_decay_or_learned_mixing():
    config = {'write_mode': 'fixed_bias_corrected_ema', 'fixed_ema_alpha': .99}
    expected = training.v7_protocol_contract(config)
    assert training.validate_runtime_contract(expected) == expected
    assert expected['schema'] == FIXED_EMA_RUNTIME_SCHEMA
    for field, value in [('fixed_ema_alpha', .95), ('mixed_value', 'learned alpha * old + beta * target')]:
        changed = copy.deepcopy(expected)
        changed[field] = value
        with pytest.raises(ValueError, match='fixed EMA runtime semantics'):
            training.validate_runtime_contract(changed)


def test_fixed_prepare_preserves_frozen_schedule_and_mode(tmp_path, monkeypatch):
    paths, _, _ = inputs(tmp_path, monkeypatch)
    protocol = protocol_file(tmp_path)
    original = paths['schedule'].read_bytes()
    monkeypatch.setattr(training, 'build_runner', lambda *a, **k: pytest.fail('prepare loaded model'))
    out = tmp_path/'prepared_fixed'
    training.main(argv(paths, out) + ['--protocol', str(protocol), '--prepare-only',
                                    '--write-mode', 'fixed_bias_corrected_ema', '--fixed-ema-alpha', '.99'])
    summary = json.loads((out/'summary.json').read_text(encoding='utf-8'))
    assert summary['v7_runtime']['schema'] == FIXED_EMA_RUNTIME_SCHEMA
    assert summary['v7_runtime']['fixed_ema_alpha'] == .99
    assert summary['updates'] == 9 and summary['question_exposures'] == 36
    assert paths['schedule'].read_bytes() == original


@pytest.mark.parametrize('extra', [
    ['--write-mode', 'fixed_bias_corrected_ema', '--fixed-ema-alpha', '.95'],
    ['--fixed-ema-alpha', '.99'],
])
def test_fixed_cli_cannot_silently_change_revision(tmp_path, monkeypatch, extra):
    paths, _, _ = inputs(tmp_path, monkeypatch)
    protocol = protocol_file(tmp_path)
    with pytest.raises(SystemExit):
        training.main(argv(paths, tmp_path/'rejected') + ['--protocol', str(protocol), '--prepare-only'] + extra)
