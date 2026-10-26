"""CPU-only entrypoint checks for relocated assets and verified source metadata."""
import json

import pytest


def saved_settings():
    return {'model': 'assets/custom-backbone', 'writer_bundle': 'assets/custom-writer',
            'device': 'cpu', 'input_mode': 'recompose', 'seed': 17,
            'score_mode': 'cosine', 'temperature': 0.2, 'gate_policy': 'question_only',
            'retrieval_space': 'registered'}


def test_readout_resolves_v1_saved_assets_before_model_loading(tmp_path, monkeypatch):
    from looped_delta_ngram.diagnostics import readout
    settings = saved_settings()
    receipt = {'profile': 'p1_v1', 'effective_args': settings}
    monkeypatch.setattr(readout, 'load_checkpoint', lambda *args, **kwargs: ({}, receipt))
    calls = []

    class ConstructorReached(Exception):
        pass

    def constructor(*args, **kwargs):
        calls.append((args, kwargs))
        raise ConstructorReached()

    monkeypatch.setattr(readout, 'DiagnosticPilot', constructor)
    with pytest.raises(ConstructorReached):
        readout.diagnose(tmp_path / 'relocated_run', tmp_path, 'cpu', [])
    assert calls == [((str(tmp_path / settings['model']), 'cpu', 'recompose', 17),
                      {'writer_bundle': str(tmp_path / settings['writer_bundle']),
                       'retrieval_space': 'registered'})]


@pytest.mark.parametrize('profile', ['p1_v2', 'package_v2'])
def test_readout_rejects_non_v1_behavior_before_constructing_a_model(tmp_path, monkeypatch, profile):
    from looped_delta_ngram.diagnostics import readout
    receipt = {'profile': profile, 'effective_args': saved_settings()}
    monkeypatch.setattr(readout, 'load_checkpoint', lambda *args, **kwargs: ({}, receipt))
    with pytest.raises(ValueError, match='requires the p1_v1 checkpoint profile'):
        readout.diagnose(tmp_path, tmp_path, 'cpu', [])


@pytest.mark.parametrize('historical', [False, True])
def test_rollout_metadata_uses_saved_assets_and_correct_snapshot_directory(tmp_path, monkeypatch, historical):
    from looped_delta_ngram.diagnostics import rollout_shift
    run = tmp_path / 'runs' / 'probe'
    run.mkdir(parents=True)
    (run / 'final_addons.pt').write_bytes(b'mocked-checkpoint')
    (run / 'data.json').write_text(json.dumps({'train': []}), encoding='utf-8')
    (run / 'train_fit.json').write_text(json.dumps({'predictions': []}), encoding='utf-8')
    settings = saved_settings()
    receipt = {'effective_args': settings}
    if historical:
        receipt['historical_source_sha256'] = {'runner.py': 'verified-hash'}
    monkeypatch.setattr(rollout_shift, 'load_checkpoint',
                        lambda *args, **kwargs: ({'addons': {}, 'step': 17}, receipt))
    monkeypatch.setattr(rollout_shift, 'load_addons_strict', lambda *args: None)
    monkeypatch.setattr(rollout_shift, 'package_source_hashes', lambda: {'current.py': 'hash'})
    calls = []

    class Pilot:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

        def eval(self):
            return self

        def requires_grad_(self, value):
            return self

    monkeypatch.setattr(rollout_shift, 'Pilot', Pilot)
    out = tmp_path / 'results' / 'rollout'
    rollout_shift.main(['--root', str(tmp_path), '--run', 'probe', '--out', str(out)])
    assert calls == [((str(tmp_path / settings['model']), 'cpu', 'recompose', 17),
                      {'writer_bundle': str(tmp_path / settings['writer_bundle']),
                       'score_mode': 'cosine', 'temperature': 0.2,
                       'gate_policy': 'question_only', 'diagnostics': True,
                       'retrieval_space': 'registered'})]
    summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    folder = 'source_snapshot' if historical else 'package_source_snapshot'
    assert summary['source_snapshot'] == str(run / folder)
    assert summary['checkpoint_compatibility'] == receipt
    assert summary['package_source_sha256'] == {'current.py': 'hash'}
