import hashlib
import json

import pytest
import torch

from looped_delta_ngram.compat.mean_slot_checkpoint import read_bundle
from looped_delta_ngram.qwen8b.mean_slot import checkpoint
from test_mean_slot_native import tiny_runner


def test_curriculum_checkpoint_keeps_ledger_and_rejects_tampering(tmp_path):
    runner=tiny_runner()
    path=tmp_path/'step.pt'
    ledger=dict(history_bytes=42,history_sha256='a'*64,qa_validation=[dict(step=3,selects_checkpoint=False)])
    try:
        checkpoint.save_checkpoint(path,runner,step=3,curriculum_cursor=3,ledger=ledger)
        ledger['qa_validation'][0]['step']=99
        saved=read_bundle(path)
        assert saved['curriculum_cursor']==saved['step']==3
        assert saved['ledger']['qa_validation'][0]['step']==3
        assert saved['ledger']['history_bytes']==42
        tampered=torch.load(path,weights_only=False)
        tampered['ledger']['history_bytes']=43
        torch.save(tampered,path)
        with pytest.raises(ValueError,match='content hash'):
            read_bundle(path)
    finally:
        runner.close()


@pytest.mark.parametrize('extra',[
    dict(curriculum_cursor=3),dict(ledger={}),dict(curriculum_cursor=4,ledger={}),
    dict(curriculum_cursor=True,ledger={}),dict(curriculum_cursor=3,ledger=[]),
])
def test_partial_or_wrong_curriculum_cursor_is_rejected_before_publication(tmp_path,extra):
    runner=tiny_runner()
    try:
        with pytest.raises(ValueError):
            checkpoint.save_checkpoint(tmp_path/'step.pt',runner,step=3,**extra)
        assert not list(tmp_path.iterdir())
    finally:
        runner.close()


def test_mutable_publications_replace_complete_bytes_and_leave_source_unchanged(tmp_path):
    source=tmp_path/'step.pt'
    source.write_bytes(b'immutable checkpoint\x00\xff')
    before=hashlib.sha256(source.read_bytes()).hexdigest()
    final=tmp_path/'final.pt'
    final.write_bytes(b'previous completed checkpoint')
    checkpoint.publish_checkpoint_copy(source,final)
    assert final.read_bytes()==source.read_bytes()
    assert hashlib.sha256(source.read_bytes()).hexdigest()==before
    latest=tmp_path/'latest.json'
    checkpoint.publish_json(latest,dict(step=1))
    checkpoint.publish_json(latest,dict(step=3,checkpoint=str(final)))
    assert json.loads(latest.read_bytes())==dict(step=3,checkpoint=str(final))
    assert not list(tmp_path.glob('.publish-*.tmp'))


@pytest.mark.parametrize('publication',['checkpoint','json'])
def test_failed_atomic_replacement_keeps_previous_publication(tmp_path,monkeypatch,publication):
    target=tmp_path/'latest'
    target.write_bytes(b'previous complete publication')
    source=tmp_path/'step.pt'
    source.write_bytes(b'next checkpoint')
    def fail_replace(temporary,destination):
        assert target.read_bytes()==b'previous complete publication'
        assert temporary.read_bytes()
        raise OSError('interrupted publication')
    monkeypatch.setattr(checkpoint.os,'replace',fail_replace)
    with pytest.raises(OSError,match='interrupted'):
        if publication=='checkpoint':
            checkpoint.publish_checkpoint_copy(source,target)
        else:
            checkpoint.publish_json(target,dict(step=2))
    assert target.read_bytes()==b'previous complete publication'
    assert not list(tmp_path.glob('.publish-*.tmp'))


def test_invalid_json_cannot_replace_an_existing_ledger(tmp_path):
    target=tmp_path/'latest.json'
    target.write_bytes(b'{"step": 3}\n')
    with pytest.raises(ValueError):
        checkpoint.publish_json(target,dict(step=float('nan')))
    assert target.read_bytes()==b'{"step": 3}\n'
