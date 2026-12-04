import hashlib
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from looped_delta_ngram.common.drift import _canonical
from looped_delta_ngram.qwen8b.mean_slot import drift
from test_mean_slot_native import tiny_runner


@pytest.fixture
def runner():
    threads=torch.get_num_threads()
    torch.set_num_threads(1)
    value=tiny_runner()
    value.writer.eval()
    with torch.no_grad():
        value.writer.next_token_projection.weight.fill_(.03)
    try:
        yield value
    finally:
        value.close()
        torch.set_num_threads(threads)


def records():
    return [dict(id='world',world_id='world',group_id='held-out',family='qa',split='val',kind='drift',
                 source_blocks=['A red key.'],segments=[dict(segment_index=i,
                     token_ids=([68,35,117,104,103,35,110,104,124,49]*13)[:128]) for i in (3,7)])]


@torch.no_grad()
def test_drift_matches_independent_chunked_distribution_calculation(runner,monkeypatch):
    source=records()
    original_logit=runner.pilot.logit
    lengths=[]
    def logit(hidden):
        lengths.append(len(hidden))
        return original_logit(hidden)
    monkeypatch.setattr(runner.pilot,'logit',logit)
    before={name:value.detach().clone() for name,value in runner.writer.state_dict().items()}
    output=io.StringIO()
    rows,summary=drift.evaluate_drift_records(runner,source,output=output)
    assert lengths==[32]*16
    assert [json.loads(line) for line in output.getvalue().splitlines()]==rows
    assert all(torch.equal(value,before[name]) for name,value in runner.writer.state_dict().items())
    state=runner.write_world({'blocks':source[0]['source_blocks']}).detach()
    ids=source[0]['segments'][0]['token_ids']
    emb=runner.pilot.embeddings(ids)
    base,_=runner.pilot.run_base(emb)
    memory,_=runner.pilot.run_base(emb,residual=runner.native(state,ids))
    expected_kl=0.
    expected_flips=0
    for start in range(0,128,32):
        left,right=original_logit(base[start:start+32]),original_logit(memory[start:start+32])
        left_log,right_log=F.log_softmax(left.float(),-1),F.log_softmax(right.float(),-1)
        expected_kl+=float((left_log.exp()*(left_log-right_log)).sum(-1,dtype=torch.float64).sum())
        expected_flips+=int((left.argmax(-1)!=right.argmax(-1)).sum())
    assert rows[0]['base_to_memory']['kl_sum']==expected_kl
    assert rows[0]['base_to_memory']['top1_flips']==expected_flips
    assert summary['global_token_weighted']['tokens']==256
    assert summary['global_token_weighted']['mean_kl_nats_per_token']==expected_kl/128
    assert summary['natural_text_written'] is False and summary['memory_readonly'] is True


def test_drift_detects_a_read_that_changes_stored_memory(runner,monkeypatch):
    original=runner.native
    def bad_read(state,ids):
        result=original(state,ids)
        if state.scores:
            next(iter(state.scores.values())).add_(1)
        return result
    monkeypatch.setattr(runner,'native',bad_read)
    with pytest.raises(RuntimeError,match='changed stored memory'):
        drift.evaluate_drift_records(runner,records())


@pytest.mark.parametrize('change',['split','length','duplicate','threshold'])
def test_invalid_drift_inputs_fail_before_writing_a_world(runner,monkeypatch,change):
    source=records()
    kwargs={}
    if change=='split':source[0]['split']='train'
    elif change=='length':source[0]['segments'][0]['token_ids'].pop()
    elif change=='duplicate':source[0]['segments'][1]['segment_index']=3
    else:kwargs['thresholds']={**drift.THRESHOLDS,'top1_flip_rate':float('nan')}
    write=Mock(wraps=runner.write_world)
    monkeypatch.setattr(runner,'write_world',write)
    with pytest.raises(ValueError):
        drift.evaluate_drift_records(runner,source,**kwargs)
    write.assert_not_called()


def frozen_inputs(root,world_count=16):
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    pool=root/'validation.npy'
    np.save(pool,np.ones((16,128),dtype=np.int32))
    manifest=root/'pool.json'
    manifest.write_text(json.dumps(dict(outputs={'validation.npy':dict(bytes=pool.stat().st_size,sha256=sha(pool))},
                                       validation=dict(segments=16,tokens=2048))))
    worlds=[dict(id='world-'+str(i),group_id='group-'+str(i),family='qa',split='val',blocks=['A red key.'])
            for i in range(world_count)]
    data=root/'worlds.jsonl'
    data.write_text(''.join(json.dumps(world)+'\n' for world in worlds))
    plan=dict(schema='natural_drift_plan',dataset_sha256=sha(data),pool_sha256=sha(pool),
              pool_manifest_sha256=sha(manifest),pool_segments=16,segment_tokens=128,
              total_segments=world_count*16,total_tokens=world_count*2048,
              worlds=[dict(world_id=world['id'],group_id=world['group_id'],family=world['family'],
                           world_sha256=_canonical(world),segment_indices=list(range(16))) for world in worlds])
    plan['plan_sha256']=_canonical(plan)
    plan_path=root/'plan.json'
    plan_path.write_text(json.dumps(plan))
    return ['--run',str(root/'run'),'--checkpoint',str(root/'checkpoint.pt'),'--plan',str(plan_path),
            '--worlds',str(data),'--pool',str(pool),'--pool-manifest',str(manifest),'--out',str(root/'result')]


def test_drift_cli_validates_full_plan_and_closes_checkpoint_runner(tmp_path,monkeypatch):
    args=frozen_inputs(tmp_path)
    runner=SimpleNamespace(close=Mock())
    load=Mock(return_value=(runner,{},dict(method='mean_slot'),dict(step=48322,checkpoint_sha256='a'*64)))
    monkeypatch.setattr(drift,'load_checkpoint',load)
    def evaluate(actual,source,**kwargs):
        assert actual is runner and len(source)==16
        assert sum(len(row['segments']) for row in source)==256
        return [],dict(global_token_weighted=dict(tokens=32768))
    monkeypatch.setattr(drift,'evaluate_drift_records',evaluate)
    result=drift.main(args)
    runner.close.assert_called_once()
    assert result['checkpoint_step']==48322
    assert json.loads((tmp_path/'result'/'summary.json').read_bytes())==result
    assert set(result['input_sha256'])=={'plan','worlds','pool','pool_manifest'}


@pytest.mark.parametrize('change',['short_plan','pool_bytes'])
def test_drift_cli_rejects_bad_frozen_inputs_before_loading_weights(tmp_path,monkeypatch,change):
    args=frozen_inputs(tmp_path,world_count=15 if change=='short_plan' else 16)
    if change=='pool_bytes':
        with (tmp_path/'validation.npy').open('ab') as stream:stream.write(b'changed')
    load=Mock()
    monkeypatch.setattr(drift,'load_checkpoint',load)
    with pytest.raises(ValueError):drift.main(args)
    load.assert_not_called()
    assert not (tmp_path/'result').exists()
