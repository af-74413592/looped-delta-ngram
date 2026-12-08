import hashlib
import json
import math
import random

import pytest
import torch

from looped_delta_ngram.compat.mean_slot_checkpoint import read_bundle, tensor_hash
from looped_delta_ngram.qwen8b.mean_slot import checkpoint, data, training, validation
from test_mean_slot_native import question, tiny_runner


@pytest.fixture
def runner():
    threads=torch.get_num_threads()
    torch.set_num_threads(1)
    value=tiny_runner()
    try:
        yield value
    finally:
        value.close()
        torch.set_num_threads(threads)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(runner):
    return dict(python_rng=random.getstate(),torch_rng=torch.get_rng_state().clone(),
                writer_training=runner.writer.training,
                writer_sha256=tensor_hash(runner.writer.state_dict().items()),
                gradient_sha256=tensor_hash((name,p.grad) for name,p in runner.writer.named_parameters()
                                            if p.grad is not None),
                backbone_versions={name:p._version for name,p in runner.pilot.base.named_parameters()})


def assert_preserved(runner,before):
    after=snapshot(runner)
    assert torch.equal(after.pop('torch_rng'),before['torch_rng'])
    assert after=={name:value for name,value in before.items() if name!='torch_rng'}


def test_actual_free_generation_persists_readonly_evidence_and_verifies_ledger(tmp_path,runner,monkeypatch):
    q=question()
    world=dict(id='world',family='babi_qa1',difficulty=1,split='val',group_id='held-out',
               blocks=['A red key.'],questions=[q])
    item=dict(id='world::q',world_id='world',question_id='q',family='babi_qa1',kind='memory',
              stratum='babi_qa1/memory',group_id='held-out',difficulty=1)
    plan=dict(split='val',items=[item],strata=['babi_qa1/memory'],plan_sha256='a'*64)
    dataset_sha='b'*64
    def allow_tiny_plan(actual,worlds,*,dataset_sha256,split):
        assert actual==plan and worlds==[world] and dataset_sha256==dataset_sha and split=='val'
        return {'world':world}
    # Only the formal 320-question admission is replaced; generation, scoring,
    # token preflight, state checks and evidence publication all run unchanged.
    monkeypatch.setattr(data,'verify_validation_plan',allow_tiny_plan)
    runner.writer.train()
    parameter=next(p for p in runner.writer.parameters() if p.requires_grad)
    parameter.grad=torch.ones_like(parameter)
    random.seed(43)
    torch.manual_seed(47)
    before=snapshot(runner)
    out=tmp_path/'run'
    directory=out/'validation'/'step_000002'
    requested_runtime=dict(step=2,selection_candidate=True,selects_checkpoint=True,method='mean_slot')
    result=validation.evaluate_plan(runner,[world],plan,directory,arm='R',dataset_sha256=dataset_sha,
        runtime=requested_runtime)
    assert requested_runtime['selection_candidate'] is True
    assert_preserved(runner,before)
    summary=directory/'summary.json'
    persisted=json.loads(summary.read_bytes())
    assert persisted==result
    assert result['status']=='complete' and result['full_plan'] is True and result['questions']==1
    assert result['writer_sha256']==before['writer_sha256']
    assert result['dataset_sha256']==dataset_sha and result['plan_sha256']==plan['plan_sha256']
    assert result['runtime']['step']==2 and result['parameters_unchanged'] is True
    assert result['gradients_unchanged'] is True and result['primary_metric']=='normalized_em_macro'
    assert result['primary_macro_accuracy']==result['normalized_em_macro']
    assert 'selection_metric' not in result and 'macro_selection_accuracy' not in result
    for section in (result, result['runtime']):
        assert section['selects_checkpoint'] is False and section['selection_candidate'] is False
        assert section['primary_metric']=='normalized_em_macro'
        assert section['primary_macro_accuracy']==result['normalized_em_macro']
    outputs=directory/result['outputs_file']
    assert result['outputs_sha256']==file_sha(outputs)
    rows=[json.loads(line) for line in outputs.read_text(encoding='utf-8').splitlines()]
    assert len(rows)==1 and rows[0]['id']==item['id']
    generated=rows[0]['generation']
    assert generated['memory_readonly'] is True and generated['vocabulary_mask'] is False
    assert generated['provided_action_prefix']=='' and isinstance(generated['tokens'],list)
    record=validation.qa_validation_record(result,summary,outputs,out)
    assert record['step']==2 and record['selects_checkpoint'] is False
    assert record['normalized_em_macro']==result['normalized_em_macro']
    assert record['summary_sha256']==file_sha(summary) and record['outputs_sha256']==file_sha(outputs)
    contract=dict(readout_arm='R',dataset_sha256=dataset_sha,
                  validation=dict(every=2,plan_sha256=plan['plan_sha256']))
    path=out/'step_000002.pt'
    checkpoint.save_checkpoint(path,runner,step=2,curriculum_cursor=2,
                               ledger=dict(qa_validation=[record]),contract=contract)
    saved=read_bundle(path)
    training.verify_qa_validation_records(out,saved['ledger']['qa_validation'],contract,2,dict(updates=5))
    assert not (out/'best.pt').exists() and not (out/'selection.json').exists()


def test_actual_raw_validation_preserves_state_and_binds_its_ledger(tmp_path,runner):
    ids=(runner.pilot.ids('A red key.')*60)[:517]
    episode=dict(schema='raw_lm_episode',id='validation-article',group_id='raw-val',split='val',
                 kind='document',articles=[dict(id='article',token_ids=ids)])
    joint=dict(raw_manifest_sha256='c'*64,joint_schedule_sha256='d'*64)
    runner.writer.eval()
    random.seed(53)
    torch.manual_seed(59)
    before=snapshot(runner)
    directory=tmp_path/'raw_validation'/'step_000004'
    result=validation.evaluate_raw_validation(runner,[episode],directory,step=4,joint=joint)
    assert_preserved(runner,before)
    summary=directory/'summary.json'
    assert json.loads(summary.read_bytes())==result
    assert result['status']=='complete' and result['split']=='val' and result['step']==4
    assert result['writer_sha256']==before['writer_sha256']
    assert result['raw_manifest_sha256']==joint['raw_manifest_sha256']
    assert result['joint_schedule_sha256']==joint['joint_schedule_sha256']
    assert result['target_tokens']==5 and math.isfinite(result['full_ce_nats_per_token'])
    assert result['full_ce_nats_per_token']==result['raw_loss_sum']/5
    assert result['optimizer_steps']==0 and result['parameters_and_gradients_unchanged'] is True
    assert result['selection_candidate'] is False and result['selects_checkpoint'] is False
    assert result['provided_qa_or_recall_prefix'] is False
    assert result['prediction_block_tokens']==512 and result['write_block_tokens']==128
    record=training.raw_validation_record(result,summary,tmp_path)
    assert record['summary_sha256']==file_sha(summary) and record['step']==4
    training.verify_raw_validation_records(tmp_path,[record],joint,4,dict(updates=5),4)


@pytest.mark.parametrize('metric',['normalized_em_macro','lenient_macro','strict_macro'])
@pytest.mark.parametrize('invalid',[float('nan'),float('inf'),-0.1,1.1,True,None])
def test_qa_ledger_rejects_nonfinite_or_invalid_macro_values_before_reading_evidence(tmp_path,metric,invalid):
    result=dict(normalized_em_macro=.5,lenient_macro=.4,strict_macro=.3)
    result[metric]=invalid
    with pytest.raises(ValueError,match='finite macro scores'):
        validation.qa_validation_record(result,tmp_path/'summary.json',tmp_path/'outputs.jsonl',tmp_path)
