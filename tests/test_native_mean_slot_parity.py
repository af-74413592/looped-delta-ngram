"""Differential checks against a caller-provided read-only reference adapter."""
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from looped_delta_ngram.qwen38.mean_slot.model import MeanSlotAddons
from looped_delta_ngram.qwen38.mean_slot.source_features import SourceFeatures
from looped_delta_ngram.qwen38.mean_slot import online, state, writer, native_capture, successor, adjoint
from looped_delta_ngram.qwen38.mean_slot import source_features as feature_module, schedule
from looped_delta_ngram.qwen38.mean_slot.model import make_backend
from looped_delta_ngram.qwen38.mean_slot.adapter import NativePLEAdapter
from looped_delta_ngram.qwen38.mean_slot.layout import PLELayout

CURRENT=SimpleNamespace(Addons=MeanSlotAddons, Features=SourceFeatures, online=online, state=state,
    writer=writer,native_capture=native_capture,successor=successor,adjoint=adjoint,READOUT='mean_slot',
    feature_module=feature_module,schedule=schedule,make_backend=make_backend,NativePLEAdapter=NativePLEAdapter,PLELayout=PLELayout)

@pytest.fixture(scope='module')
def reference():
    path=os.environ.get('NATIVE_REFERENCE_ADAPTER')
    if not path:pytest.skip('set NATIVE_REFERENCE_ADAPTER for differential acceptance')
    spec=importlib.util.spec_from_file_location('native_reference',path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result

@pytest.fixture(scope='module',autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)

def model(api):
    return api.Addons(api.Features(torch.zeros(16,16),.2,.3,calibration_identity_sha256='11'*32,
        capture_identity_sha256='22'*32),vocab_size=8,accumulation='float32',seed=17)

def policy(api,budget=.1):
    return api.online.OnlinePolicy('33'*32,(api.online.BudgetPopulation('shared',('native','unigram'),budget),),
        state_caps=api.state.StateCapPolicy(native=api.state.StateCapConfig('native_relative',.1)),readout=api.READOUT)

def compare(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    torch.testing.assert_close(a,b,atol=0,rtol=0)

def compare_states(a,b):
    for bank in ('native','unigram'):
        left,right=getattr(a,bank),getattr(b,bank)
        for key in ('scores','masks','priors'):compare(getattr(left,key),getattr(right,key))
        for key in ('owner_ids','row_ids','delta','counts','base_rows'):compare(getattr(left.rows,key),getattr(right.rows,key))
    assert set(a.controllers)==set(b.controllers)
    for key in a.controllers:
        assert a.controllers[key].ledger.block_count==b.controllers[key].ledger.block_count

def detach(api,memory):
    banks=[]
    for name in ('native','unigram'):
        old=getattr(memory,name);r=old.rows
        bank=api.state.ActiveRowBank(r.owner_ids,r.row_ids,r.delta.detach(),r.counts,r.base_rows)
        banks.append(api.online.ScoredBank(bank,old.scores.detach(),old.masks.detach(),old.priors))
    return api.online.OnlineMemory(memory.policy,*banks,memory.controllers)

def block(api,module,memory,index):
    torch.manual_seed(700+index)
    ids=torch.tensor([[99,0,1,0]])
    valid=torch.ones(1,4,dtype=torch.bool);write=valid.clone();write[:,0]=False
    # Every repeated token/head shares one physical row, including native collisions.
    rows=torch.arange(1,17)[None,None].expand(1,4,16).clone();rows[:,0]=0
    base=torch.full((1,4,16,160),.5)
    obs=api.native_capture.NativeBaseObservation(base,rows-1,rows,torch.tensor([0]),valid,write,torch.bfloat16,'fixture','evidence')
    hidden=torch.randn(1,4,2560)
    attention=torch.rand(1,4,4).tril()
    features=module.features(hidden,write,summed_attention=attention)
    source=api.successor.InputSuccessorObservation(torch.randn(1,4,2560),write)
    assert not bool(source.next_embeddings()[:,-1].count_nonzero())
    assert not bool(source.next_embeddings()[:,0].count_nonzero())
    events=module.writer(features,obs,ids,memory.memory,owner_ids=obs.owner_ids,successor=source,
        unigram_caps=torch.full((3,),11.76))
    priors={**{('native',i):.01 for i in range(1,17)},**{('unigram',i):.01 for i in range(8)}}
    return memory.apply_block(events,block_indices={0:index},prior_probabilities=priors,prior_contract_sha256='33'*32).state

def test_initialization_and_three_optimizer_steps(reference):
    models=[model(api) for api in (reference,CURRENT)]
    assert sum(p.numel() for p in models[0].parameters())==sum(p.numel() for p in models[1].parameters())==8626501
    assert models[0].state_dict().keys()==models[1].state_dict().keys()
    for key,value in models[0].state_dict().items():compare(value,models[1].state_dict()[key])
    models[1].load_state_dict(models[0].state_dict(),strict=True)
    optimizers=[torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01) for m in models]
    memories=[api.online.OnlineMemory.empty(policy(api)) for api in (reference,CURRENT)]
    for update in range(3):
        losses=[]
        for side,api in enumerate((reference,CURRENT)):
            optimizers[side].zero_grad(set_to_none=True)
            for offset in range(3):memories[side]=block(api,models[side],memories[side],3*update+offset)
            memory=memories[side];view=memory.reader_view()
            native=view.read_native(torch.zeros(16,dtype=torch.long),torch.arange(1,17),torch.full((16,160),.5))
            unigram=view.read_unigram(torch.tensor([0,0]),torch.tensor([0,1]))
            loss=(native-.8).square().mean()+(unigram-.2).square().mean()
            loss.backward();losses.append(loss.detach())
        compare(losses[0],losses[1]);compare_states(*memories)
        for (name,p),(other,q) in zip(models[0].named_parameters(),models[1].named_parameters(),strict=True):
            assert name==other and (p.grad is None)==(q.grad is None)
            if p.grad is not None:compare(p.grad,q.grad)
        for optimizer in optimizers:optimizer.step()
        for p,q in zip(models[0].parameters(),models[1].parameters(),strict=True):compare(p,q)
        memories=[detach(api,m) for api,m in zip((reference,CURRENT),memories)]

def simple_write(api,memory,index,row,score):
    owner=torch.tensor([0]);native_row=torch.tensor([row+1]);unigram_row=torch.tensor([row])
    native=api.writer.BankWriteEvents('native',owner,native_row,torch.ones(1,160),torch.tensor([score]),torch.ones(1,160)*.5)
    unigram=api.writer.BankWriteEvents('unigram',owner,unigram_row,torch.ones(1,2560),torch.tensor([score]),torch.zeros(1,2560))
    events=api.writer.TwoBankWriteEvents(owner,native,unigram)
    priors={('native',i):.01 for i in range(1,4)}|{('unigram',i):.01 for i in range(3)}
    return memory.apply_block(events,block_indices={0:index},prior_probabilities=priors,prior_contract_sha256='33'*32).state

def test_pruning_and_rebirth_restarts_score_and_count(reference):
    memories=[api.online.OnlineMemory.empty(policy(api,.005)) for api in (reference,CURRENT)]
    for index,(row,score) in enumerate([(0,2.),(0,4.),(1,30.),(0,100.)]):
        memories=[simple_write(api,m,index,row,score) for api,m in zip((reference,CURRENT),memories)]
        compare_states(*memories)
    for memory in memories:
        assert memory.native.rows.counts.tolist()==[1]
        assert memory.unigram.rows.counts.tolist()==[1]
        assert memory.unigram.scores.tolist()==[100.]

@pytest.mark.parametrize('mode',['direct','adjoint'])
def test_bound_native_split_readout_three_updates(reference,mode):
    torch.manual_seed(17)
    backbone=reference.FixtureMcore()
    apis=(reference,CURRENT)
    modules=[api.Addons(api.Features(torch.zeros(16,16),.2,.3,calibration_identity_sha256=reference.CALIBRATION_ID,
        capture_identity_sha256=reference.CAPTURE_ID),vocab_size=4,accumulation='float32',seed=17) for api in apis]
    optimizers=[torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01) for m in modules]
    for update in range(3):
        results=[]
        for api,module,optimizer in zip(apis,modules,optimizers):
            s=api.schedule
            plan=s.UpdatePlan('qa',(s.Trajectory('owner',(
                s.WriteBlock((0,1,2)),s.QueryBlock((0,1,2,0),(-100,-100,2,0)),
                s.WriteBlock((0,2,1)),s.QueryBlock((0,2,1,0),(-100,-100,1,0))), 'world'),))
            bridge=api.adjoint.MultiTensorAdjointBridge() if mode=='adjoint' else None
            backward=api.adjoint.StreamingAdjointBackward(bridge,query_batch_size=1) if bridge is not None else api.adjoint.DirectBackward()
            with reference.fixture_backend(api,module,backbone,bridge) as backend:
                result=s.run_optimizer_update(plan,backend,optimizer,backward=backward,clip_norm=1.)
                results.append(result)
        compare(results[0].execution.loss_sum,results[1].execution.loss_sum)
        left=dict(results[0].execution.final_states)['owner'].memory
        right=dict(results[1].execution.final_states)['owner'].memory
        compare_states(left,right)
        for (name,p),(other,q) in zip(modules[0].named_parameters(),modules[1].named_parameters(),strict=True):
            assert name==other and (p.grad is None)==(q.grad is None)
            if p.grad is not None:compare(p.grad,q.grad)
            compare(p,q)
