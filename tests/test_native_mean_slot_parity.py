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
from contextlib import contextmanager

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


@contextmanager
def calibrated_native_fixture(reference):
    from looped_delta_ngram.qwen38.mean_slot.runtime import RuntimeContext, attention_contract
    from looped_delta_ngram.qwen38.mean_slot.distributed import DistributedTopology
    from looped_delta_ngram.qwen38.mean_slot.fusion import ScopedUnigramFusion, UnigramResidualFusion, UnigramFusionConfig
    from looped_delta_ngram.qwen38.mean_slot.model_binding import Qwen38ModelBinding
    torch.manual_seed(19)
    backbone = reference.FixtureMcore()
    backbone.config.padded_vocab_size = 4
    ple = backbone.decoder.layers[1].ple
    layout = PLELayout(tuple(4 * i for i in range(16)), (4,) * 16)
    contract = attention_contract(backbone, 'd' * 64)
    capture = feature_module.NativeAttentionSumCapture(backbone, contract)
    try:
        with NativePLEAdapter(ple, layout) as adapter:
            fusion = UnigramResidualFusion(UnigramFusionConfig('broadcast', 'fixed', (1.,) * 4, None, 'float32'))
            binding = Qwen38ModelBinding(backbone, ScopedUnigramFusion(ple, fusion))
            runtime = RuntimeContext(backbone, adapter, reference.FixtureTokenizer(), DistributedTopology(),
                torch.device('cpu'), 4096, {'model': {'tokenizer_sha256': 'e' * 64}}, capture, binding, lambda: None)
            yield runtime
    finally:
        capture.close()


def test_real_native_source_address_calibration_and_unlabelled_logits(reference):
    from looped_delta_ngram.qwen38.mean_slot.backend import NativeForwardFrame
    with calibrated_native_fixture(reference) as runtime:
        frame, source, attention = runtime.capture_source((0, 1, 2))
        ids, addresses = runtime.capture_addresses((0, 1, 2))
        for name in ('native_ids', 'physical_rows', 'base_rows', 'valid_mask', 'write_mask'):
            compare(getattr(source.base, name), getattr(addresses, name))
        assert attention.shape == (1, 4, 4) and frame.write_mask.tolist() == [[False, True, True, True]]
        prefix, captured = runtime.capture_prefix((0, 1, 2, 0))
        before = runtime.binding.output_layer.calls
        with torch.no_grad():
            logits, _ = runtime.adapter.run_native(
                lambda: runtime.binding.logits_forward(prefix, torch.zeros(1, 4, 2560)),
                input_ids=prefix.input_ids, valid_mask=prefix.address_mask,
                owner_ids=torch.zeros(1, dtype=torch.long), mode='evidence', state=None)
        assert logits.shape == (1, 4, 4) and runtime.binding.output_layer.calls == before + 1
        assert captured.hidden.shape == (1, 4, 2560)


def test_real_native_pool_calibration_uses_train_attention_and_entry_scales(reference):
    from looped_delta_ngram.qwen38.mean_slot.calibration import calibrate_features_and_caps, calibration_settings
    config = dict(native_state_cap=.1, budget=.3, cap_quantile=.5,
        cap_epsilon_ratio=.01, prior_alpha=1., prior_beta=1., calibration_samples=2)
    settings = calibration_settings(config)
    with calibrated_native_fixture(reference) as runtime:
        payload = calibrate_features_and_caps(runtime, [(0, 1, 2, 3) * 32, (3, 2, 1, 0) * 32], settings)
        assert payload['baseline'].shape == (129, 129)
        assert payload['kappa_forward_init'] == payload['kappa_backward_init'] > 0
        assert payload['contract']['caps']['c_max'] > 0
        assert payload['contract']['statistics']['two_pass_attention_bitexact'] is True
        assert not runtime.binding.ple_module._forward_pre_hooks


def test_native_calibration_manifest_binds_real_backend_and_rejects_tampering(reference, tmp_path):
    import json
    from dataclasses import asdict
    from looped_delta_ngram.qwen38.mean_slot.array_priors import ExternalBlockFrequencyBuilder
    from looped_delta_ngram.qwen38.mean_slot.priors import PriorContract
    from looped_delta_ngram.qwen38.mean_slot.framing import source_framing
    from looped_delta_ngram.qwen38.mean_slot.runtime import identity_sha, digest
    from looped_delta_ngram.qwen38.mean_slot.calibration import bind_calibration, calibration_settings
    config = dict(native_state_cap=.1, budget=.3, cap_quantile=.5,
        cap_epsilon_ratio=.01, prior_alpha=1., prior_beta=1., calibration_samples=2)
    settings = calibration_settings(config)
    with calibrated_native_fixture(reference) as runtime:
        framing, layout = source_framing(runtime.tokenizer), runtime.adapter.layout
        contract = PriorContract(model_sha256=identity_sha(runtime.identity['model']), tokenizer_sha256='e' * 64,
            corpus_sha256='f' * 64, framing_sha256=framing.sha256, address_layout_sha256=identity_sha(asdict(layout)),
            write_mask_sha256=framing.write_mask_sha256, block_size=128, tail_policy='include', empty_policy='reject',
            native_capacity=layout.row_capacity, head_offsets=layout.head_offsets, head_vocab_sizes=layout.head_vocab_sizes,
            vocab_size=4, padding_token_id=None, alpha=1., beta=1.)
        ids, observed = runtime.capture_addresses((0, 1, 2))
        with ExternalBlockFrequencyBuilder(contract, tmp_path / 'workspace') as builder:
            builder.observe(observed, ids, contract_sha256=contract.sha256, real_lanes=torch.ones(1, dtype=torch.bool))
            artifact = builder.finish(tmp_path / 'priors')
            prior = {'contract': contract.state_dict(), 'sha256': artifact.sha256}
            artifact.close()
        baseline = torch.zeros(129, 129)
        pool_contract = {'capture_identity_sha256': runtime.capture.contract.identity_sha256,
            'model_identity_sha256': identity_sha(runtime.identity['model']), 'baseline_sha256': identity_sha(baseline.tolist()),
            'caps': {'c_max': 3., 'epsilon': .03, 'quantile': .5, 'epsilon_ratio': .01}, 'settings': settings,
            'prefix_ids': [3], 'training_blocks_sha256': '2' * 64,
            'statistics': {'two_pass_attention_bitexact': True, 'kappa_forward_init': .2, 'kappa_backward_init': .2,
                           'positive_excess_sum_fp64': .2 * 16256, 'pair_count': 16256}}
        payload = dict(baseline=baseline, kappa_forward_init=.2, kappa_backward_init=.2,
                       contract=pool_contract, contract_sha256=identity_sha(pool_contract))
        torch.save(payload, tmp_path / 'pool.pt')
        (tmp_path / 'budget_pressure_report.json').write_text('{}', encoding='utf-8')
        manifest = dict(schema='qwen38_native_calibration', status='complete', runtime=runtime.identity,
            settings=settings, prior=prior, expert=False, pool_contract_sha256=payload['contract_sha256'],
            files={'pool.pt': digest(tmp_path / 'pool.pt'), 'budget_pressure_report.json': digest(tmp_path / 'budget_pressure_report.json')})
        manifest['identity_sha256'] = identity_sha(manifest)
        (tmp_path / 'calibration.json').write_text(json.dumps(manifest), encoding='utf-8')
        with pytest.raises(ValueError, match='explicit positive'):
            bind_calibration(runtime, settings, tmp_path)
        bind_calibration(runtime, config, tmp_path)
        try:
            assert runtime.policy.readout == 'mean_slot'
            assert sum(value.numel() for value in runtime.module.parameters()) == 8626501
            runtime.module.eval()
            backend = runtime.inference_backend()
            assert backend.query_forward.__self__.fusion_scope is backend.read_scope
            assert runtime.identity['calibration_sha256'] == manifest['identity_sha256']
            assert runtime.identity['online_policy'] == dict(budget=.3, native_state_cap=.1, accumulation='float32')
        finally:
            runtime.priors.close()
    with (tmp_path / 'pool.pt').open('ab') as handle:
        handle.write(b'changed')
    with calibrated_native_fixture(reference) as runtime:
        with pytest.raises(ValueError, match='file content changed'):
            bind_calibration(runtime, config, tmp_path)


def test_native_dev_calibration_observes_router_codes_and_enables_inference(reference, tmp_path):
    import json
    from torch import nn
    from looped_delta_ngram.qwen38.mean_slot.calibration import calibrate_expert
    from looped_delta_ngram.qwen38.mean_slot.expert_calibration import ExpertThresholdEvidence
    from looped_delta_ngram.qwen38.mean_slot.runtime import identity_sha

    class TopKRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(4, 2560) * .01, requires_grad=False)
        def gating(self, hidden):
            return torch.nn.functional.linear(hidden, self.weight)
        def forward(self, hidden):
            return self.gating(hidden)

    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    (prepared / 'prepared.json').write_text(json.dumps({'protected_groups': {'train': ['training'], 'test': ['testing']}}), encoding='utf-8')
    dev = tmp_path / 'dev.json'
    dev.write_text(json.dumps({'split': 'dev', 'tokenizer_sha256': 'e' * 64, 'records': [
        {'id': 'dev-probe', 'group_id': 'development', 'source_blocks': [[0, 1]], 'prompt_ids': [2, 0],
         'supported_source_positions': [[0, 0]]}]}), encoding='utf-8')
    with calibrated_native_fixture(reference) as runtime:
        handles = []
        for layer in runtime.model.decoder.layers:
            layer.router = TopKRouter().eval()
            handles.append(layer.register_forward_hook(lambda module, args, output:
                (module.router(output[0].reshape(-1, 4, 2560).mean(1)), None)[1]))
        runtime.module = MeanSlotAddons(SourceFeatures(torch.zeros(16, 16), .2, .3,
            calibration_identity_sha256='1' * 64, capture_identity_sha256=runtime.capture.contract.identity_sha256),
            vocab_size=4, accumulation='float32').eval()
        runtime.policy = online.OnlinePolicy('3' * 64, (online.BudgetPopulation('shared', ('native', 'unigram'), 10.),),
            state_caps=state.StateCapPolicy(native=state.StateCapConfig('native_relative', 1.)))
        runtime.priors = SimpleNamespace(sha256='3' * 64, priors={**{('native', i): .01 for i in range(1, 65)}, **{('unigram', i): .01 for i in range(4)}})
        runtime.caps_provider = reference.fixture_caps
        policy = dict(budget=10., native_state_cap=1., accumulation='float32')
        runtime.identity = {**runtime.identity, 'online_policy': policy, 'online_policy_sha256': identity_sha(policy)}
        try:
            with pytest.raises(ValueError, match='bound explicit online policy'):
                calibrate_expert(runtime, [(0, 1, 2), (1, 3, 2)], dev,
                    {'expert_top_k': 1, **policy, 'budget': 9.}, prepared=prepared)
            spec = calibrate_expert(runtime, [(0, 1, 2), (1, 3, 2)], dev, {'expert_top_k': 1, **policy}, prepared=prepared)
            evidence = ExpertThresholdEvidence.from_state_dict(spec['threshold'])
            assert evidence.origin == 'native_dev_zero_observed_unsupported'
            assert evidence.observations and any(item.best_overlap >= 0 for item in evidence.observations)
            assert spec['means'].shape == (3, 4) and torch.isfinite(spec['means']).all()
            assert all('gating' not in layer.router.__dict__ for layer in runtime.model.decoder.layers)
            runtime.expert_spec = spec
            backend = runtime.inference_backend(expert_fallback=True)
            assert backend.expert_provider.threshold_evidence == evidence
            assert backend.expert_provider.binding is backend.query_forward.__self__
            assert spec['online_policy'] == policy
            runtime.expert_spec = {**spec, 'online_policy': {**policy, 'budget': 9.}}
            with pytest.raises(ValueError, match='expert evidence differs'):
                runtime.inference_backend(expert_fallback=True)
        finally:
            for handle in handles:
                handle.remove()
