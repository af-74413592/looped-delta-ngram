import os
from pathlib import Path
import pytest
import torch
from looped_delta_ngram.qwen8b.mean_slot.memory import MeanSlotConfig, MeanSlotMemory
from looped_delta_ngram.qwen8b.mean_slot.pooling import BidirectionalExcessAttentionPool
from looped_delta_ngram.common.addressing import TokenNormalizer, DictKeyFrequency


def make(width=8,buckets=3):
    normal=TokenNormalizer(pieces={i:chr(97+i) for i in range(12)})
    frequency=DictKeyFrequency(100,{(chr(97+i),):30 for i in range(12)})
    config=MeanSlotConfig(hidden_size=width,row_dim=width,writer_width=128 if width==4096 else 4,
                          head_dim=32 if width==4096 else 3,buckets=buckets)
    pool=BidirectionalExcessAttentionPool(torch.zeros(5,5),1.,1.)
    return MeanSlotMemory(config,normal,frequency,pool=pool)


@pytest.fixture(scope='module')
def reference():
    path=os.environ.get('MEAN_SLOT_REFERENCE_FIXTURE')
    if not path:
        pytest.skip('set MEAN_SLOT_REFERENCE_FIXTURE to a frozen read-only reference export')
    torch.set_num_threads(1)
    return torch.load(Path(path),weights_only=True)


def same(actual,expected):
    assert actual.keys()==expected.keys()
    for key,value in actual.items():
        if torch.is_tensor(value):
            assert value.shape==expected[key].shape
            assert torch.equal(value,expected[key]), key
        else:
            assert value==expected[key],key


def test_full_width_seed_identity(reference):
    memory=make(4096,16384)
    same(memory.W1.state_dict(),reference['full_initial'])
    assert sum(p.numel() for p in memory.parameters() if p.requires_grad)==reference['full_parameters']


@pytest.mark.parametrize('case',['repeat','collision','rebirth','active'])
def test_three_optimizer_steps_match_reference(reference,case):
    memory=make(buckets=1 if case=='collision' else 3)
    expected=reference[case]
    same(memory.W1.state_dict(),expected['initial'])
    optimizer=torch.optim.AdamW([p for p in memory.parameters() if p.requires_grad],lr=3e-4,weight_decay=.01)
    state=memory.empty()
    for step in expected['steps']:
        memory.budget=step['budget']
        ids,hidden,embeddings,attention=step['inputs']
        features=memory.W1.excess_pool.feature_quadruples(hidden,attention,prefix_length=1,right_window=4,dtype=torch.float32)
        state=memory.write_block(state,ids,hidden,embeddings,feature_quadruples=features)
        for name in ('delta','scores','masks','counts','row_keys'):
            same(getattr(state,name),step[name])
        read=memory.read(state,[1,2,1,2])
        loss=(read*torch.arange(32).reshape(4,8)).sum()
        assert torch.equal(loss,step['loss'])
        optimizer.zero_grad(set_to_none=True)
        if loss.requires_grad:loss.backward()
        same({k:p.grad for k,p in memory.W1.named_parameters()},step['grad'])
        optimizer.step()
        same(memory.W1.state_dict(),step['after'])
        state=state.detach()


def test_source_successor_terminal_zero():
    memory=make()
    with torch.no_grad():memory.W1.next_token_projection.weight.fill_(.1)
    captured=[]
    handle=memory.W1.next_token_projection.register_forward_pre_hook(lambda module,args:captured.append(args[0]))
    emb=torch.arange(24).reshape(3,8).float()
    memory.write_block(memory.empty(),[1,2,3],torch.zeros(3,8),emb,feature_quadruples=torch.zeros(3,32))
    handle.remove()
    assert torch.equal(captured[0][:-1],emb[1:])
    assert torch.equal(captured[0][-1],torch.zeros(8))


def test_detach_and_rebirth_are_synchronous():
    memory=make();state=memory.empty()
    args=([1,2],torch.zeros(2,8),torch.zeros(2,8))
    state=memory.write_block(state,*args,feature_quadruples=torch.zeros(2,32))
    detached=state.detach()
    assert all(not tensor.requires_grad for field in ('delta','scores','masks') for tensor in getattr(detached,field).values())
    memory.budget=0
    state=memory._budget(state)
    assert all(not getattr(state,field) for field in ('delta','scores','masks','counts','row_keys','row_caps'))
    memory.budget=10
    state=memory.write_block(state,*args,feature_quadruples=torch.zeros(2,32))
    assert set(state.counts.values())=={1}
