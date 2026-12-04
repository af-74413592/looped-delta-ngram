import sys,json,torch
from pathlib import Path
reference=Path(sys.argv[1]);sys.path[:0]=[str(reference/'src'),str(reference/'scripts')]
from looped_delta_ngram.memory.v4 import TokenNormalizer,KeyFrequency
from looped_delta_ngram.memory.v6 import V6Config,V6Memory
from looped_delta_ngram.memory.bidirectional_attention import BidirectionalExcessAttentionPool
from v6_runtime import V6Runner
from v8_clean_runtime import attach_v8_clean

def make(width=8,buckets=3):
    normal=TokenNormalizer(pieces={i:chr(97+i) for i in range(12)})
    freq=KeyFrequency(100,{(chr(97+i),):30 for i in range(12)})
    config=V6Config(hidden_size=width,row_dim=width,writer_width=128 if width==4096 else 4,head_dim=32 if width==4096 else 3,buckets=buckets,c_max=11.764791488647461,epsilon=.11764791488647461)
    memory=V6Memory(config,normal,freq)
    memory.W1.add_module('excess_pool',BidirectionalExcessAttentionPool(torch.zeros(5,5),1.,1.))
    runner=object.__new__(V6Runner);runner.memory=memory;runner.e1=True;runner.sources={}
    attach_v8_clean(runner)
    return memory

def export(memory):return {k:v.detach().clone() for k,v in memory.W1.state_dict().items()}
def trial(case):
    m=make(buckets=1 if case=='collision' else 3); initial=export(m)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=3e-4,weight_decay=.01)
    state=m.empty(); records=[]
    sequences=[[1,2,1,2],[1,2],[2,1,2]] if case!='collision' else [[1,1],[2,2],[1,1]]
    torch.manual_seed(71)
    for i,ids in enumerate(sequences):
        m.budget=0. if case=='rebirth' and i==1 else (0.8 if case=='active' else 10.)
        hidden=torch.randn(len(ids),8); emb=torch.randn(len(ids),8); attention=torch.rand(len(ids)+1,len(ids)+1); features=m.W1.excess_pool.feature_quadruples(hidden,attention,prefix_length=1,right_window=4,dtype=torch.float32)
        state=m.write_block(state,ids,hidden,emb,feature_quadruples=features)
        read=m.read(state,[1,2,1,2]);loss=(read*torch.arange(32).reshape(4,8)).sum()
        opt.zero_grad(set_to_none=True)
        if loss.requires_grad:loss.backward()
        grad={k:None if p.grad is None else p.grad.clone() for k,p in m.W1.named_parameters()}
        records.append(dict(delta={k:v.detach().clone() for k,v in state.delta.items()},scores={k:v.detach().clone() for k,v in state.scores.items()},masks={k:v.detach().clone() for k,v in state.masks.items()},counts=dict(state.counts),row_keys=dict(state.row_keys),loss=loss.detach(),grad=grad,inputs=(ids,hidden,emb,attention),budget=m.budget))
        opt.step();records[-1]['after']=export(m);state=state.detach()
    return dict(initial=initial,steps=records)
torch.set_num_threads(1)
result={case:trial(case) for case in ['repeat','collision','rebirth','active']}
full=make(4096,16384);result['full_initial']=export(full);result['full_parameters']=sum(p.numel() for p in full.parameters() if p.requires_grad)
sys.path.insert(0,str(reference/'tests'))
from test_v8_clean_runtime_8b import clean
from test_v6_runtime import question
from train_v6_curriculum import train_update
from v8_clean_raw_lm import raw_train_update
from v7_raw_lm import EPISODE_SCHEMA
result['native']={}
for arm in ['R','X']:
    runner=clean(arm);q=question();world=dict(id='world',family='babi_qa1',difficulty=1,blocks=['A red key.','A blue key.'],questions=[q])
    opt=torch.optim.AdamW([p for p in runner.writer.parameters() if p.requires_grad],lr=3e-4,weight_decay=.01)
    with torch.no_grad():
        state=runner.write_world(world)
        generated=runner.generate_question(state,q['question'],limit=8)
    record=dict(initial=export(runner.memory),tokens=generated['tokens'],delta={k:v.clone() for k,v in state.delta.items()},cycle=[])
    for i in range(4):
        row=train_update(runner,opt,[(world,q)],arm=arm)
        record['cycle'].append(dict(loss=row['full_token_loss_sum'],grad={k:None if p.grad is None else p.grad.clone() for k,p in runner.writer.named_parameters()},after=export(runner.memory)))
    ids=(runner.pilot.ids('A red key.')*60)[:517]
    episode=dict(schema=EPISODE_SCHEMA,id='article',group_id='group',split='train',kind='document',articles=[dict(id='a',token_ids=ids)])
    row=raw_train_update(runner,opt,episode,arm=arm)
    record['cycle'].append(dict(loss=row['full_token_loss_sum'],grad={k:None if p.grad is None else p.grad.clone() for k,p in runner.writer.named_parameters()},after=export(runner.memory)))
    result['native'][arm]=record;runner.close()
torch.save(result,sys.argv[2]);print('reference exported',result['full_parameters'])
