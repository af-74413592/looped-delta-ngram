"""One GPU, one claimed condition. Persist each completed question as a separate transaction."""
from pathlib import Path
import importlib
import json
import os
import sys
import time
from common import ROOT,DATA,SAMPLE,POLICY,GROUPS,file_sha,digest,read,sample,publish
from memory_qa_scoring import score_row,policy_sha256

def run(group):
    assert group in GROUPS and policy_sha256()==POLICY
    family,arm=group.split('_')
    folder=ROOT/'groups'/group
    ckpt=None if family=='closed' else read(ROOT/'checkpoints.json')[{'v8':'V8 clean','v103':'V10.3'}[family]+' '+arm]['sha256']
    items=sample()
    assert read(ROOT/'inputs_verified.json')['sample']==SAMPLE
    index=read(ROOT/'index.json')
    labels=('strict_answer_correct','lenient_answer_correct','normalized_em')
    def target(item):
        return folder/'rows'/f"{item['ordinal']:06}.json"
    pending=[]
    for item in items:
        path=target(item)
        if path.exists():
            row=read(path)
            assert all(row[k]==v for k,v in item.items())
            assert (row['group'],row['sample_sha256'],row['scorer_sha256'],row['checkpoint_sha256'])==(group,SAMPLE,POLICY,ckpt)
        else:
            pending.append(item)
    code_hash=file_sha(ROOT/(family+'_backend.py'))
    assert code_hash==(ROOT/(family+'.ready')).read_text()
    backend=importlib.import_module(family+'_backend').load(arm)
    receipt=dict(group=group,sample_sha256=SAMPLE,policy_sha256=POLICY,backend_sha256=code_hash,
                 checkpoint_sha256=ckpt, backend=backend.receipt)
    if (folder/'protocol.json').exists():
        assert read(folder/'protocol.json')==receipt
    else:
        publish(folder/'protocol.json',receipt)
    def commit(item,q,gen,elapsed):
        assert type(gen['completed']) is bool and type(gen['text']) is str and 0<=gen['n_generated']<=256
        assert gen['completed'] or gen['n_generated']==256
        assert (q['kind'],q['id'])==(item['kind'],item['question_id'])
        row=dict(**item,id=item['world_id']+'::'+item['question_id'],stratum=item['family']+'/'+item['kind'],
                 group=group,readout_arm=arm,sample_sha256=SAMPLE,checkpoint_sha256=ckpt,scorer_sha256=POLICY,
                 reference={k:q[k] for k in ('answer','kind','needs_recall')},
                 generation={'text':gen['text'],'completed':gen['completed']},
                 n_generated=gen['n_generated'],elapsed_seconds=elapsed)
        if 'route' in gen:
            row['route']=gen['route']
        if 'prompt_tokens' in gen:
            row['prompt_tokens']=gen['prompt_tokens']
        if family=='v8' and arm=='R' and item['family']=='controlled_relation_time' and item['kind']=='memory':
            assert isinstance(row.get('route'),dict)
        score=score_row(row,arm=arm)
        row['score']={k:score[k] for k in labels}
        publish(target(item),row)
    old_wid=None
    prepared=[]
    try:
        with (DATA/'test_worlds.jsonl').open('rb') as stream:
            for item in pending:
                wid=item['world_id']
                if wid!=old_wid:
                    entry=index[wid]
                    stream.seek(entry['offset'])
                    world=json.loads(stream.read(entry['length']))
                    assert world['id']==wid and digest(world)==entry['sha256']
                    questions={q['id']:q for q in world['questions']}
                    old_wid=wid
                q=questions[item['question_id']]
                if family=='closed':
                    prepared.append((backend.tokens(q['question']),item,{k:q[k] for k in ('id','kind','answer','needs_recall')}))
                else:
                    start=time.monotonic()
                    gen=backend.generate(world,q)
                    commit(item,q,gen,time.monotonic()-start)
        if family=='closed':
            prepared.sort(key=lambda task:len(task[0]))
            cursor=0
            while cursor<len(prepared):
                batch=[prepared[cursor]]
                cursor+=1
                while cursor<len(prepared) and len(batch)<12 and len(prepared[cursor][0])*(len(batch)+1)<=7500:
                    batch.append(prepared[cursor])
                    cursor+=1
                start=time.monotonic()
                gens=backend.batch([ids for ids,_,_ in batch])
                elapsed=(time.monotonic()-start)/len(batch)
                for (_,item,q),gen in zip(batch,gens,strict=True):
                    commit(item,q,gen,elapsed)
    finally:
        backend.close()
    assert {p.name for p in (folder/'rows').glob('*.json')}=={target(i).name for i in items}
    publish(folder/'complete.json',dict(group=group,n=len(items),sample_sha256=SAMPLE,policy=POLICY,
                                         backend_sha256=code_hash))

if __name__=='__main__':
    run(sys.argv[1])
