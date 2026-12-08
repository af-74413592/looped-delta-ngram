import json
from collections import defaultdict
from common import DATA, ROOT, PLAN, WORLDS, SAMPLE, POLICY, digest, file_sha, publish, read, sample
from memory_qa_scoring import policy_sha256

items=sample()
assert policy_sha256()==POLICY
plan_file=DATA/'test_plan.json'
world_file=DATA/'test_worlds.jsonl'
assert file_sha(plan_file)==PLAN and file_sha(world_file)==WORLDS
plan=read(plan_file)['items']
by_world=defaultdict(list)
for item in items:
    ref=plan[item['ordinal']]
    assert all(ref[k]==v for k,v in item.items() if k!='ordinal')
    assert ref['id']==item['world_id']+'::'+item['question_id']
    by_world[item['world_id']].append(ref)
index={}
with world_file.open('rb') as f:
    while True:
        pos=f.tell()
        line=f.readline()
        if not line:
            break
        world=json.loads(line)
        wid=world['id']
        if wid not in by_world:
            continue
        assert wid not in index and world['split']=='test'
        whash=digest(world)
        qmap={q['id']:q for q in world['questions']}
        for ref in by_world[wid]:
            q=qmap[ref['question_id']]
            assert digest(q)==ref['question_sha256'] and whash==ref['world_sha256']
            assert (world['group_id'],world['family'],q['kind'])==(ref['group_id'],ref['family'],ref['kind'])
        index[wid]={'offset':pos,'length':len(line),'sha256':whash}
assert set(index)==set(by_world) and len(index)==1291
ckpts=read(ROOT/'checkpoints.json')
for rec in ckpts.values():
    from pathlib import Path
    assert file_sha(Path(rec['path']))==rec['sha256']
publish(ROOT/'index.json',index)
publish(ROOT/'inputs_verified.json',dict(sample=SAMPLE,plan=PLAN,worlds=WORLDS,questions=len(items),
    selected_worlds=len(index),source_groups=437,checkpoint_sha256={k:v['sha256'] for k,v in ckpts.items()},
    policy=POLICY,data_path=str(world_file)))
