"""Read-only export of completed conditions from the pinned host. Resume by content hash."""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile
import time

import control

OUT = control.out
GROUPS = ("closed_R","closed_X","v8_R","v8_X","v103_R","v103_X")
SAMPLE = "8e76455f7de88367da008185dc7034ce6096b3e0b98022264a1ae68bef25cb4d"
POLICY = "e15b8449e8c2c043d02a33f718bc42d80f2881ab9f34615726ed82d7c190b499"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def atomic_create(path, content):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing artifact differs: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".sync-", delete=False) as f:
        tmp = Path(f.name)
        f.write(content)
    try:
        os.link(tmp,path)
    except FileExistsError:
        if path.read_bytes() != content:
            raise
    finally:
        tmp.unlink(missing_ok=True)


def local_name(name):
    key=PurePosixPath(name)
    if key.is_absolute() or ".." in key.parts or "\\" in name or ":" in name:
        raise ValueError(name)
    if key.parts[0]=="groups" or name in ("sample.json","checkpoints.json"):
        return key.as_posix()
    return "run/"+key.as_posix()


def inventory(group):
    code = f"group={group!r}\n"+"""
files={}
paths=(r/'groups'/group).rglob('*') if group is not None else r.iterdir()
if group: assert (r/'groups'/group/'complete.json').is_file()
for p in sorted(paths):
    if p.is_dir() or p.name.startswith('.pending-'): continue
    assert not p.is_symlink() and p.is_file()
    assert p.suffix in {'.json','.py','.log','.ready','.lock','.error','.jsonl','.txt','.md'} or 'error' in p.name, p
    name=p.relative_to(r).as_posix()
    with p.open('rb') as f: files[name]={'bytes':p.stat().st_size,'sha256':hashlib.file_digest(f,'sha256').hexdigest()}
print(json.dumps(files))
"""
    return json.loads(control.remote(code))


def export(manifest):
    # Copy the completion marker after its rows; readers may safely treat it as a local commit.
    names=sorted(manifest,key=lambda name:(name.endswith("/complete.json"),name))
    missing=[]
    for name in names:
        path=OUT/local_name(name)
        if path.exists():
            assert checksum(path)==manifest[name]["sha256"],path
        else:
            missing.append(name)
    if not missing:
        return
    cfg=control.ops.remote.connection()
    cmd=['ssh','-p',str(cfg['port']),*control.ops.remote.options(cfg),cfg['user']+'@'+cfg['host'],
         'tar -C '+control.root+' -czf - --null -T -']
    zipped=subprocess.run(cmd,input=b"\0".join(n.encode() for n in missing)+b"\0",
                          stdout=subprocess.PIPE,check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(zipped),mode="r:gz") as archive:
        assert archive.getnames()==missing
        for name in missing:
            member=archive.getmember(name)
            assert member.isfile()
            raw=archive.extractfile(member).read()
            assert len(raw)==manifest[name]["bytes"] and hashlib.sha256(raw).hexdigest()==manifest[name]["sha256"],name
            atomic_create(OUT/local_name(name),raw)


def verify_group(group,items,checkpoints):
    folder=OUT/'groups'/group
    correct={f"{item['ordinal']:06}.json":item for item in items}
    assert {f.name for f in (folder/'rows').iterdir()}==set(correct)
    ckpt=None if group.startswith('closed') else checkpoints[{'v8':'V8 clean','v103':'V10.3'}[group.split('_')[0]]+' '+group[-1]]['sha256']
    protocol, complete = read(folder/'protocol.json'), read(folder/'complete.json')
    assert protocol['group']==complete['group']==group and protocol['checkpoint_sha256']==ckpt
    assert protocol['sample_sha256']==complete['sample_sha256']==SAMPLE and complete['n']==len(correct)==3095
    assert protocol['policy_sha256']==complete['policy']==POLICY
    assert protocol['backend_sha256']==complete['backend_sha256']
    for name,item in correct.items():
        row=read(folder/'rows'/name)
        assert all(row[k]==v for k,v in item.items()),name
        assert row['group']==group and row['id']==item['world_id']+'::'+item['question_id']
        assert row['sample_sha256']==SAMPLE and row['scorer_sha256']==POLICY and row['checkpoint_sha256']==ckpt
        assert isinstance(row['generation']['text'],str) and type(row['generation']['completed']) is bool
        assert 0<=row['n_generated']<=256 and (row['generation']['completed'] or row['n_generated']==256)
        assert all(type(row['score'][k]) is bool for k in ('strict_answer_correct','lenient_answer_correct','normalized_em'))
        if group=='v8_R' and item['family']=='controlled_relation_time' and item['kind']=='memory':
            assert row['route']['status']


def sync_completed(items,checkpoints):
    manifests={}
    while len(manifests)!=len(GROUPS):
        try:
            complete=json.loads(control.remote("print(json.dumps([p.parent.name for p in (r/'groups').glob('*/complete.json')]))"))
            assert set(complete)<=set(GROUPS)
            for group in sorted(set(complete)-set(manifests)):
                content=inventory(group)
                export(content)
                verify_group(group,items,checkpoints)
                manifests[group]=content
                print('verified',group,len(content),'files',flush=True)
        except (subprocess.SubprocessError,OSError) as err:
            print('retrying transport',type(err).__name__,str(err)[:160],flush=True)
        if len(manifests)!=len(GROUPS):
            time.sleep(30)
    return manifests


def main():
    data=read(OUT/'sample.json')
    items=data['items']
    serial=json.dumps(items,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
    assert hashlib.sha256(serial).hexdigest()==data['membership_sha256']==SAMPLE
    assert len(items)==3095 and len({v['group_id'] for v in items})==437
    manifests=sync_completed(items,read(OUT/'checkpoints.json'))
    regs=inventory(None)
    export(regs)
    for part in manifests.values():
        regs.update(part)
    for name,v in regs.items():
        path=OUT/local_name(name)
        assert path.stat().st_size==v['bytes'] and checksum(path)==v['sha256'],name
        v['local']=local_name(name)
    receipt=dict(remote_root=control.root,sample_sha256=SAMPLE,scorer_sha256=POLICY,
        group_count=len(GROUPS),expected_completed_rows=len(items)*len(GROUPS),
        verified_files=len(regs),verified_bytes=sum(v['bytes'] for v in regs.values()),files=regs)
    atomic_create(OUT/'sync_manifest.json',(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n').encode())
    print('complete',receipt['verified_files'],receipt['verified_bytes'],flush=True)


if __name__=="__main__":
    main()
