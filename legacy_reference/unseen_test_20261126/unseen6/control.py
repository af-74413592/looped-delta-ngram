"""Local control of the authorized run on the pinned host."""
import json
from pathlib import Path
import sys
import shlex
here=Path(__file__).resolve().parent
workspace=here.parents[1]
out=workspace/'reports/v8_clean_8b_20261126/unseen_test'
sys.path.insert(0,str(here.parent/'v103_endpoints_20261121'))
from transfer import ops,put
ops.remote.connection=lambda:dict(ops._connection(),port=61818)
root='/data/codex-8b-unseen-six-20261126'
prefix=f"""from pathlib import Path
import os,sys,json,subprocess,datetime,hashlib
r=Path({root!r})
py={ops.PYTHON!r}
env={{**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}}
"""
def remote(code):
    return ops.execute(prefix+code)

if __name__=='__main__':
    action=sys.argv[1]
    if action=='prepare':
        files={n:here/n for n in ['prepare.py','common.py']}
        files.update({n:out/n for n in ['sample.json','checkpoints.json']})
        files['memory_qa_scoring.py']=workspace.parent/'looped-delta-ngram-master/src/looped_delta_ngram/memory_qa_scoring.py'
        put(files,root)
        print(remote("""subprocess.run([py,'-Bu',str(r/'prepare.py')],env=env,cwd=r,check=True)
print((r/'inputs_verified.json').read_text())"""))
    elif action=='push':
        put({n:here/n for n in sys.argv[2:]},root)
    elif action=='ready':
        print(remote(f"names={sys.argv[2:]!r}\n"+"""for name in names:
    path=r/(name+'_backend.py')
    assert name in ['closed','v8','v103']
    rec=r/(name+'.ready')
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    if rec.exists():assert rec.read_text()==h
    else:rec.write_text(h)
    print(name,h)"""))
    elif action=='launch':
        print(remote(f"cards={sys.argv[2:]!r}\n"+"""for card in cards:
    assert card in ('0','1')
    receipt=r/('worker_'+card+'.json')
    assert not receipt.exists()
    assert not subprocess.check_output(['nvidia-smi','-i',card,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    with (r/('worker_'+card+'.log')).open('xb') as f:
        proc=subprocess.Popen([py,'-Bu',str(r/'queue_worker.py'),card],cwd=r,env={**env,'CUDA_VISIBLE_DEVICES':card},stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    receipt.write_text(json.dumps(dict(pid=proc.pid,card=card)))
    print(card,proc.pid)"""))
    elif action=='status':
        print(remote("""for d in sorted((r/'groups').glob('*')):
    print(d.name,len(list((d/'rows').glob('*.json'))),[(p.name,p.read_text()[-220:]) for p in d.glob('*.error')],(d/'complete.json').exists())
print(subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader'],text=True))"""))
