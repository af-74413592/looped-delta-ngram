"""Control the separate full-context supplement without altering the six-group run."""
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'unseen6_20261126'))
import control

ROOT = '/data/codex-8b-unseen-full-20261126'
OUT = WORK/'reports/v8_clean_8b_20261126/unseen_test'
PROMPT = WORK/'reports/v8_clean_8b_20261126/backbone_val/context_v2/workers/R/val_backbone.py'
SCORER = WORK.parent/'looped-delta-ngram-master/src/looped_delta_ngram/memory_qa_scoring.py'


def remote(code):
    return control.remote('old=r\nr=Path('+repr(ROOT)+')\n'+code)


def snapshot():
    report = OUT.parent
    paths = set(report.rglob('*.md')) | set(report.rglob('metrics.json'))
    for group in ('closed_R', 'closed_X', 'v8_R', 'v8_X', 'v103_R', 'v103_X'):
        paths.update(p for p in (OUT/'groups'/group).rglob('*') if p.is_file())
    return {p.relative_to(WORK).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


if __name__ == '__main__':
    action = sys.argv[1]
    if action == 'prepare':
        protected = HERE/'protected_before.json'
        assert not protected.exists()
        protected.write_text(json.dumps(snapshot(), indent=2), encoding='utf8')
        for group in ('full_R', 'full_X'):
            assert not (OUT/'groups'/group).exists()
        receipt = dict(prompt_source_path=PROMPT.relative_to(WORK).as_posix(),
            prompt_source_sha256=hashlib.sha256(PROMPT.read_bytes()).hexdigest(),
            scorer_file_sha256=hashlib.sha256(SCORER.read_bytes()).hexdigest())
        source = HERE/'source_receipt.json'
        with source.open('x', encoding='utf8') as f:
            json.dump(receipt, f)
        control.put({'run_full.py': HERE/'run_full.py', 'prompt_source.py': PROMPT,
                     'source_receipt.json': source, 'backbone_manifest.json': OUT/'backbone_manifest.json'}, ROOT)
        print(remote("""sys.path.insert(0,str(old))
from common import file_sha,read,publish,sample,POLICY
from memory_qa_scoring import policy_sha256
assert policy_sha256()==POLICY
assert file_sha(old/'memory_qa_scoring.py')==read(r/'source_receipt.json')['scorer_file_sha256']
assert len(sample())==3095
protected={str(p.relative_to(old)):file_sha(p) for p in old.rglob('*') if p.is_file()}
publish(r/'protected_remote_before.json',protected)
manifest=read(r/'backbone_manifest.json')
assert file_sha(Path(manifest['path']))==manifest['sha256']
model=Path('/data/codex-v6-20261103/models/Qwen3-8B')
for name,item in {**manifest['manifest']['metadata'],**manifest['manifest']['weights']}.items():
    assert file_sha(model/name)==item['sha256'],name
publish(r/'model_verified.json',dict(model=str(model),revision=manifest['manifest']['revision'],
    manifest_sha256=manifest['sha256'],files={k:v['sha256'] for k,v in {**manifest['manifest']['metadata'],**manifest['manifest']['weights']}.items()}))
compile((r/'run_full.py').read_text(),str(r/'run_full.py'),'exec')
sys.path.insert(0,str(r))
import run_full
print('verified prompt import, current scorer, frozen sample and all original backbone files')
"""))
    elif action == 'launch':
        print(remote("""for arm,card in [('X','0'),('R','1')]:
    assert not (r/('launch_'+arm+'.json')).exists()
    assert not subprocess.check_output(['nvidia-smi','-i',card,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    with (r/('worker_'+arm+'.log')).open('xb') as log:
        proc=subprocess.Popen([py,'-Bu',str(r/'run_full_v2.py'),arm],cwd=r,env={**env,'CUDA_VISIBLE_DEVICES':card},
            stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    (r/('launch_'+arm+'.json')).write_text(json.dumps(dict(pid=proc.pid,card=card,arm=arm,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())))
    print(arm,card,proc.pid)
"""))
    elif action == 'status':
        print(remote("""for arm in ['R','X']:
    folder=r/'groups'/('full_'+arm)
    print(arm,len(list((folder/'rows').glob('*.json'))),'complete',(folder/'complete.json').exists())
    log=r/('worker_'+arm+'.log')
    if log.exists():print('\\n'.join(log.read_text().splitlines()[-3:]))
print(subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True))
"""))
    elif action == 'verify-protected':
        assert snapshot()==json.loads((HERE/'protected_before.json').read_bytes())
        print('local protected artifacts unchanged')
        print(remote("""from common import file_sha,read
before=read(r/'protected_remote_before.json')
after={str(p.relative_to(old)):file_sha(p) for p in old.rglob('*') if p.is_file()}
assert before==after
print('remote six-condition run unchanged')
""".replace('from common import file_sha,read', 'sys.path.insert(0,str(old))\nfrom common import file_sha,read')))
