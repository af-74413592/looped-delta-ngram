"""Hold a cross-card group lock until the group's GPU process exits."""
import fcntl
import os
import subprocess
import sys
import time
import uuid
from common import ROOT,GROUPS

card=sys.argv[1]
assert os.environ['CUDA_VISIBLE_DEVICES']==card
while True:
    if all((ROOT/'groups'/g/'complete.json').exists() for g in GROUPS):
        break
    claimed=False
    for group in GROUPS:
        f=ROOT/'groups'/group
        f.mkdir(parents=True,exist_ok=True)
        if not (ROOT/(group.split('_')[0]+'.ready')).is_file():
            continue
        with (f/'group.lock').open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (f/'complete.json').exists() or (f/'last.error').exists():
                continue
            attempt=uuid.uuid4().hex[:12]
            path=f/(attempt+'.log')
            with path.open('xb') as log:
                proc=subprocess.Popen([sys.executable,'-Bu',str(ROOT/'run_group.py'),group],
                    stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
                print(group,card,proc.pid,attempt,flush=True)
                rc=proc.wait()
            if rc:
                (f/'last.error').write_text(f'{attempt} exit {rc}')
            claimed=True
            break
    if not claimed:
        time.sleep(3)
