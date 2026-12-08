"""Bindings and crash-safe UTF-8 publication for the six-condition experiment."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent
DATA = Path('/data/codex-v7-formal-slot-retention-20261110/data/evaluation')
SAMPLE = '8e76455f7de88367da008185dc7034ce6096b3e0b98022264a1ae68bef25cb4d'
PLAN = '0a2a0b3fa9ab5ea3612824d8621de548a20a549dca4f079d0d6b9de3701a2d9c'
WORLDS = '4e1675f8d5f71b3311846421f0119a42d8f3feb151de5259ea3dd83ba40bb5d2'
POLICY = 'e15b8449e8c2c043d02a33f718bc42d80f2881ab9f34615726ed82d7c190b499'
GROUPS = ('v8_R','v103_R','v8_X','v103_X','closed_R','closed_X')
V8 = Path('/data/codex-v8-clean-full-20261124')
V103 = Path('/data/codex-bucket-delta-v103-full-20261121')

def read(path):
    return json.loads(path.read_bytes())

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),
                                     allow_nan=False).encode()).hexdigest()

def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def sample():
    data=read(ROOT/'sample.json')
    items=data['items']
    assert digest(items)==data['membership_sha256']==SAMPLE
    assert (len(items),len({r['ordinal'] for r in items}),len({r['group_id'] for r in items}))==(3095,3095,437)
    return items

def publish(path, data):
    """Hard-link a fully synced record into place. Never replace a committed result."""
    content=(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.pending-', delete=False) as out:
        tmp=Path(out.name)
        try:
            out.write(content)
            out.flush()
            os.fsync(out.fileno())
            os.link(tmp,path)
            fd=os.open(path.parent,os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)
