"""Small UTF-8 artifact helpers."""
import json
from pathlib import Path


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def append_jsonl(path, obj):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(obj, ensure_ascii=False)+'\n')


def resolve_saved_asset(value, checkpoint, root=None):
    """Resolve historical model/bundle paths against their original run layout."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    if root is not None:
        return Path(root).resolve()/path
    run = Path(checkpoint).resolve().parent
    if run.parent.name != 'runs':
        raise ValueError('relative saved asset requires an explicit root outside the historical runs layout')
    return run.parent.parent/path
