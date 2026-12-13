"""Atomic JSON publication and advisory locks shared by both readers."""
import json
import os
from pathlib import Path


def lock(path):
    # Leave the file in place after close. Unlinking a live lock would allow
    # another process to acquire a lock on a different inode at the same path.
    stream = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return stream
    except OSError as exc:
        stream.close()
        raise RuntimeError(f"cannot lock {path.parent}; another chain may be running") from exc


def _fsync_dir(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _atomic_bytes(path, data: bytes):
    path = Path(path)
    tmp = path.with_name("." + path.name + ".tmp")
    with tmp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def publish_json(path, value):
    _atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode("utf-8"))
