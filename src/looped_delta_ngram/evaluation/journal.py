"""Write-once, digest-bound result batches shared by the evaluation suites."""
import hashlib
import json
import time


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def hash_value(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Journal:
    """Every reusable unit is bound to the run, its key and a digest of all files."""

    def __init__(self, root, identity, chain, *, ignore_keys=()):
        self.root, self.c = root, chain
        self.ignored_changes = []
        root.mkdir(parents=True, exist_ok=True)
        path = root / "job.json"
        if path.exists():
            existing = read(path)
            ignored = set(ignore_keys)
            same = ({k: v for k, v in existing.items() if k not in ignored}
                    == {k: v for k, v in identity.items() if k not in ignored})
            require(same, "cannot resume with different inputs, source, runtime or model")
            self.ignored_changes = sorted(k for k in ignored if existing.get(k) != identity.get(k))
        else:
            require(not any(root.iterdir()), "refusing to adopt orphaned outputs")
            chain.publish_json(path, identity)
        self.job = sha(path)

    def _receipt(self, key):
        return self.root / key / "receipt.json"

    def done(self, key):
        path = self._receipt(key)
        if not path.is_file():
            return False
        record = read(path)
        checksum = record.pop("sha256")
        require(checksum == hash_value(record) and record["job"] == self.job and record["key"] == key,
                f"receipt identity differs: {key}")
        require("result.json" in record["files"], f"missing output digest: {key}")
        for name, digest in record["files"].items():
            require((path.parent / name).resolve().parent == path.parent.resolve(), "unsafe output path")
            require(sha(path.parent / name) == digest, f"corrupt artifact: {key}/{name}")
        return True

    def commit(self, key, value, *, files=()):
        path = self._receipt(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        require(not path.exists(), "cannot replace committed unit")
        self.c.publish_json(path.parent / "result.json", value)
        record = dict(job=self.job, key=key,
                      files={n: sha(path.parent / n) for n in ("result.json", *files)})
        self.c.publish_json(path, dict(**record, sha256=hash_value(record)))
        print(json.dumps(dict(finished=key, time=time.strftime("%Y-%m-%dT%H:%M:%S"))), flush=True)

    def get(self, key):
        require(self.done(key), f"not committed: {key}")
        return read(self.root / key / "result.json")


def guard(chain, state, expected):
    require(chain.save(state) == expected, "read-only evaluation changed memory")


def checked(root, key):
    """Read a committed unit without creating or adopting an output tree."""
    job = read(root / "job.json")
    return Journal(root, job, None).get(key)
