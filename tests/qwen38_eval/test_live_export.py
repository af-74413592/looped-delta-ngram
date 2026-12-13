"""CPU tests of live TP export, continuation recovery and fixed-snapshot handoff."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from looped_delta_ngram.evaluation.journal import hash_value, read, sha
from looped_delta_ngram.evaluation.storage import publish_json
from looped_delta_ngram.qwen38.evaluation import engine, live_export, pipeline


class Writer:
    """Only a continuation carries the ordered blocks needed for further writes."""

    def __init__(self, stop):
        self.stop = stop
        self.writes, self.restored = [], []
        self.reset()

    def reset(self):
        self.blocks = []

    @property
    def epoch(self):
        return len(self.blocks)

    def memory_sha256(self):
        return hash_value(self.blocks)

    def write(self, block):
        if block == [self.stop]:
            raise InterruptedError("simulated worker loss")
        self.writes.append(block)
        self.blocks.append(block)
        return dict(epoch=self.epoch, native_rows=self.epoch, unigram_rows=self.epoch)

    def save(self, path, identity):
        assert identity["epoch"] == self.epoch and identity["state_content_sha256"] == self.memory_sha256()
        publish_json(path, dict(identity=identity, blocks=self.blocks))
        return sha(path)

    def restore(self, path, digest, identity):
        if sha(path) != digest:
            raise ValueError("changed continuation")
        saved = read(path)
        assert saved["identity"] == identity
        self.blocks = saved["blocks"]
        self.restored.append((identity["state"], self.epoch))
        assert identity["state_content_sha256"] == self.memory_sha256()
        return self.memory_sha256()

    def export(self, path, identity):
        assert identity["state_content_sha256"] == self.memory_sha256()
        publish_json(path, identity)
        return sha(path)


@pytest.fixture
def job(tmp_path, monkeypatch):
    blocks = {"F0": [], "F1": [[10], [11]], "F2": [[20], [21], [22], [23], [24]],
              "conv-26": [[30], [31]], "conv-30": [[40]]}
    states = [dict(name=k, writes=len(v), reset=k in ("F0", "conv-26", "conv-30"), source_sha256=hash_value(v))
              for k, v in blocks.items()]
    spec = dict(states=blocks, drift={}, nll={})
    plan = SimpleNamespace(root=tmp_path / "plan", states=list(blocks), digest=hash_value(states),
                           meta=dict(states=states), load={"native": spec}.__getitem__)
    source = dict(checkpoint_sha256="1"*64, step=1, tp=8, backend="vllm", expert_fallback=False)
    options = dict(model=tmp_path / "model", fork=tmp_path / "fork", calibration=tmp_path / "cal",
                   checkpoint=tmp_path / "run" / "final.pt", tp=8)
    output = tmp_path / "live"
    job = SimpleNamespace(plan=plan, source=source, options=options, output=output, blocks=blocks,
                          stop=None, sessions=[])

    def start(path, **kwargs):
        assert path == output and kwargs == options
        session = Writer(job.stop)
        job.sessions.append(session)
        return nullcontext(session)

    monkeypatch.setattr(live_export, "open_live", start)
    job.run = lambda: live_export.execute_live(plan, output, source, options, interval=2)
    return job


def test_resume_twice_preserves_exact_source_order_and_resets_conversations(job):
    folder = job.output / "states/F2"
    for stop, offset in ((22, 2), (24, 4)):
        job.stop = stop
        with pytest.raises(InterruptedError):
            job.run()
        progress = read(folder / "progress.json")
        assert progress["written"] == offset
        assert progress["prefix_sha256"] == hash_value(job.blocks["F2"][:offset])
        assert progress["binding"]["start_epoch"] == len(job.blocks["F1"])
        assert not (folder / "receipt.json").exists()
        with pytest.raises(ValueError, match="not committed"):
            pipeline._export(job.plan, job.output)

    job.stop = None
    completed = job.run()
    assert job.sessions[1].restored[-1] == ("F2", 4)
    assert job.sessions[2].restored[-1] == ("F2", 6)
    assert [b for session in job.sessions for b in session.writes] == sum(job.blocks.values(), [])
    assert not list(folder.glob("progress*"))
    journal, source, states = pipeline._export(job.plan, job.output)
    assert source == job.source and journal.job == completed["job_sha256"]
    for name, blocks in job.blocks.items():
        expected = job.blocks["F1"] + blocks if name == "F2" else blocks
        assert states[name]["state_content_sha256"] == hash_value(expected)
        if name.startswith("conv-"):
            identity = journal.get("states/" + name)["writer_identity"]
            assert identity["previous"] is None and identity["start_epoch"] == 0
    assert job.run() == completed and len(job.sessions) == 3


@pytest.mark.parametrize("part", ["prefix", "continuation"])
def test_partial_resume_rejects_tampering_before_next_write(job, part):
    job.stop = 22
    with pytest.raises(InterruptedError):
        job.run()
    folder = job.output / "states/F2"
    progress = read(folder / "progress.json")
    if part == "prefix":
        publish_json(folder / "progress.json", dict(progress, prefix_sha256="0"*64))
    else:
        (folder / f"progress_{progress['slot']}.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="prefix|continuation"):
        job.run()
    assert not job.sessions[-1].writes


def test_completed_restart_and_decoder_check_their_artifacts_without_a_session(job):
    job.run()
    folder = job.output / "states/F1"
    (folder / "writer.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt artifact"):
        job.run()
    assert len(job.sessions) == 1
    (folder / "result.json").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed .*state"):
        pipeline._export(job.plan, job.output)


@pytest.mark.parametrize("override,expected", [(None, 8), (4, 4)])
def test_generate_inherits_live_parallelism_unless_overridden(job, monkeypatch, override, expected):
    job.run()
    q = dict(id="q", ids=[7], input_ids_sha256=hash_value([7]), prompt_sha256="a"*64, rendered_prompt_sha256="b"*64)
    job.plan.requests = lambda: [dict(state="F2", kind="chain", key="chain/F2", questions=[q])]
    job.plan.meta.update(max_generate=5, protocols={"chain": dict(max_new_tokens=4, stop_token_ids=[248046],
                                                                  stop_strings=[])})
    fork = job.options["fork"]
    fork.mkdir()
    publish_json(fork / "fork_manifest.json", {})
    monkeypatch.setattr(pipeline, "_check_model", lambda *args: {})

    def decoder(*, initial, initial_sha256, tp, **kwargs):
        assert tp == expected and sha(initial) == initial_sha256
        active = dict(snapshot_file_sha256=initial_sha256, snapshot_identity=read(initial))
        row = dict(text="ok", token_ids=[9], generated_tokens=1, prompt_tokens=1, completed=True,
                   stopped_on_eos=True, stop_token_id=248046, stop_string=None, truncated=False)
        return nullcontext(SimpleNamespace(active=active, generate=lambda *args, **kw: [row]))

    monkeypatch.setattr(engine, "SnapshotEngine", decoder)
    output = job.output.parent / "decoded"
    args = {} if override is None else dict(tp=override)
    records = pipeline.generate(job.plan, job.output, output, model=job.options["model"],
                                verification=None, fork=fork, **args)
    assert records["chain/F2"]["count"] == 1
    assert read(output / "job.json")["tp"] == expected
