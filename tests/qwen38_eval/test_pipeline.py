"""Exercise the public CPU plan, EP journal, grouped decoding and scoring together."""
from contextlib import nullcontext
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from looped_delta_ngram.evaluation import endpoints, storage
from looped_delta_ngram.evaluation.journal import hash_value, sha, read
from looped_delta_ngram.qwen38.evaluation import __main__ as cli, engine, export, pipeline, plan
from looped_delta_ngram.qwen38.mean_slot.distributed import DistributedTopology


@pytest.mark.parametrize("command", ("plan", "export", "generate", "grade"))
def test_help_without_model(command):
    with pytest.raises(SystemExit) as stop:
        cli.main([command, "--help"])
    assert stop.value.code == 0


def external(name):
    if name not in os.environ:
        pytest.skip(f"offline integration requires {name}")
    return os.environ[name]


class Session:
    rank, size = 0, 1
    runtime = SimpleNamespace(topology=DistributedTopology(expert_parallel_size=1))
    max_length = 2048

    def __init__(self, tok):
        self.tokenizer = tok
        self.trajectory = []
        self.writes = []
        self.calls = 0

    def memory_sha256(self):
        return hash_value(self.trajectory)

    def write(self, blocks, reset):
        if reset:
            self.trajectory = []
        self.trajectory.append(hash_value(blocks))
        self.writes.append((reset, len(blocks)))

    def save(self, path):
        storage.publish_json(path, self.trajectory)
        return sha(path)

    def restore(self, path, expected):
        assert sha(path) == expected
        self.trajectory = read(path)
        return self.memory_sha256()

    def export(self, path, identity):
        storage.publish_json(path, identity)
        return sha(path)

    def probe(self, ids, targets, layers):
        self.calls += 1
        n = len(targets)
        result = dict(prompt_tokens=len(ids), target_tokens=n, nll_sum=float(n), nll=1., token_nll=[1.]*n)
        if layers:
            result.update(head=torch.ones(1, 3), layers=torch.ones(1, 2, 12), logits=torch.tensor([[1., 2.]]))
        return result


class Replay:
    """Emit fixed format controls. No model is loaded and no benchmark scores are inferred."""
    def __init__(self, tok):
        self.tok = tok
        self.states = []
        self.served = 0
        self.fail_once = True

    def load(self, *, initial, initial_sha256, **kw):
        self.activate(initial, expected_sha256=initial_sha256)
        return nullcontext(self)

    def activate(self, path, *, expected_sha256):
        assert sha(path) == expected_sha256
        self.active = dict(snapshot_file_sha256=sha(path), snapshot_identity=read(path))
        state = self.active["snapshot_identity"]["state"]
        assert path.parent.name == state
        self.states.append(state)

    def generate(self, prompts, *, budget, stop_ids, stop_strings):
        assert stop_ids == [248044, 248046]
        if self.served and self.fail_once:
            self.fail_once = False
            raise InterruptedError("simulated worker exit")
        self.served += len(prompts)
        text = r"\boxed{0}" if budget == 1024 else ("    pass" if stop_strings else "Answer: unknown")
        tokens = self.tok.encode(text, add_special_tokens=False)
        return [dict(text=text, token_ids=tokens, completed=True, stopped_on_eos=True, truncated=False,
                     stop_token_id=248046, stop_string=None, prompt_tokens=len(ids), generated_tokens=len(tokens))
                for ids in prompts]


def test_math_gate_precedes_f0_commit_and_never_blocks_resume_or_f7(tmp_path, monkeypatch):
    base, decoded = tmp_path / "native", tmp_path / "decoded"
    native = SimpleNamespace(job="a"*64)
    source = dict(checkpoint_sha256="b"*64, step=1)
    states, jobs = {}, []
    protocols = {k: endpoints.protocol(k, [248044, 248046]) for k in ("math", "code")}
    for state in ("F0", "F7"):
        path = base / "states" / state / "snapshot.pt"
        path.parent.mkdir(parents=True)
        storage.publish_json(path, dict(job_sha256=native.job, state=state, state_content_sha256=hash_value(state)))
        states[state] = dict(snapshot_file_sha256=sha(path), state_content_sha256=hash_value(state))
        for kind, count in (("math", 10), ("code", 2)):
            items = [dict(id=str(i), ids=[i], input_ids_sha256=hash_value([i]),
                          prompt_sha256=hash_value(i), rendered_prompt_sha256=hash_value(i)) for i in range(count)]
            jobs.append(dict(key=f"answers/{state}/{kind}", state=state, kind=kind, questions=items))
    spec = SimpleNamespace(root=tmp_path / "plan", digest="c"*64, requests=lambda: jobs,
                           meta=dict(max_generate=1025, protocols=protocols))
    (tmp_path / "fork_manifest.json").write_text("{}")
    monkeypatch.setattr(pipeline, "_export", lambda *_: (native, source, states))
    monkeypatch.setattr(pipeline, "_check_model", lambda *_: {})
    replay = Replay(SimpleNamespace(encode=lambda *args, **kwargs: [17]))
    generate = replay.generate

    def simulated(*args, **kwargs):
        rows = generate(*args, **kwargs)
        if kwargs["budget"] == 1024 and (len(replay.states) == 1 or replay.states[-1] == "F7"):
            for row in rows:
                row["text"] = "No terminal answer."
        return rows

    monkeypatch.setattr(replay, "generate", simulated)
    monkeypatch.setattr(engine, "SnapshotEngine", replay.load)

    def run():
        return pipeline.generate(spec, base, decoded, model=tmp_path, verification=tmp_path, fork=tmp_path)

    first = decoded / "answers/F0/math/parts/00000"
    with pytest.raises(ValueError, match="pilot"):
        run()
    assert replay.served == 8
    assert not (first / "result.json").exists() and not (first / "receipt.json").exists()

    # A fresh process can regenerate the rejected pilot. Simulate a crash just after it commits.
    replay.served = 0
    with pytest.raises(InterruptedError):
        run()
    receipt = first / "receipt.json"
    digest = sha(receipt)
    assert replay.served == 8
    monkeypatch.setattr(endpoints, "check_pilot", lambda _: pytest.fail("unexpected pilot gate"))
    resumed = run()
    assert len(resumed) == 4 and run() == resumed
    assert replay.served == 24 and sha(receipt) == digest
    _, _, answers = pipeline.verified_results(spec, base, decoded, ["math", "code"])
    for state in states:
        assert len(answers[f"answers/{state}/code"]) == 2
        diagnostic = endpoints.pilot_diagnostics(answers[f"answers/{state}/math"][:8])
        assert diagnostic["passed"] is (state == "F0")


def test_full_offline_plan_resume_and_scores(tmp_path, monkeypatch):
    from looped_delta_ngram.qwen38.mean_slot.runtime import load_tokenizer
    tok_dir = external("QWEN38_TOKENIZER")
    base, native, decoded, out = [str(tmp_path / name) for name in ("plan", "native", "decoded", "scores")]
    cli.main(["plan", "--tokenizer", tok_dir, "--out", base, "--inputs", external("CHAIN_INPUTS"),
              "--data", external("QWEN8B_DATA"), "--locomo", external("LOCOMO_DATA")])
    spec = plan.Plan(Path(base))
    jobs = spec.requests()
    assert len(jobs) == 42 and sum(len(j["questions"]) for j in jobs) == 12550
    assert spec.meta["max_generate"] == 1446 and spec.meta["max_native"] == 946
    assert sum(i["writes"] for i in spec.meta["states"]) == 35000 + 1669
    assert all(set(q) == {"id", "ids", "prompt_sha256", "rendered_prompt_sha256", "input_ids_sha256"}
               for j in jobs for q in j["questions"])
    assert all(j["state"] == "F0" for j in jobs if j["key"].startswith("locomo/empty/"))
    assert len([j for j in jobs if j["key"].startswith("locomo/donor/")]) == 10
    tok = load_tokenizer(dict(model_path=tok_dir))
    session = Session(tok)
    source = dict(step=123, model=spec.meta["tokenizer"], checkpoint_sha256="a"*64, expert_fallback=False)
    monkeypatch.setattr(export, "open_runtime", lambda *_: nullcontext((session, source)))
    cmd = ["export", "--plan", base, "--run", "unused", "--out", native]
    cli.main(cmd)
    assert session.calls == 5120 + 4620
    assert session.writes[:8] == [(True, 0)] + [(False, 5000)]*7
    assert len(session.writes) == 18 and all(reset for reset, _ in session.writes[8:])
    cli.main(cmd)
    assert session.calls == 5120 + 4620 and len(session.writes) == 18

    replay = Replay(tok)
    monkeypatch.setattr(engine, "SnapshotEngine", replay.load)
    monkeypatch.setattr(pipeline, "_check_model", lambda *_: source["model"])
    (tmp_path / "fork_manifest.json").write_text("{}")
    cmd = ["generate", "--model", tok_dir, "--verification", "unused", "--fork", str(tmp_path),
           "--plan", base, "--export", native, "--out", decoded, "--batch-size", "64"]
    with pytest.raises(InterruptedError, match="worker exit"):
        cli.main(cmd)
    assert replay.served == 8  # First group is the fixed MATH pilot.
    cli.main(cmd)
    assert replay.served == 12550 and replay.states == ["F0"] + spec.states
    cli.main(cmd)
    assert replay.served == 12550 and len(replay.states) == 19
    with pytest.raises(ValueError, match="cannot resume"):
        cli.main(cmd[:-1] + ["8"])
    cli.main(["grade", "--plan", base, "--export", native, "--generations", decoded, "--out", out,
              "--suite", "chain", "locomo", "drift"])
    report = read(Path(out) / "summary.json")
    assert set(report["results"]) == {"chain", "locomo", "drift"}
    assert len(report["results"]["drift"]) == 72
    assert len(read(Path(out) / "locomo/paired.json")) == 5958
    _, _, answers = pipeline.verified_results(spec, Path(native), Path(decoded), ["math", "code"])
    assert [len(answers[f"answers/F7/{k}"]) for k in ("math", "code")] == [128, 64]
    path = Path(decoded) / "answers/F7/math/parts/00000/result.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="corrupt artifact"):
        pipeline.verified_results(spec, Path(native), Path(decoded), ["math"])
    (Path(base) / "requests.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="changed plan file"):
        spec.requests()
