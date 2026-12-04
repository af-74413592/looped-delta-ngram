"""Checkpoint VAL and the following update share the live training model."""
import json
import os
import random

import torch

from bucket_delta import evaluation, training
from bucket_delta.cli import main
from bucket_delta.runner import MemoryRunner
from test_cli import dump, local_run, prepare


def test_real_generation_between_updates_stays_in_training_process(local_run, monkeypatch):
    config = json.loads(local_run["config"].read_text())
    config["training"].update(steps=2, checkpoint_every=1)
    dump(local_run["config"], config)
    record = json.loads(local_run["train"].read_text())
    with local_run["train"].open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({**record, "id": "train-b"}) + "\n")
    val = json.loads(local_run["val"].read_text())
    val["question"]["kind"] = "memory"
    val["stratum"] = "tiny/memory"
    dump(local_run["val"], val)
    plan = local_run["root"] / "plan.json"
    dump(plan, {"items": [{"id": val["id"], "stratum": val["stratum"]}], "strata": [val["stratum"]]})
    prepare(local_run)
    output = local_run["root"] / "train-interleaved"
    builds, events, rng_states = [], [], []
    real_build, real_update = training.build_runner, training.train_update
    real_prepare, real_generate = evaluation._prepare, MemoryRunner.generate

    def observe(phase, step, runner):
        events.append({"phase": phase, "step": step, "pid": os.getpid(), "runner": id(runner),
            "backbone": id(runner.backbone), "base_model": id(runner.backbone.base),
            "memory_training": runner.memory.training, "grad_enabled": torch.is_grad_enabled()})
        assert not runner.backbone.base.training

    def assert_rng_restored():
        py, cpu = rng_states[-1]
        assert random.getstate() == py
        assert torch.equal(torch.random.get_rng_state(), cpu)

    def build(*args, **kwargs):
        runner = real_build(*args, **kwargs)
        builds.append(runner)
        return runner

    def update(runner, optimizer, record, **kwargs):
        step = len(rng_states) + 1
        observe("train_update", step, runner)
        assert runner.memory.training and torch.is_grad_enabled()
        if step == 2:
            assert_rng_restored()
            assert (output / "validation" / "step_000001" / "summary.json").is_file()
            assert any(int(state["step"]) == 1 for state in optimizer.state.values())
        return real_update(runner, optimizer, record, **kwargs)

    def prepare_inside_evaluate(runner, records, **kwargs):
        # _prepare runs inside the real evaluate_records no_grad decorator.
        step = len(rng_states) + 1
        observe("evaluate_records", step, runner)
        assert not runner.memory.training and not torch.is_grad_enabled()
        assert (output / f"step-{step:06d}.pt").is_file()
        assert all(p.grad is None for p in runner.memory.parameters())
        rng_states.append((random.getstate(), torch.random.get_rng_state()))
        random.random()
        torch.rand(1)
        return real_prepare(runner, records, **kwargs)

    def generate(runner, *args, **kwargs):
        observe("generate", len(rng_states), runner)
        assert not runner.memory.training and not torch.is_grad_enabled()
        assert kwargs["max_new_tokens"] == 256
        return real_generate(runner, *args, **kwargs)

    monkeypatch.setattr(training, "build_runner", build)
    monkeypatch.setattr(training, "train_update", update)
    monkeypatch.setattr(evaluation, "_prepare", prepare_inside_evaluate)
    monkeypatch.setattr(MemoryRunner, "generate", generate)
    main(["train", "--prepared", str(local_run["prepared"]), "--output", str(output),
          "--validation-data", str(local_run["val"]), "--validation-plan", str(plan)])
    assert len(builds) == 1
    assert [(r["step"], r["phase"]) for r in events] == [
        (i, phase) for i in (1, 2) for phase in ("train_update", "evaluate_records", "generate")]
    for name in ("pid", "runner", "backbone", "base_model"):
        assert len({r[name] for r in events}) == 1
    assert_rng_restored()
    assert builds[0].memory.training
    generated_tokens = []
    for step in (1, 2):
        result = output / "validation" / f"step_{step:06d}"
        summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
        prediction = json.loads((result / "predictions.jsonl").read_text(encoding="utf-8"))
        assert summary["generation_count"] == summary["questions"] == 1
        assert summary["checkpoint_step"] == step
        assert prediction["generation"] is not None and prediction["id"] == val["id"]
        generated_tokens.append(len(prediction["generation"]["token_ids"]))
    assert all(0 < count <= 256 for count in generated_tokens)
    dump(local_run["root"] / "resident_validation_trace.json", {
        "device": "cpu", "build_runner_calls": len(builds), "max_new_tokens": 256,
        "generated_tokens": generated_tokens, "events": events,
        "python_torch_rng_restored": True, "optimizer_continued": True})
