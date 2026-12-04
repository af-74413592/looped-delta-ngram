"""Run the public fresh/resume loop on a CPU Qwen fixture with real QA and raw gradients."""
import hashlib
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_v8_clean
import train_v8_clean as cli
import v8_clean_runtime as runtime
from looped_delta_ngram.memory.v4 import KeyFrequency
from test_v5_curriculum_training import world
from test_v6_runtime import question, tiny_runner
from test_v7_raw_lm import episode


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def arguments(tmp_path, arm, out):
    protocol = tmp_path/"protocol.md"
    protocol.write_text("CPU fixture", encoding="utf-8")
    return ["--dataset", "worlds.jsonl", "--curriculum", "curriculum.json", "--schedule", "schedule.json",
            "--validation-plan", "val.json", "--protocol", str(protocol), "--inputs-manifest", "qa.json",
            "--joint-inputs-manifest", str(tmp_path/"joint.json"), "--out", str(out), "--arm", arm,
            "--model", "fixture", "--device", "cpu", "--checkpoint-every", "1"]


def setup_course(monkeypatch):
    q = question()
    source = world(0, blocks=["A red key.", "A blue key."], questions=[q])
    ref = {"world_id": source["id"], "question_id": q["id"]}
    qa = {"update_kind": "qa", "questions": [ref] * 4}
    episodes = {s: [episode([[70, 40, 71], [70, 40, 72]], identity=s, split=s, event=True)]
                for s in ("train", "val")}
    entries = [{**qa, "qa_step": 1}, {"update_kind": "raw_lm", "raw_ordinal": 1,
               "episode_ids": ["train"], "raw_loss_weight": 1., "questions": []}, {**qa, "qa_step": 2}]
    entries = [{**e, "step": i, "stage_index": 0, "stage": "fixture", "warmup": False}
               for i, e in enumerate(entries, 1)]
    schedule = {"entries": entries, "updates": len(entries)}
    joint = {"updates": 3, "joint_schedule_sha256": cli.training.canonical(schedule), "raw_manifest_sha256": "a"*64}
    frozen = {"joint_inputs": joint, "source_files": {}, "training_inputs_aggregate_sha256": "b"*64}
    val = {"split": "val", "items": [dict(ref, id="v1")], "plan_sha256": "c"*64}
    monkeypatch.setattr(cli, "load_inputs", lambda args: ([source], {"dataset_sha256": "d"*64},
                        schedule, val, episodes, frozen))
    monkeypatch.setattr(cli, "artifact_receipt", lambda args: {})

    def tiny(config):
        runner = tiny_runner(config["readout_arm"])
        runner.memory.frequencies = KeyFrequency(1, {})
        runtime.attach_v8_clean(runner)
        return runner, {"v8_clean": runtime.protocol_contract(),
                        "v8_clean_initialization": runner.memory.initialization_receipt}
    monkeypatch.setattr(runtime, "build_runner", tiny)

    def val_summary(runner, worlds, plan, directory, *, dataset_sha256, max_new_tokens, arm, runtime):
        assert all(param.grad is None for param in runner.writer.parameters())
        directory.mkdir(parents=True)
        evidence = directory / "outputs.jsonl"
        evidence.write_text("{}\n", encoding="utf-8")
        result = {"status": "complete", "split": "val", "full_plan": True, "readout_arm": arm,
            "runtime": runtime, "plan_sha256": plan["plan_sha256"], "lenient_macro": .5, "strict_macro": .25,
            "macro_selection_accuracy": .5, "macro_strict_accuracy": .25, "selection_metric": "lenient_macro",
            "writer_sha256": cli.training.tensor_hash(runner.writer.state_dict().items()),
            "outputs_file": evidence.name, "outputs_sha256": cli.training.file_sha(evidence)}
        cli.training.dump(directory/"summary.json", result)
        return result
    monkeypatch.setattr(eval_v8_clean, "evaluate_plan", val_summary)


@pytest.mark.parametrize("arm", ("R", "X"))
def test_clean_cli_fresh_checkpoint_resume_and_crash_tail_equal_uninterrupted(tmp_path, monkeypatch, arm):
    setup_course(monkeypatch)
    out, reference = tmp_path/"restarted", tmp_path/"uninterrupted"
    args = arguments(tmp_path, arm, out)
    cli.main(args + ["--prepare-only"])
    assert {p.name for p in out.glob("*.json")} == {"prepared.json"}
    cli.main(args + ["--stop-after-updates", "1"])
    prefix = (out/"train.jsonl").read_bytes()
    assert len(prefix.splitlines()) == 1
    # The process died during the next boundary, after writing working output.
    tail = b'{"step":2}\n{"partial":'
    with (out/"train.jsonl").open("ab") as handle:
        handle.write(tail)
    orphan = out/"validation"/"step_000002"
    orphan.mkdir(parents=True)
    (orphan/"partial").write_text("incomplete", encoding="utf-8")
    (out/"best.pt").write_bytes(b"uncommitted candidate")
    (out/"selection.json").write_text('{"best_step":2}', encoding="utf-8")
    cli.main(args + ["--resume", str(out/"step_000001.pt")])
    recovery, = (out/"recovery").iterdir()
    assert (recovery/"uncommitted-train.jsonl").read_bytes() == tail
    assert (recovery/"validation"/orphan.name/"partial").read_text() == "incomplete"
    assert (recovery/"best.pt").read_bytes() == b"uncommitted candidate"
    assert json.loads((recovery/"selection.json").read_text())["best_step"] == 2
    cli.main(arguments(tmp_path, arm, reference))
    resumed, direct = (cli._load_checkpoint(p/"final.pt") for p in (out, reference))
    assert resumed["writer_sha256"] == direct["writer_sha256"]
    assert resumed["optimizer"]["param_groups"] == direct["optimizer"]["param_groups"]
    for parameter, state in resumed["optimizer"]["state"].items():
        for key, value in state.items():
            assert torch.equal(value, direct["optimizer"]["state"][parameter][key])
    assert torch.equal(resumed["rng"]["torch"], direct["rng"]["torch"])
    assert resumed["ledger"]["by_task"] == direct["ledger"]["by_task"]
    assert resumed["ledger"]["by_task"]["raw_lm"]["target_tokens"] == 3
    assert resumed["ledger"]["by_task"]["qa"]["question_exposures"] == 8
    rows = list(cli.training.read_jsonl(out/"train.jsonl"))
    assert [row["update_kind"] for row in rows] == ["qa", "raw_lm", "qa"]
    assert all(row["readout_arm"] == arm and row["optimization_loss_sum"] == row["full_token_loss_sum"] for row in rows)
    assert cli._load_checkpoint(out/"best.pt")["writer_sha256"] == resumed["writer_sha256"]
    assert resumed["ledger"]["selection"]["best_score"] == .5
    assert (out/"train.jsonl").read_bytes().startswith(prefix)
    with pytest.raises(ValueError, match="older than"):
        cli.main(args + ["--resume", str(out/"step_000001.pt")])
    cli.main(args + ["--resume", str(out/"final.pt")])
    assert len(list(cli.training.read_jsonl(out/"train.jsonl"))) == 3
    # A syntactically valid change to the committed log must never be archived as a tail.
    log = out/"train.jsonl"
    changed = log.read_bytes().replace(b'"step": 1', b'"step":  1', 1)
    log.write_bytes(changed + b'{"pending":')
    with pytest.raises(ValueError, match="committed checkpoint prefix"):
        cli.main(args + ["--resume", str(out/"final.pt")])
    assert log.read_bytes() == changed + b'{"pending":'


def test_frozen_course_and_legacy_checkpoints_fail_closed(tmp_path):
    args = arguments(tmp_path, "R", tmp_path/"run")
    (tmp_path/"joint.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="frozen V7.5 joint manifest"):
        cli.main(args + ["--prepare-only"])
    with pytest.raises(SystemExit):
        cli.main(args + ["--seed", "3"])
    old = tmp_path/"old.pt"
    torch.save({"schema": "v7_curriculum_training_v1"}, old)
    with pytest.raises(ValueError, match="matching V8 clean"):
        cli._load_checkpoint(old)
    with pytest.raises(ValueError, match="lenient"):
        cli._selection_score({"selection_metric": "strict_macro"})


def test_indexed_worlds_require_exact_populations_and_per_record_identity(tmp_path):
    path = tmp_path / "worlds.jsonl"
    worlds = [{"id": key, "split": key} for key in ("train", "val")]
    lines = [json.dumps(world).encode() + b"\n" for world in worlds]
    path.write_bytes(b"".join(lines))
    index = {"schema": "bucket_delta_jsonl_index_v1", "file": path.name,
             "bytes": path.stat().st_size, "entries": {}}
    offset = 0
    for world, line in zip(worlds, lines):
        index["entries"][world["id"]] = {"offset": offset, "bytes": len(line),
            "sha256": hashlib.sha256(line).hexdigest(), "split": world["split"]}
        offset += len(line)
    qa = {"entries": [{"questions": [{"world_id": "train"}]}]}
    val = {"items": [{"world_id": "val"}]}
    assert cli._selected_worlds(path, index, qa, val) == worlds
    index["entries"]["val"]["split"] = "test"
    with pytest.raises(ValueError, match="populations"):
        cli._selected_worlds(path, index, qa, val)
    index["entries"]["val"]["split"] = "val"
    path.write_bytes(b"".join(lines).replace(b"train", b"TRAIN"))
    with pytest.raises(ValueError, match="bytes differ"):
        cli._selected_worlds(path, index, qa, val)
