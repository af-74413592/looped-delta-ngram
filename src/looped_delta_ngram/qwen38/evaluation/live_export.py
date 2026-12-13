"""Export a plan via one live vLLM TP group. The driver alone owns the journal."""
import json
import time

import torch

from ...evaluation import storage
from ...evaluation.drift import reference_stage
from ...evaluation.journal import Journal, hash_value, read, require, sha
from ..mean_slot.checkpoint import _content_sha256
from ..mean_slot.runtime import verified_model, load_tokenizer
from ..mean_slot.training import training_config
from .live_engine import open_live
from .measure import _check_result, measure
from .pipeline import output_lock
from .plan import FORMAT, tokenizer_binding


def _endpoint(checkpoint, calibration, model):
    """Check the four embedded training payloads even when the original shard files are offline."""
    run = checkpoint.parent
    require(checkpoint.name == "final.pt" and not checkpoint.is_symlink(), "expected the run's final.pt")
    checkpoint_sha = sha(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(saved["schema"] == "native_collective_training" and len(saved["rank_payloads"]) == 4
            and saved["payload_sha256"] == _content_sha256({k: v for k, v in saved.items() if k != "payload_sha256"}),
            "invalid collective checkpoint")
    config, step = training_config(saved["config"]), saved["completed_updates"]
    summary, latest = read(run / "summary.json"), read(run / "latest.json")
    ledger = saved["ledger"]
    require(config == saved["config"] == read(run / "config.json") and not config.get("expert_fallback")
            and config["arm"] == "R" and type(step) is int and step == config["planned_endpoint_updates"]
            and latest["completed_updates"] == summary["completed_updates"] == step
            and latest["checkpoint"] == f"step_{step:06d}.pt" and summary["evaluation_checkpoint"] == checkpoint.name
            and summary["checkpoint_policy"] == "fixed_endpoint" and summary["ledger"] == ledger
            and (run / "train.jsonl").stat().st_size == ledger["history_bytes"]
            and sha(run / "train.jsonl") == ledger["history_sha256"], "wrong R endpoint, config or training history")
    cal = read(calibration / "calibration.json")
    cal_sha = sha(calibration / "calibration.json")
    require(cal["status"] == "complete" and not cal.get("expert") and cal["source_split"] == "TRAIN"
            and cal["files"]["pool.pt"] == sha(calibration / "pool.pt"), "invalid two-bank calibration")
    for rank, payload in enumerate(saved["rank_payloads"]):
        manifest = payload["manifest"]
        runtime = manifest["runtime"]
        topology = manifest["local_training_session"]["execution_topology"]
        require(payload["payload_sha256"] == _content_sha256({k: v for k, v in payload.items() if k != "payload_sha256"})
                and payload["completed_updates"] == step and payload["boundary_state"] == ledger
                and manifest["training_config"] == config and manifest["checkpoint_policy"] == "fixed_endpoint"
                and (topology["global_rank"], topology["world_size"], topology["expert_parallel_size"]) == (rank, 4, 4)
                and runtime["calibration_manifest_sha256"] == cal_sha
                and manifest["online_policy"]["frequency_contract_sha256"] == cal["prior"]["sha256"],
                "rank, calibration or endpoint mismatch")
        for field in ("repo", "revision", "config_sha256", "index_sha256", "tokenizer_sha256",
                      "tokenizer_config_sha256"):
            require(runtime["model"][field] == cal["runtime"]["model"][field] == model[field],
                    "training backbone differs on " + field)
    return dict(checkpoint_sha256=checkpoint_sha, step=step, model=model, calibration_sha256=cal_sha,
                expert_fallback=False, backend="vllm")


def _resume(session, folder, binding, blocks):
    progress = folder / "progress.json"
    if not progress.exists():
        return 0
    record = read(progress)
    offset = record["written"]
    require(type(offset) is int and 0 < offset < len(blocks) and record["slot"] in (0, 1)
            and record["binding"] == binding and record["prefix_sha256"] == hash_value(blocks[:offset]),
            "wrong live write prefix")
    identity = dict(**binding, epoch=binding["start_epoch"] + offset, state_content_sha256=record["content_sha256"])
    session.restore(folder / f"progress_{record['slot']}.pt", record["sha256"], identity)
    return offset


def _write(session, folder, binding, blocks, interval):
    # Never overwrite the last valid continuation until its replacement and
    # digest have both been published. A partial state is not a decoder input.
    progress = folder / "progress.json"
    offset = _resume(session, folder, binding, blocks)
    slot = 1 - read(progress)["slot"] if offset else 0
    started = time.monotonic()
    for i in range(offset, len(blocks)):
        row = session.write(blocks[i])
        n = i + 1
        require(row["epoch"] == binding["start_epoch"] + n, "non-contiguous source writes")
        if n % interval == 0 or n == len(blocks):
            print(json.dumps(dict(state=binding["state"], written_blocks=n, total_blocks=len(blocks),
                                  resumed_at=offset, elapsed_seconds=time.monotonic() - started,
                                  native_rows=row["native_rows"], unigram_rows=row["unigram_rows"])), flush=True)
            if n < len(blocks):
                identity = dict(**binding, epoch=session.epoch, state_content_sha256=session.memory_sha256())
                digest = session.save(folder / f"progress_{slot}.pt", identity)
                storage.publish_json(progress, dict(binding=binding, written=n, slot=slot, sha256=digest,
                                     prefix_sha256=hash_value(blocks[:n]), content_sha256=identity["state_content_sha256"]))
                slot = 1 - slot
                (folder / f"progress_{slot}.pt").unlink(missing_ok=True)


def _stage(session, journal, item, blocks, prior, interval):
    name = item["name"]
    key = "states/" + name
    folder = journal.root / key
    folder.mkdir(exist_ok=True, parents=True)
    if item["reset"]:
        session.reset()
        prior = None
    binding = dict(job_sha256=journal.job, state=name, previous=prior, start_epoch=session.epoch,
                   source_sha256=item["source_sha256"])
    end = session.epoch + len(blocks)
    writer = folder / "writer.pt"
    if journal.done(key):
        record = read(folder / "result.json")
        digest = record["snapshot_identity"]["state_content_sha256"]
        identity = dict(**binding, epoch=end, state_content_sha256=digest)
        require(record["writer_identity"] == identity and record["writes"] == len(blocks),
                "wrong live continuation history")
        require(session.restore(writer, record["writer_file_sha256"], identity) == digest,
                "restored writer and snapshot differ")
    else:
        _write(session, folder, binding, blocks, interval)
        digest = session.memory_sha256()
        identity = dict(**binding, epoch=end, state_content_sha256=digest)
        writer_sha = session.save(writer, identity)
        snapshot_id = dict(job_sha256=journal.job, state=name, state_content_sha256=digest)
        snapshot_sha = session.export(folder / "snapshot.pt", snapshot_id)
        record = dict(writer_identity=identity, writer_file_sha256=writer_sha, snapshot_identity=snapshot_id,
                      snapshot_file_sha256=snapshot_sha, writes=len(blocks))
        journal.commit(key, record, files=["snapshot.pt", "writer.pt"])
    for leaf in ("progress.json", "progress_0.pt", "progress_1.pt"):
        (folder / leaf).unlink(missing_ok=True)
    return dict(receipt_sha256=sha(folder / "receipt.json"), result_sha256=sha(folder / "result.json"),
                state_content_sha256=digest, snapshot_file_sha256=record["snapshot_file_sha256"])


def execute_live(plan, output, source, options, interval):
    spec = plan.load("native")
    require(type(interval) is int and interval > 0, "invalid write checkpoint interval")
    require(set(spec["states"]) == set(plan.states), "unexpected source states")
    for item in plan.meta["states"]:
        name = item["name"]
        blocks = spec["states"][name]
        require(item["reset"] == (name == "F0" or name.startswith("conv-"))
                and len(blocks) == item["writes"] and hash_value(blocks) == item["source_sha256"]
                and (name != "F0" or not blocks), "unexpected source assignment or reset")
    identity = dict(format=FORMAT, phase="vllm", plan_sha256=plan.digest, source=source)
    with output_lock(output, plan.root, options["model"], options["fork"], options["calibration"],
                     options["checkpoint"].parent):
        journal = Journal(output, identity, storage)
        states = {}
        if journal.done("complete"):
            states = journal.get("complete")["states"]
            require(list(states) == plan.states, "incomplete live export")
            for name, state in states.items():
                key = "states/" + name
                require(journal.done(key) and sha(output / key / "receipt.json") == state["receipt_sha256"],
                        "changed live state: " + name)
                binding = dict(state_content_sha256=state["state_content_sha256"])
                for group, items in spec["nll"].get(name, {}).items():
                    _check_result(journal, "nll/" + group, dict(binding, state=name),
                                  [item["id"] for item in items])
                if name.startswith("F"):
                    stage = int(name[1:])
                    for group, data in spec["drift"].items():
                        expected = dict(binding, stage=stage, group=group,
                                        reference_stage=reference_stage(stage, data["learned"]))
                        _check_result(journal, f"drift/{name}/{group}", expected,
                                      [item["id"] for item in data["items"]])
        else:
            prior = None
            with open_live(output, **options) as session:
                for item in plan.meta["states"]:
                    name = item["name"]
                    entry = _stage(session, journal, item, spec["states"][name], prior, interval)
                    states[name] = entry
                    prior = entry["receipt_sha256"]
                    measure(session, spec, name, entry["state_content_sha256"], journal)
            journal.commit("complete", dict(states=states))
        return dict(job_sha256=journal.job, states=len(states), checkpoint_sha256=source["checkpoint_sha256"],
                    backend="vllm", tp=source["tp"])


def export_live(plan, output, *, model, verification, fork, calibration, checkpoint,
                tp=8, max_length=2048, gpu_memory_utilization=.73, save_every=500, sync="rows"):
    require(tp in (1, 2, 4, 8) and 0 < gpu_memory_utilization < 1
            and max_length >= max(132, plan.meta["max_native"]), "invalid TP or live engine limits")
    info = verified_model(model, verification)
    tokenizer = load_tokenizer(dict(model_path=model))
    require(tokenizer_binding(tokenizer, model) == plan.meta["tokenizer"], "wrong live tokenizer")
    source = _endpoint(checkpoint, calibration, info)
    source.update(tp=tp, sync=sync, max_length=max_length, gpu_memory_utilization=gpu_memory_utilization,
                  fork_sha256=sha(fork / "fork_manifest.json"))
    options = dict(model=model, fork=fork, calibration=calibration, checkpoint=checkpoint,
                   checkpoint_sha256=source["checkpoint_sha256"], tp=tp, max_length=max_length, sync=sync,
                   gpu_memory_utilization=gpu_memory_utilization)
    return execute_live(plan, output, source, options, save_every)
