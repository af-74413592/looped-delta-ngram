"""Native EP4 phase. Finish all writes and reference probes before launching vLLM."""
from contextlib import ExitStack

from ...evaluation import storage
from ...evaluation.journal import Journal, hash_value, read, require, sha
from ..mean_slot import evaluation as ev
from .measure import measure
from .native import open_runtime
from .pipeline import output_lock
from .plan import FORMAT


def _admit(session, source, plan, spec):
    token = plan.meta["tokenizer"]
    require(not source["expert_fallback"], "fixed snapshots require plain Mean-Slot")
    require(hash_value(session.tokenizer.chat_template) == token["chat_template_sha256"]
            and session.tokenizer.eos_token_id == 248046
            and all(source["model"][k] == token[k] for k in ("tokenizer_sha256", "tokenizer_config_sha256")),
            "native tokenizer or template differs from plan")
    require(session.max_length >= plan.meta["max_native"], "native context too short for reference probes")
    for item in plan.meta["states"]:
        name = item["name"]
        blocks = spec["states"][name]
        require(len(blocks) == item["writes"] and hash_value(blocks) == item["source_sha256"]
                and item["reset"] == (name == "F0" or name.startswith("conv-")), "wrong source or reset")
    return dict(format=FORMAT, phase="native", plan_sha256=plan.digest, source=source)


def _state(session, journal, folder, job_digest, item, blocks, prior):
    """Keep the continuation (unmasked writer state) separate from the decoder snapshot."""
    state = item["name"]
    key = f"states/{state}"
    root = folder / key
    previous = None if item["reset"] else prior
    runtime = session.runtime

    def reuse():
        if not journal.done(key):
            root.mkdir(exist_ok=True, parents=True)
            return None
        meta = journal.get(key)
        require(meta["previous"] == previous and meta["source_sha256"] == item["source_sha256"],
                "native continuation history mismatch")
        return meta

    record = ev.root_result(runtime, reuse)
    if record is None:
        session.write(blocks, reset=item["reset"])
        digest = ev.collective_preflight(runtime, session.memory_sha256)
        identity = dict(job_sha256=job_digest, state=state, state_content_sha256=digest)
        continuation = session.save(root / "native.pt")
        snapshot = session.export(root / "snapshot.pt", identity)
        record = dict(previous=previous, source_sha256=item["source_sha256"], writes=len(blocks),
                      native_file_sha256=continuation, snapshot_identity=identity, snapshot_file_sha256=snapshot)
        ev.root_result(runtime, lambda: journal.commit(key, record, files=["snapshot.pt", "native.pt"]))
    else:
        digest = session.restore(root / "native.pt", record["native_file_sha256"])
        require(record["snapshot_identity"] == dict(job_sha256=job_digest, state=state, state_content_sha256=digest),
                "restored memory does not match the snapshot")
    return ev.root_result(runtime, lambda: dict(receipt_sha256=sha(root / "receipt.json"),
        result_sha256=sha(root / "result.json"), state_content_sha256=digest,
        snapshot_file_sha256=record["snapshot_file_sha256"]))


def execute(session, source, plan, output):
    """All ranks enter the same ordered writes. Only the group leader publishes files."""
    spec = plan.load("native")
    runtime = session.runtime
    identity = ev.collective_preflight(runtime, lambda: _admit(session, source, plan, spec))
    with ExitStack() as stack:
        journal = None

        def start():
            nonlocal journal
            stack.enter_context(output_lock(output, plan.root))
            journal = Journal(output, identity, storage)
            return journal.job

        job_digest = ev.root_result(runtime, start)
        states = {}
        prior = None
        for item in plan.meta["states"]:
            name = item["name"]
            entry = _state(session, journal, output, job_digest, item, spec["states"][name], prior)
            states[name] = entry
            prior = entry["receipt_sha256"]
            measure(session, spec, name, entry["state_content_sha256"], journal)

        def finish():
            if not journal.done("complete"):
                journal.commit("complete", dict(states=states))
            require(journal.get("complete") == dict(states=states), "changed completed export")
            return dict(job_sha256=job_digest, states=len(states), checkpoint_sha256=source["checkpoint_sha256"])

        return ev.root_result(runtime, finish)


def export_plan(plan, output, *, config, run, checkpoint):
    with open_runtime(config, run, checkpoint) as (session, source):
        report = execute(session, source, plan, output)
        return report if session.rank == 0 else None
