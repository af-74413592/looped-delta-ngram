"""One vLLM driver owns the trajectory. All TP workers execute each request together."""
from contextlib import contextmanager
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch

from ...evaluation.journal import read, require, sha
from ..mean_slot.distributed import DistributedTopology
from ..mean_slot.layout import PLELayout
from ..mean_slot.vllm_live import LIVE_PROTOCOL, frame_support_block
from ..mean_slot.vllm_ple import write_vllm_binding
from . import engine

_WORKER = "looped_delta_ngram.qwen38.evaluation.live_worker.EvaluationWorker"
_SLOT = "trajectory"


def collective(llm, tp, method, *args):
    """Check every rank, allowing only the explicit leader-only fields to differ."""
    deadline = time.monotonic() + 30
    while True:
        status = method == "live_status"
        rows = llm.collective_rpc("mean_slot_" + method, args=args, timeout=30 if status else 300)
        rows = sorted(rows, key=lambda row: row["rank"])
        require([r["rank"] for r in rows] == list(range(tp)), f"{method}: missing or duplicate TP rank")
        if not status or all(r["quiescent"] for r in rows):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("live workers failed to release the previous request")
        time.sleep(.05)
    first = dict(rows[0]) if method != "probe_finish" else {}
    if method == "live_finish":
        first.pop("hidden_sha256", None)
    require(all(row == dict(first, rank=i) for i, row in enumerate(rows[1:], 1)),
            f"{method}: TP ranks disagree")
    return rows[0]


@contextmanager
def live_engine(*, model, fork, calibration, checkpoint, work, tp, max_length,
                gpu_memory_utilization, slots, extension=None, checkpoint_sha256=None):
    """Verify the fork and calibration, initialize one live engine and always close it."""
    fork = Path(fork).resolve()
    prior = read(calibration / "calibration.json")["prior"]["contract"]
    pool = torch.load(calibration / "pool.pt", map_location="cpu", weights_only=True)
    layout = PLELayout(tuple(prior["head_offsets"]), tuple(prior["head_vocab_sizes"]))
    binding = write_vllm_binding(work / "live_binding.json", layout=layout, mode="live", slots=slots,
                                 prefix_ids=pool["contract"]["prefix_ids"], vocab_size=prior["vocab_size"])
    writer = dict(calibration_dir=str(calibration.resolve()), checkpoint_path=str(checkpoint.resolve()),
                  checkpoint_sha256=checkpoint_sha256 or sha(checkpoint))
    checked = engine._verify_fork(fork)
    with engine._environment(fork, binding):
        loader, sampling = engine._load_vllm(fork, checked)
        options = engine._engine_options(model.resolve(), tp, max_length, 1, gpu_memory_utilization, live=True)
        if extension:
            options["worker_extension_cls"] = extension
        llm = loader(**options)
        try:
            engine._check_config(llm.llm_engine.vllm_config, tp, max_length, 1, live=True)
            init = collective(llm, tp, "live_initialize", writer)
            require(init["tp_size"] == tp and init["binding_sha256"] == binding["binding_sha256"]
                    and init["protocol"] == LIVE_PROTOCOL and init["slots"] == sorted(slots)
                    and init["cache_dtype"] == "torch.float32" and init["quiescent"]
                    and tuple(init["prefix_ids"]) == tuple(pool["contract"]["prefix_ids"])
                    and (init["qsa_layer_count"], init["qsa_total_heads"]) == (12, 24),
                    "unexpected live worker binding, QSA geometry or precision")
            yield llm, sampling, init
        finally:
            llm.llm_engine.engine_core.shutdown()


class LiveSession:
    # The shared measurement code has one coordinator, regardless of the
    # number of workers behind llm.collective_rpc. No EP groups are created.
    rank, size, topology = 0, 1, DistributedTopology()

    def __init__(self, llm, sampling, init, max_length, sync="rows"):
        self.runtime = self
        self.llm = llm
        self.tp = init["tp_size"]
        self.prefix = init["prefix_ids"]
        self.max_length = max_length
        require(sync in ("rows", "full"), "unknown live synchronization mode")
        self.sync = sync
        self._ids = count()
        self.params = sampling(n=1, temperature=0., top_p=1., top_k=-1, seed=17, max_tokens=1,
                               ignore_eos=True, stop_token_ids=[], detokenize=False)
        self.reset()

    def _rpc(self, method, *args):
        return collective(self.llm, self.tp, method, *args)

    def reset(self):
        row = self._rpc("live_reset_slot", _SLOT)
        require(row["epoch"] == 0 and not row["native_rows"] and not row["unigram_rows"],
                "live reset did not clear the trajectory")
        self.epoch, self.digest = 0, row["content_sha256"]

    def memory_sha256(self):
        if self.digest is None:
            sealed = self._rpc("seal", _SLOT)
            require(sealed["epoch"] == self.epoch and sealed["slot"] == _SLOT
                    and sealed["content_sha256"], "wrong sealed snapshot")
            self.digest = sealed["content_sha256"]
        state = self._rpc("live_status")["slots"][_SLOT]
        require(state["epoch"] == self.epoch and state["writable"] and state["content_sha256"] == self.digest,
                "live trajectory changed outside a commit")
        return self.digest

    def _forward(self, ids, *, observation=None):
        kind = "support" if observation is None else "query"
        require(0 < len(ids) < self.max_length and engine._token_ids(ids, 248320), "invalid live input")
        name = f"{kind}-{next(self._ids)}"
        start = self._rpc("live_begin", _SLOT, kind, name, self.epoch, ids)
        if observation is not None:
            self._rpc("probe_begin", *observation)
        output, = self.llm.generate([{"prompt_token_ids": ids}], self.params, use_tqdm=False)
        require(output.finished and list(output.prompt_token_ids) == ids, "incorrect live prefill")
        self._rpc("live_status")
        done = self._rpc("live_finish")
        require(done["forward_calls"] == 1 and done["previous_identity"] == start["identity_sha256"]
                and (done["request_id"], done["kind"], done["slot"], done["epoch"])
                == (name, kind, _SLOT, self.epoch), "incomplete or reordered live forward")
        if observation is not None:
            from .live_probe import decode_probe
            observed = decode_probe(self._rpc("probe_finish"))
            if not observation[1]:
                token, = output.outputs[0].token_ids
                logits = observed["logits"][0]
                require(logits[token] == logits.max(), "probe logits disagree with greedy sample")
            return observed
        row = self._rpc("commit_rows" if self.sync == "rows" else "live_commit")
        require(row["slot"] == _SLOT and row["epoch"] == self.epoch + 1, "unexpected write epoch")
        self.epoch, self.digest = row["epoch"], row["content_sha256"]
        return row

    def write(self, block):
        frame = frame_support_block(block, prefix_ids=self.prefix)
        return self._forward(list(frame.input_ids))

    def probe(self, prompt, targets, *, layers):
        require(prompt and targets and engine._token_ids(targets, 248320), "invalid reference probe")
        # No target is visible to the prompt-only hooks. The final dummy
        # sample of either request is discarded and never written.
        out = self._forward(list(prompt), observation=(len(prompt), [])) if layers else {}
        out.update(self._forward(list(prompt) + list(targets[:-1]), observation=(len(prompt), list(targets))))
        return out

    def save(self, path, identity):
        row = self._rpc("save_continuation", _SLOT, str(path.resolve()), identity)
        require(row["epoch"] == self.epoch and row["content_sha256"] == self.digest,
                "saved writer differs from live memory")
        return row["sha256"]

    def restore(self, path, digest, identity):
        row = self._rpc("restore_continuation", _SLOT, str(path.resolve()), digest, identity)
        require(row["epoch"] == identity["epoch"] and row["sha256"] == digest, "wrong live continuation")
        self.epoch, self.digest = row["epoch"], row["content_sha256"]
        return self.memory_sha256()

    def export(self, path, identity):
        row = self._rpc("export_bound", _SLOT, str(path.resolve()), identity)
        require(row["epoch"] == self.epoch and row["content_sha256"] == self.digest,
                "frozen snapshot differs from live state")
        return row["sha256"]


@contextmanager
def open_live(output, *, sync="rows", **options):
    with TemporaryDirectory(dir=output) as work:
        with live_engine(work=Path(work), slots=(_SLOT,), extension=_WORKER, **options) as parts:
            yield LiveSession(*parts, options["max_length"], sync)
