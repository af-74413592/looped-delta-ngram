"""Read-only V10.3 endpoint inference using the experiment's native write/generate path."""
import hashlib
import json
from pathlib import Path
import sys

import torch

EXPERIMENT = Path("/data/codex-bucket-delta-v103-full-20261121")
SOURCE = EXPERIMENT / "source_b5d02dd5acc37aa1/src"
LIMIT = 256
CHECKPOINT_DIGEST = {
    "R": "29c3308ac9ed16522a23a662edcb96b87ec25b3a9ca0ebe493535e29e1f4e1ae",
    "X": "050a20a3a0ecdfe32534d03156702903879b1ac5d62961f2d74f83f975c7150f",
}
PREPARED_CONTRACT = {
    "R": "73ef9dd7523ffc5955ac93a2b30f18cfc98a5b7228bbb7a8404cc71af4a4e29a",
    "X": "915b43cbf0a8902dbb96987fc1584b45d498710f0921022eb96154f43f401337",
}
RUNNER_SHA256 = "589cd032815530ead77a27b4be53332b89235f83321c32c4161f05bf925b0da3"


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class NativeGeneration:
    def __init__(self, runner, receipt):
        self.runner = runner
        self.receipt = receipt
        self.world_sha = None
        self.state = None

    @torch.no_grad()
    def generate(self, world, question):
        runner = self.runner
        blocks = world["blocks"]
        query = question["question"]
        if not isinstance(blocks, list) or any(not isinstance(b, str) for b in blocks):
            raise ValueError("expected ordered source strings")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("expected a public question")
        identity = hashlib.sha256(json.dumps(world, sort_keys=True, ensure_ascii=False,
                                  separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if identity != self.world_sha:
            self.state = None
            runner.reset_write_metrics()
            self.state = runner.write_sources(blocks)
            self.world_sha = identity
        base = runner.backbone.base
        vocab = base.config.vocab_size
        winners = []

        def capture_argmax(module, inputs, logits):
            if logits.shape != (1, vocab):
                raise RuntimeError("native decode did not expose the complete vocabulary")
            winners.append(logits.argmax(dim=-1).detach())

        # Observe each pre-selection lm_head output in the native decoder. Read no
        # target, teacher-forced prefix, aliases or labels when constructing the input.
        with base.lm_head.register_forward_hook(capture_argmax):
            generation = runner.generate(self.state, query, max_new_tokens=LIMIT, use_cache=True)
        ids = generation["token_ids"]
        if not 1 <= len(ids) <= LIMIT or not winners or ids != torch.cat(winners).cpu().tolist():
            raise RuntimeError("generated tokens do not equal every native full-vocabulary argmax")
        eos = runner.backbone.eos
        completed = generation["stopped_on_eos"]
        if eos in ids[:-1] or completed != (ids[-1] == eos) or (not completed and len(ids) != LIMIT):
            raise RuntimeError("native decoder EOS/length termination contract failed")
        return {"text": generation["text"], "completed": completed, "n_generated": len(ids)}

    def close(self):
        if self.runner is not None:
            self.state = None
            backbone = self.runner.backbone
            backbone._boundary_handle.remove()
            backbone._attention_observer.close()
            self.runner = None


def load(arm):
    if arm not in CHECKPOINT_DIGEST:
        raise ValueError("unknown readout arm")
    sys.path.insert(0, str(SOURCE))
    from bucket_delta import runner as native
    from bucket_delta.checkpoint import load_checkpoint
    from bucket_delta.cli import _prepared
    from bucket_delta.training import build_runner, canonical_hash

    runner_file = SOURCE / "bucket_delta/runner.py"
    if Path(native.__file__).resolve() != runner_file or sha256(runner_file) != RUNNER_SHA256:
        raise RuntimeError("unexpected generation implementation")
    prepared = EXPERIMENT / "preflight_01" / f"prepared_formal_{arm}.json"
    config, schedule, contract = _prepared(prepared)
    del schedule
    if canonical_hash(contract) != PREPARED_CONTRACT[arm] or config["readout_arm"] != arm:
        raise RuntimeError("unexpected prepared endpoint or readout arm")
    checkpoint = EXPERIMENT / "runs" / f"{arm}_seed17" / "step-048322.pt"
    if sha256(checkpoint) != CHECKPOINT_DIGEST[arm]:
        raise RuntimeError("incorrect endpoint checkpoint file")
    runner = build_runner(config, restore_center=True)
    saved = load_checkpoint(checkpoint, runner.memory, expected_contract=contract, restore_rng=False)
    if saved["step"] != 48322 or saved["sha256"] != CHECKPOINT_DIGEST[arm] or runner.readout_arm != arm:
        raise RuntimeError("native checkpoint identity check failed")
    runner.memory.eval()
    runner.backbone.base.eval()
    return NativeGeneration(runner, {
        "model": "V10.3", "arm": arm, "step": 48322, "checkpoint": str(checkpoint),
        "checkpoint_sha256": saved["sha256"], "contract_sha256": PREPARED_CONTRACT[arm],
        "source": str(SOURCE), "runner_sha256": RUNNER_SHA256,
        "generation_mode": "greedy_search", "max_new_tokens": LIMIT,
        "verification": "each emitted token including EOS checked against native unmasked lm_head argmax",
        "vocab_size": runner.backbone.base.config.vocab_size, "device": str(runner.memory.device),
    })
