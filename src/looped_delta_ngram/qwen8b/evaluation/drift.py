"""Prompt-end drift, teacher-forced reference NLL."""
import math

import torch

from ...evaluation.drift import drift, reference_stage, task_group
from . import probe_data
from .journal import guard, require


def _prompt(forward, item):
    if item["kind"] in probe_data.COUNTS:
        # Same raw, separate encodings as the fixed retention experiment.
        return list(forward.tokenizer.encode(item["question"], add_special_tokens=True))
    from looped_delta_ngram.common.text import question_prompt
    return forward.ids(question_prompt(forward.tokenizer, item["question"], arm="R"))


def capture(forward, state, items):
    observations = []
    for item in items:
        ids = _prompt(forward, item)
        targets = forward.ids(item["reference"])
        if not targets or len(ids) + len(targets) > 8192:
            raise ValueError("empty or overlength reference " + item["id"])
        obs = forward.probe(state, ids, targets, layers=True)
        data = dict(id=item["id"], nll_sum=obs["nll_sum"], target_tokens=len(targets),
                    prompt_tokens=len(ids), nll=obs["nll"])
        if obs["target_tokens"] != len(targets) or not math.isfinite(obs["nll"]):
            raise ValueError("invalid reference loss")
        for key in ("head", "layers", "logits"):
            data[key] = obs[key][0].clone()
        observations.append(data)
    return observations


def run_drift(chain, f, journal, tasks, probes, state_at, stages=range(8)):
    # Cache only the required references, on disk. General reference is F0;
    # each task's own Fi is the reference for subsequent retention measurements.
    groups = [(kind, 0, [p for p in probes if p["kind"] == kind]) for kind in probe_data.COUNTS]
    groups += [(t["task"], i, task_group(t)) for i, t in enumerate(tasks, 1)]
    results = []
    for stage in stages:
        state = state_at(stage)
        initial = chain.save(state)
        for name, learned, items in groups:
            if not items:
                continue
            key = f"drift/F{stage}/{name}"
            ref = f"drift/F{learned}/{name}"
            if not journal.done(key):
                now = capture(f, state, items)
                guard(chain, state, initial)
                files = []
                # Before a task is learned, use F0 as the comparison and label it explicitly.
                ref_stage = reference_stage(stage, learned)
                if stage in {0, learned}:
                    dst = journal.root / key / "reference.pt"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    journal.c._atomic_torch_save(now, dst)
                    files.append("reference.pt")
                if stage == ref_stage:
                    baseline = now
                else:
                    ref = f"drift/F{ref_stage}/{name}"
                    require(journal.done(ref), "missing reference")
                    baseline = torch.load(journal.root / ref / "reference.pt", weights_only=True, map_location="cpu")
                stats, rows = drift(now, baseline)
                journal.commit(key, dict(stage=stage, group=name, reference_stage=ref_stage,
                                         state_content_sha256=initial, metrics=stats, rows=rows), files=files)
                del now, baseline
            item = journal.get(key)
            require(item["state_content_sha256"] == initial, "drift state mismatch")
            results.append({k: v for k, v in item.items() if k != "rows"})
        del state
    return results
