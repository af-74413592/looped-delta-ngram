"""Prompt-end drift, teacher-forced reference NLL."""
import math

import torch

from . import probe_data
from .journal import guard, require


def _prompt(forward, item):
    if item["kind"] in probe_data.COUNTS:
        # Same raw, separate encodings as the fixed retention experiment.
        return list(forward.tokenizer.encode(item["question"], add_special_tokens=True))
    from looped_delta_ngram.common.text import question_prompt
    return forward.ids(question_prompt(forward.tokenizer, item["question"], arm="R"))


def task_group(task):
    # For per-task drift and teacher forcing, use the exact R-arm prompt of the chain.
    # Use its first registered reference; never select a target by model likelihood.
    return [dict(id=x["id"], kind="task", question=x["question"],
                 reference="Answer: " + x["references"][0]) for x in task["test"]]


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


def drift(current, reference):
    """Reference is F0 for general ability, Fi for the i-th learned task."""
    if not current or [x["id"] for x in current] != [x["id"] for x in reference]:
        raise ValueError("drift IDs differ or are empty")
    if len({x["id"] for x in current}) != len(current):
        raise ValueError("duplicate probe")
    n = len(current)
    rows = []
    norms = None
    errors = None
    for now, ref in zip(current, reference):
        if any(now[k] != ref[k] for k in ("target_tokens", "prompt_tokens")):
            raise ValueError("tokenization changed")
        a = torch.cat((ref["layers"], ref["head"][None])).double()
        b = torch.cat((now["layers"], now["head"][None])).double()
        if a.shape != b.shape or now["logits"].shape != ref["logits"].shape:
            raise ValueError("observation shape mismatch")
        e = (a-b).square().sum(-1)
        d = a.square().sum(-1)
        norms = d if norms is None else norms + d
        errors = e if errors is None else errors + e
        lp = ref["logits"].double().log_softmax(-1)
        lq = now["logits"].double().log_softmax(-1)
        kl = float((lp.exp() * (lp-lq)).sum())
        if not math.isfinite(kl) or kl < -1e-9:
            raise ValueError("invalid KL")
        rows.append(dict(id=now["id"], target_tokens=now["target_tokens"],
                         nll=now["nll"], reference_nll=ref["nll"],
                         nll_delta=now["nll"]-ref["nll"], kl_ref_to_current=max(kl, 0.0),
                         top1_flip=bool(lp.argmax() != lq.argmax()),
                         head_squared_difference=float(e[-1]), head_squared_reference=float(d[-1])))
    if not torch.isfinite(errors).all() or not torch.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("undefined relative RMS")
    values = (errors/norms).sqrt().tolist()
    tokens = sum(x["target_tokens"] for x in current)
    current_loss = sum(x["nll_sum"] for x in current)/tokens
    ref_loss = sum(x["nll_sum"] for x in reference)/tokens
    result = dict(n=n, target_tokens=tokens, token_nll=current_loss, reference_token_nll=ref_loss,
                  delta_token_nll=current_loss-ref_loss,
                  question_nll=sum(x["nll"] for x in current)/n,
                  reference_question_nll=sum(x["nll"] for x in reference)/n,
                  head_relative_rms=values[-1], decoder_relative_rms=values[:-1],
                  mean_kl_ref_to_current=sum(r["kl_ref_to_current"] for r in rows)/n,
                  top1_flip_rate=sum(r["top1_flip"] for r in rows)/n)
    return result, rows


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
                ref_stage = learned if stage >= learned else 0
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
