"""Prompt-end drift relative to the initial or the just-learned state."""
import math

def reference_stage(stage, learned):
    return learned if stage >= learned else 0


def task_group(task):
    # For per-task drift and teacher forcing, use the exact R-arm prompt of the chain.
    # Use its first registered reference; never select a target by model likelihood.
    return [dict(id=x["id"], kind="task", question=x["question"],
                 reference="Answer: " + x["references"][0]) for x in task["test"]]


def drift(current, reference):
    """Reference is F0 for general ability, Fi for the i-th learned task."""
    import torch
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
        if any(now[k].shape != ref[k].shape for k in ("layers", "head", "logits")):
            raise ValueError("observation shape mismatch")
        # The 3.8 residual carries four streams. Its head input has already
        # collapsed them. Reduce each observation before joining the norms.
        a, b = ref["layers"].double(), now["layers"].double()
        h, g = ref["head"].double(), now["head"].double()
        e = torch.cat(((a-b).square().sum(-1), (h-g).square().sum().reshape(1)))
        d = torch.cat((a.square().sum(-1), h.square().sum().reshape(1)))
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
