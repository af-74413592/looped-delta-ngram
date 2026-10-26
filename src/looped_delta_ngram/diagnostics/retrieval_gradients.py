"""Analytic retrieval examples using only final cross-entropy supervision.

This is an explanatory gradient probe, not a language-model benchmark. The
two-class output head is frozen. It never uses an auxiliary retrieval loss.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F


def final_ce(read: torch.Tensor) -> torch.Tensor:
    """Fixed output head [1, -1], with the first class as the target."""
    logits = torch.stack((read, -read)).reshape(1, 2)
    return F.cross_entropy(logits, torch.tensor([0]))


def probe_distribution(mode: str) -> dict:
    scores = torch.linspace(2.0, -2.0, 20, dtype=torch.float64, requires_grad=True)
    values = torch.cat((torch.linspace(-1.0, -1.7, 8), torch.linspace(1.0, 2.0, 12))).double()
    selected = torch.argsort(scores, descending=True, stable=True)[:8]
    if mode == "dense":
        weights = scores.softmax(0)
        read = (weights * values).sum()
        null_weight = torch.zeros((), dtype=scores.dtype)
    elif mode == "hard":
        selected_weights = scores[selected].softmax(0)
        weights = torch.zeros_like(scores).scatter(0, selected, selected_weights)
        read = (weights * values).sum()
        null_weight = torch.zeros((), dtype=scores.dtype)
    elif mode == "hard_with_null":
        normalized = torch.cat((scores[selected], scores.new_zeros(1))).softmax(0)
        weights = torch.zeros_like(scores).scatter(0, selected, normalized[:-1])
        read = (weights * values).sum()  # The null value is exactly zero.
        null_weight = normalized[-1]
    else:
        raise ValueError(mode)
    loss = final_ce(read)
    gradient = torch.autograd.grad(loss, scores)[0]
    outside = torch.ones(20, dtype=torch.bool)
    outside[selected] = False
    return {
        "mode": mode,
        "loss": loss.item(),
        "selected": selected.tolist(),
        "candidate_count_before_and_after": [20, 20],
        "score_gradient": gradient.tolist(),
        "selected_score_gradient_sum": gradient[selected].sum().item(),
        "unselected_gradient_absolute_sum": gradient[outside].abs().sum().item(),
        "real_weight_sum": weights.sum().item(),
        "null_weight": null_weight.item(),
    }


def rank_change_example() -> dict:
    scores = torch.tensor([10.0, 9.0, 8.9], dtype=torch.float64, requires_grad=True)
    values = torch.tensor([1.0, -1.0, 2.0], dtype=torch.float64)
    selected = torch.argsort(scores, descending=True, stable=True)[:2]
    loss = final_ce((scores[selected].softmax(0) * values[selected]).sum())
    gradient = torch.autograd.grad(loss, scores)[0]
    learning_rate = 4.0
    updated_scores = scores.detach() - learning_rate * gradient
    next_selected = torch.argsort(updated_scores, descending=True, stable=True)[:2]
    assert gradient[2] == 0
    assert next_selected.tolist() == [0, 2]
    return {
        "scores_before": scores.detach().tolist(),
        "selected_before": selected.tolist(),
        "loss": loss.item(),
        "score_gradient": gradient.tolist(),
        "learning_rate": learning_rate,
        "scores_after": updated_scores.tolist(),
        "selected_after": next_selected.tolist(),
        "meaning": "An unselected row can enter because a selected row falls below it.",
    }


def run() -> dict:
    hard = probe_distribution("hard")
    dense = probe_distribution("dense")
    null = probe_distribution("hard_with_null")
    assert abs(hard["selected_score_gradient_sum"]) < 1e-12
    assert hard["unselected_gradient_absolute_sum"] == 0
    assert dense["unselected_gradient_absolute_sum"] > 1e-8
    assert abs(null["selected_score_gradient_sum"]) > 1e-8
    assert null["unselected_gradient_absolute_sum"] == 0
    assert null["real_weight_sum"] < 1.0
    return {
        "torch_version": torch.__version__,
        "dtype": "float64",
        "supervision": "final CE through a fixed two-class linear output head",
        "hard_top8": hard,
        "all_candidate_softmax": dense,
        "hard_top8_plus_always_present_zero_null": null,
        "counterexample_to_permanent_exclusion": rank_change_example(),
        "scope": (
            "These are partial derivatives with respect to score coordinates. "
            "Shared Q/K parameters and changing queries can change every score, "
            "including unselected scores. No candidate is removed by this read. "
            "Dense warmup and a null value do not guarantee task learning, and "
            "neither can reconstruct information actually overwritten in storage."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args(argv)
    report = run()
    formatted = json.dumps(report, indent=2)
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(formatted + "\n", encoding="utf-8")
    print(formatted)


if __name__ == "__main__":
    main()
