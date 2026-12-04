"""Numerical locks against immutable reference files supplied by the harness."""
import importlib.util
import itertools
import json
import os
from pathlib import Path
import sys

import pytest
import torch

from looped_delta_ngram.common import addressing, budget, scoring, text, warm_budget


def reference(name):
    manifest = os.environ.get("UNIFIED_REFERENCE_MANIFEST")
    if not manifest:
        pytest.skip("reference manifest not provided")
    path = json.loads(Path(manifest).read_bytes())[name]
    key = "frozen_common_" + name
    spec = importlib.util.spec_from_file_location(key, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("case", ["empty", "birth", "unbound", "binding", "prune", "plateau"])
def test_projection_masks_and_score_gradients_match_references(dtype, case):
    torch.manual_seed(17)
    count = {"empty": 0, "birth": 1, "unbound": 8, "binding": 64, "prune": 64, "plateau": 2}[case]
    z = torch.randn(count, dtype=dtype)
    p = torch.rand(count, dtype=dtype)*.9+.1
    bound = 0. if case == "prune" else 10.
    if case == "plateau":
        z = torch.tensor([0., 9.], dtype=dtype)
        p = torch.ones(2, dtype=dtype)
        bound = 1.
    weight = torch.randn(count, dtype=dtype)
    def evaluate(solver):
        scores = z.clone().requires_grad_()
        result = solver(scores, p, bound)
        grad, = torch.autograd.grad((result.m*weight).sum(), scores)
        return result, grad
    actual, actual_grad = evaluate(budget.solve_write_budget)
    for name in ("mean_budget", "bucket_budget"):
        expected, expected_grad = evaluate(reference(name).solve_write_budget)
        for field in ("m", "q", "T", "weighted_sum", "score_min", "shifted_scores"):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field), atol=1e-7, rtol=0)
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-7, rtol=0)
        assert torch.equal(actual.active, expected.active)
        assert torch.equal(actual.upper, expected.upper)


def test_warm_solver_history_and_gradients_are_unchanged():
    old = reference("warm_budget")
    torch.manual_seed(17)
    p = torch.rand(128)*.9+.1
    hint = None
    for _ in range(3):
        x = torch.randn(128, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        a = warm_budget.solve_budget(x, p, budget=10., warm_start_q=hint)
        b = old.solve_budget(y, p, budget=10., warm_start_q=hint)
        assert torch.equal(a.m, b.m) and torch.equal(a.q, b.q)
        ga, = torch.autograd.grad(a.m.square().sum(), x)
        gb, = torch.autograd.grad(b.m.square().sum(), y)
        assert torch.equal(ga, gb)
        hint = a.q.detach()


def test_normalization_hash_routes_and_source_formatting():
    old = reference("addressing")
    pieces = {0:"ĠALICE", 1:"▁ garden", 2:"Ġto", 3:"Kitchen", 4:"."}
    new_normalizer = addressing.TokenNormalizer(pieces=pieces)
    old_normalizer = old.TokenNormalizer(pieces=pieces)
    tokens = [0, 2, 1, 0, 2, 3, 4]
    assert new_normalizer(tokens) == old_normalizer(tokens)
    # Keep row hash and collision order independent of archive schema labels.
    for n in (1, 2, 3):
        key = new_normalizer(tokens[:n])
        a = addressing.ExactAddressing(new_normalizer, buckets=2)
        b = old.ExactAddressing(old_normalizer, buckets=2)
        assert a.hash_key(key) == b.hash_key(key)
    old_text = reference("text")
    for source in ["Alice went home.\nBob left.", "\tWord\r\n  Place", "", " \n\t"]:
        assert text.canonical_source_text(source) == old_text.canonical_source_text(source)


def test_scoring_matches_current_reference_for_parser_boundaries():
    old = reference("scoring")
    values = ["Answer: Paris", "Recall:  \nParis is recorded.\nAnswer: Paris", "Answer:  \n\nThe garden.",
              "Answer: wrong\nAnswer: Paris", "Answer: Paris\nextra", "", "The BFG", "Answer: 7."]
    for arm, output, completed, answer in itertools.product(("R", "X"), values, (True, False), ("Paris", "garden", "BFG", "7")):
        assert scoring.score_output(output, completed, answer, arm=arm) == old.score_output(output, completed, answer, arm=arm)
