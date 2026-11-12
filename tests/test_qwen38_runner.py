"""Completed-update resume through actual writer/EMA/budget components on CPU."""
import copy
from dataclasses import asdict
import random

import numpy as np
import pytest
import torch

from looped_delta_ngram.train.qwen38.data import (
    FrozenTokenizedData, StreamRecipe, TokenizedQA, TokenizedRaw, TokenizedUpdateStream,
)
from looped_delta_ngram.train.qwen38.runner import TrainingSession
from looped_delta_ngram.train.qwen38.schedule import QueryResult
from test_qwen38_writer_training import ComponentBackend, ComponentModel


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def dataset(n=7):
    return FrozenTokenizedData(
        qa=tuple(TokenizedQA(id=f"qa-{i}", world_id="same-world", source_blocks=((1, 2, 3), (2, 4)),
                            prompt_ids=(1, 2), target_ids=(i % 6 + 1,) * (i % 3 + 1)) for i in range(n)),
        raw=(TokenizedRaw(id="article-a", token_ids=(1, 2, 3, 4) * 132),
             TokenizedRaw(id="article-b", token_ids=(1, 2, 3, 4) * 275)))


def seed():
    random.seed(91)
    np.random.seed(92)
    torch.manual_seed(93)


class RandomBackend(ComponentBackend):
    def source_batch(self, inputs):
        encoded = super().source_batch(inputs)
        offset = .001 * (random.random() + float(np.random.random()))
        return tuple((ids, hidden + offset, observation) for ids, hidden, observation in encoded)


def session(mode="streaming", *, data=None, exhaustion="cycle", model=None, manifest=None):
    data = data or dataset()
    model = model or ComponentModel()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.001)
    stream = TokenizedUpdateStream(data, StreamRecipe(seed=27, order="shuffle_each_epoch",
                                                    exhaustion=exhaustion, raw_prefix_tokens=128))
    return TrainingSession(model, optimizer, stream,
        backend_factory=lambda bridge: RandomBackend(model, bridge=bridge),
        manifest=manifest or {"model": "component-fixture", "precision": "fp32", "recipe": "explicit-test"},
        backward_mode=mode, query_batch_size=1, clip_norm=.2, include_cuda_rng=False)


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal_tree(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal_tree(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("mode", ["direct", "adjoint", "streaming"])
def test_resume_at_qa_raw_boundary_matches_uninterrupted_writer_updates(tmp_path, mode):
    seed()
    uninterrupted = session(mode)
    expected = [asdict(uninterrupted.step()) for _ in range(6)]
    expected_model = copy.deepcopy(uninterrupted.module.state_dict())
    expected_optimizer = copy.deepcopy(uninterrupted.optimizer.state_dict())
    expected_next_rng = (random.random(), float(np.random.random()), torch.rand(3))

    seed()
    first = session(mode)
    observed = [asdict(first.step()) for _ in range(4)]
    assert first.stream.peek().kind == "raw"
    path = first.save(tmp_path / "update4.pt")
    assert first.completed_updates == 4
    # Construction and unrelated activity may consume all three RNG streams.
    random.random()
    np.random.random()
    resumed = session(mode)
    resumed.restore(path)
    assert resumed.completed_updates == 4
    assert resumed.stream.peek().kind == "raw"
    observed.extend(asdict(resumed.step()) for _ in range(2))
    assert observed == expected
    equal_tree(resumed.module.state_dict(), expected_model)
    equal_tree(resumed.optimizer.state_dict(), expected_optimizer)
    assert random.random() == expected_next_rng[0]
    assert float(np.random.random()) == expected_next_rng[1]
    assert torch.equal(torch.rand(3), expected_next_rng[2])
    assert all(p.grad is None for p in resumed.module.parameters())
    assert all(not isinstance(value, torch.Tensor) for row in observed for value in row.values())


def test_failure_cannot_advance_or_publish_boundary_and_restore_recovers(tmp_path):
    seed()
    run = session()
    path = run.save(tmp_path / "initial.pt")

    class Broken(RandomBackend):
        def query_batch(self, inputs):
            torch.rand(9)
            random.random()
            raise RuntimeError("injected native failure")

    run.backend_factory = lambda bridge: Broken(run.module, bridge=bridge)
    with pytest.raises(RuntimeError, match="injected native"):
        run.step()
    assert run.completed_updates == 0 and run.boundary.failed and not run.boundary.busy
    with pytest.raises((RuntimeError, ValueError), match="fail|boundary"):
        run.save(tmp_path / "invalid.pt")
    with pytest.raises(RuntimeError, match="failed"):
        run.step()
    assert not (tmp_path / "invalid.pt").exists()
    run.backend_factory = lambda bridge: RandomBackend(run.module, bridge=bridge)
    run.restore(path)
    actual = asdict(run.step())
    seed()
    expected = asdict(session().step())
    assert actual == expected


def test_busy_boundary_rejects_checkpoint_reentry_and_restore(tmp_path):
    seed()
    run = session("direct")
    path = run.save(tmp_path / "initial.pt")
    calls = []

    class Busy(RandomBackend):
        def source_batch(self, inputs):
            assert run.boundary.busy
            with pytest.raises((RuntimeError, ValueError), match="busy|boundary"):
                run.save(tmp_path / "during.pt")
            with pytest.raises(RuntimeError, match="busy"):
                run.step()
            with pytest.raises(RuntimeError, match="running"):
                run.restore(path)
            calls.append(1)
            return super().source_batch(inputs)

    run.backend_factory = lambda bridge: Busy(run.module, bridge=bridge)
    run.step()
    assert calls and run.completed_updates == 1 and not (tmp_path / "during.pt").exists()


def test_exhaustion_is_clean_and_zero_gradient_update_advances_without_adam(tmp_path):
    seed()
    run = session("direct", data=dataset(4), exhaustion="stop")

    class ZeroBackend(RandomBackend):
        def query_batch(self, inputs):
            zero = next(p for p in self.model.parameters() if p.requires_grad).sum() * 0
            return tuple(QueryResult(zero, item.block.target_count) for item in inputs)

    run.backend_factory = lambda bridge: ZeroBackend(run.module, bridge=bridge)
    summary = run.step()
    assert summary.completed_updates == 1 and not summary.optimizer_step_applied
    assert run.optimizer.state_dict()["state"] == {}
    with pytest.raises(StopIteration):
        run.step()
    assert not run.boundary.failed
    assert run.save(tmp_path / "exhausted.pt").exists()


def test_manifest_is_frozen_and_changed_recipe_rejects_restore(tmp_path):
    seed()
    manifest = {"model": "fixture", "recipe": {"cap": 1}}
    run = session(manifest=manifest)
    manifest["recipe"]["cap"] = 2
    exposed = run.manifest
    exposed["recipe"]["cap"] = 3
    assert run.manifest["recipe"]["cap"] == 1
    path = run.save(tmp_path / "frozen.pt")
    other = session(manifest={"model": "fixture", "recipe": {"cap": 9}})
    original = copy.deepcopy(other.module.state_dict())
    with pytest.raises(ValueError, match="manifest|identity"):
        other.restore(path)
    equal_tree(other.module.state_dict(), original)
    assert other.completed_updates == 0
