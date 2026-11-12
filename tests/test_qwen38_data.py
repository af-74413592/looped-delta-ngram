import copy
from dataclasses import FrozenInstanceError, replace
import json
import random

import pytest

from looped_delta_ngram.train.qwen38.data import (
    FrozenTokenizedData, StreamRecipe, TokenizedQA, TokenizedRaw, TokenizedUpdateStream,
)
from looped_delta_ngram.train.qwen38.schedule import QueryBlock, WriteBlock


def dataset(qa_count=19, raw_count=3):
    return FrozenTokenizedData(
        tuple(TokenizedQA(f"q{i}", "same-world", ((i + 1,) * 129, (7,)), (2, 3), (4,) * (i % 3 + 1))
              for i in range(qa_count)),
        tuple(TokenizedRaw(f"article{i}", (20 + i,) * (513 + i * 100)) for i in range(raw_count)))


def recipe(*, seed=17, order="shuffle_each_epoch", exhaustion="cycle", prefix=64):
    return StreamRecipe(seed=seed, order=order, exhaustion=exhaustion, raw_prefix_tokens=prefix)


def test_four_independent_qa_updates_then_one_single_article_raw():
    stream = TokenizedUpdateStream(dataset(), recipe(order="fixed"))
    for update in range(5):
        before = stream.state_dict()
        plan = stream.peek()
        assert stream.peek() is plan and stream.state_dict() == before
        assert plan.kind == ("qa" if update < 4 else "raw")
        if update < 4:
            assert len(plan.trajectories) == 4
            assert len({t.id for t in plan.trajectories}) == 4
            assert {t.world_id for t in plan.trajectories} == {"same-world"}
            for lane, trajectory in enumerate(plan.trajectories):
                assert trajectory.id.endswith(f":q{4 * update + lane}")
                assert [len(op.token_ids) for op in trajectory.operations if isinstance(op, WriteBlock)] == [128, 1, 1]
        else:
            assert len(plan.trajectories) == 1
            assert plan.trajectories[0].world_id == "article0"
            assert plan.target_count == 1
            for operation in plan.trajectories[0].operations:
                tokens = operation.token_ids if isinstance(operation, WriteBlock) else operation.input_ids
                assert set(tokens) == {20}
            query = plan.trajectories[0].operations[-1]
            assert isinstance(query, QueryBlock) and len(query.input_ids) == 65
        assert stream.commit() == update + 1
        with pytest.raises(RuntimeError, match="peek"):
            stream.commit()


@pytest.mark.parametrize("boundary", [0, 1, 3, 4, 5, 6, 9, 10, 14, 20])
def test_restore_at_turns_epochs_and_pending_peek_is_exact(boundary):
    data, config = dataset(qa_count=7, raw_count=2), recipe()
    stream = TokenizedUpdateStream(data, config)
    for _ in range(boundary):
        stream.peek(); stream.commit()
    proposed = stream.peek()
    saved = json.loads(json.dumps(stream.state_dict()))
    restored = TokenizedUpdateStream.from_state_dict(data, config, saved)
    assert restored.completed_updates == boundary
    assert restored.peek() == proposed
    for _ in range(12):
        assert stream.peek() == restored.peek()
        stream.commit(); restored.commit()
        assert stream.state_dict() == restored.state_dict()


def test_cycling_tiny_pool_still_assigns_four_unique_owners():
    stream = TokenizedUpdateStream(dataset(1, 1), recipe(order="fixed"))
    plan = stream.peek()
    assert len({t.id for t in plan.trajectories}) == 4
    assert all(t.id.endswith(":q0") for t in plan.trajectories)
    stream.commit()
    assert stream.state_dict()["qa_cursor"] == {"records_consumed": 4, "epoch": 4, "offset": 0}


@pytest.mark.parametrize("qa_count,raw_count,completed,qa_used,raw_used", [
    (3, 2, 0, 0, 0), (19, 2, 5, 16, 1), (64, 1, 9, 32, 1),
])
def test_finite_exhaustion_keeps_recipe_order_and_never_emits_partial_qa(
        qa_count, raw_count, completed, qa_used, raw_used):
    data, config = dataset(qa_count, raw_count), recipe(order="fixed", exhaustion="stop")
    stream = TokenizedUpdateStream(data, config)
    for _ in range(completed):
        stream.peek(); stream.commit()
    saved = stream.state_dict()
    for candidate in (stream, TokenizedUpdateStream.from_state_dict(data, config, saved)):
        with pytest.raises(StopIteration):
            candidate.peek()
        assert candidate.completed_updates == completed
        assert candidate.state_dict()["qa_cursor"]["records_consumed"] == qa_used
        assert candidate.state_dict()["raw_cursor"]["records_consumed"] == raw_used
        with pytest.raises(RuntimeError, match="peek"):
            candidate.commit()


def test_raw_articles_never_merge_or_share_owner_across_cycles():
    stream = TokenizedUpdateStream(dataset(1, 3), recipe(order="fixed"))
    owners = set()
    raw_articles = []
    for _ in range(20):
        plan = stream.peek()
        for trajectory in plan.trajectories:
            assert trajectory.id not in owners
            owners.add(trajectory.id)
        if plan.kind == "raw":
            trajectory, = plan.trajectories
            article = len(raw_articles) % 3
            raw_articles.append(trajectory.world_id)
            assert trajectory.world_id == f"article{article}"
            assert plan.target_count == 1 + article * 100
            for operation in trajectory.operations:
                tokens = operation.token_ids if isinstance(operation, WriteBlock) else operation.input_ids
                assert set(tokens) == {20 + article}
        stream.commit()
    assert raw_articles == ["article0", "article1", "article2", "article0"]


def test_shuffle_is_seeded_without_global_random_and_epochs_are_explicit():
    import numpy as np
    import torch

    data = dataset()
    before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()
    a = TokenizedUpdateStream(data, recipe(seed=10))
    b = TokenizedUpdateStream(data, recipe(seed=11))
    assert a.peek() != b.peek()
    for _ in range(30):
        a.peek(); a.commit()
    assert random.getstate() == before
    numpy_after = np.random.get_state()
    assert numpy_after[0] == numpy_before[0]
    assert np.array_equal(numpy_after[1], numpy_before[1])
    assert numpy_after[2:] == numpy_before[2:]
    assert torch.equal(torch.get_rng_state(), torch_before)
    state = a.state_dict()
    assert state["qa_cursor"] == {"records_consumed": 96, "epoch": 5, "offset": 1}
    assert state["raw_cursor"] == {"records_consumed": 6, "epoch": 2, "offset": 0}


@pytest.mark.parametrize("field,value", [
    ("completed_updates", -1), ("completed_updates", True), ("completed_updates", 1),
    ("dataset_sha256", "0" * 64), ("recipe_sha256", "0" * 64),
    ("recipe", {}), ("qa_cursor", {}), ("raw_cursor", {"records_consumed": 0, "epoch": True, "offset": 0}),
    ("schema", "future"), ("extra", None),
])
def test_malformed_or_inconsistent_cursor_rejected(field, value):
    data, config = dataset(), recipe()
    state = TokenizedUpdateStream(data, config).state_dict()
    state[field] = value
    with pytest.raises(ValueError):
        TokenizedUpdateStream.from_state_dict(data, config, state)


def test_changed_data_recipe_and_cursor_recipe_content_cannot_restore():
    data, config = dataset(), recipe()
    state = TokenizedUpdateStream(data, config).state_dict()
    changed = FrozenTokenizedData((replace(data.qa[0], target_ids=(9,)), *data.qa[1:]), data.raw)
    for corpus, settings in ((changed, config), (data, recipe(seed=18)),
                             (data, recipe(exhaustion="stop")), (data, recipe(prefix=128))):
        with pytest.raises(ValueError, match="identity"):
            TokenizedUpdateStream.from_state_dict(corpus, settings, state)
    tampered = copy.deepcopy(state)
    tampered["recipe"]["qa_updates_per_raw"] = 5
    with pytest.raises(ValueError, match="content"):
        TokenizedUpdateStream.from_state_dict(data, config, tampered)


def test_record_freezing_hash_binding_and_readonly_stream_inputs():
    blocks, prompt, target = [[1, 2]], [3], [4]
    qa = TokenizedQA("q", "w", blocks, prompt, target)
    data = FrozenTokenizedData((qa,), (TokenizedRaw("r", (1,) * 513),))
    before = data.sha256
    blocks[0].append(9); prompt.append(9); target.append(9)
    assert qa.source_blocks == ((1, 2),) and qa.prompt_ids == (3,)
    assert data.sha256 == before
    with pytest.raises(FrozenInstanceError):
        qa.id = "changed"
    stream = TokenizedUpdateStream(data, recipe())
    with pytest.raises(AttributeError):
        stream.data = dataset()
    with pytest.raises(AttributeError):
        stream.completed_updates = 4
    saved = stream.state_dict()
    saved["recipe"]["seed"] = 123
    assert stream.recipe.seed == 17


@pytest.mark.parametrize("factory", [
    lambda: TokenizedQA("", "w", (), (1,), (2,)),
    lambda: TokenizedQA("q", "w", ((True,),), (1,), (2,)),
    lambda: TokenizedQA("q", "w", (), (), (2,)),
    lambda: TokenizedRaw("r", (1,) * 512),
    lambda: recipe(seed=True), lambda: recipe(prefix=0), lambda: recipe(order="random"),
    lambda: recipe(exhaustion="skip"),
])
def test_invalid_records_and_recipes_fail(factory):
    with pytest.raises(ValueError):
        factory()
