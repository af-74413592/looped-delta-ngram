"""Whole-turn commit, rollback, isolation and CPU retention on real tiny writers."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import is_dataclass
from threading import Barrier

import pytest
import torch

from looped_delta_ngram.qwen8b.webui import service as service_module, stream
from looped_delta_ngram.qwen8b.webui.service import MemoryService


def tensors(obj):
    if is_dataclass(obj):
        yield from tensors(vars(obj))
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from tensors(value)
    elif isinstance(obj, (tuple, list)):
        for value in obj:
            yield from tensors(value)
    elif torch.is_tensor(obj):
        yield obj


@pytest.fixture
def service(chain):
    return MemoryService({chain.method: chain})


@pytest.mark.parametrize("policy", ["off", "user_only", "user_and_assistant"])
def test_turn_and_subsequent_recall(chain, service, policy, monkeypatch):
    empty = service.new(chain.method)
    text, answer = "Kira lives in Paris.", "Answer: France"
    reply = iter([*map(ord, answer), 2])
    monkeypatch.setattr(stream, "_sample", lambda *_: next(reply))
    events = list(service.turn(empty, text, mode="free_chat", policy=policy, max_new_tokens=20))
    assert all(s is None for _, s in events[:-1])
    event, result = events[-1]
    assert not empty.history and not empty.rows and event.prompt_hits == 0
    assert event.text == answer and result.history[-1]["content"] == answer
    expected = chain.empty()
    if policy != "off":
        expected = chain.write(expected, text)
    if policy == "user_and_assistant":
        expected = chain.write(expected, answer)
    assert result.blocks == ("off", "user_only", "user_and_assistant").index(policy)
    cleared = result.clear_chat()
    assert not cleared.history and chain.save(cleared.memory) == chain.save(expected)
    assert sum(cleared.orders) == len(cleared.rows)
    monkeypatch.setattr(stream, "_sample", lambda *_: 2)
    final, after = next(service.turn(cleared, "Where is Kira?", policy="off"))
    assert (final.prompt_hits > 0) == (policy != "off")
    assert chain.save(after.memory) == chain.save(expected)


def test_multiblock_roundtrip_and_failure(chain, service, tmp_path):
    original = service.new(chain.method)
    text = "The key is brass. " * 17
    fed = service.feed(original, text)
    assert fed.blocks == len(chain.source_chunks(text)) > 1
    assert not fed.history and not original.rows
    path = service.export(fed, tmp_path / "saved.mem.pt")
    restored = service.restore(chain.method, path)
    assert not restored.history and restored.blocks == fed.blocks
    left, right = [service.feed(s, "The bridge is closed.") for s in (fed, restored)]
    assert chain.save(left.memory) == chain.save(right.memory)
    assert not service.reset(left).rows and not service.reset(left).blocks
    path.write_bytes(b"broken")
    with pytest.raises(ValueError):
        service.restore(chain.method, path)
    assert chain.save(left.memory) == chain.save(right.memory)
    with pytest.raises(ValueError):
        service.feed(left, "a" * 4097)


@pytest.mark.parametrize("oversized_chunk", [False, True])
def test_auto_write_checks_both_sources_before_first_write(chain, service, monkeypatch, oversized_chunk):
    original = service.feed(service.new(chain.method), "Previously saved.")
    before = chain.save(original.memory)
    user, answer = "Hello", "K"
    monkeypatch.setattr(stream, "_sample", lambda *_: ord(answer))
    if oversized_chunk:
        chunks = chain.source_chunks
        monkeypatch.setattr(chain, "source_chunks", lambda text: [[1] * 129] if text == answer else chunks(text))
    else:
        # The two valid one-block sources together exceed this test's turn limit.
        monkeypatch.setattr(service_module, "MAX_BLOCKS", 1)
    monkeypatch.setattr(chain, "write", lambda *_: pytest.fail("writer called before full validation"))
    event, kept = next(service.turn(original, user, policy="user_and_assistant", max_new_tokens=1))
    assert event.text == answer and kept.history[-1]["content"] == answer
    assert "本轮未写入" in kept.notice and kept.blocks == original.blocks
    assert chain.save(kept.memory) == before


def test_cancel_does_not_commit_or_hold_lock(chain, service, monkeypatch):
    session = service.new(chain.method)
    monkeypatch.setattr(stream, "_sample", lambda *_: ord("K"))
    it = service.turn(session, "Hello")
    assert next(it)[1] is None
    it.close()
    result = service.feed(session, "Fresh material.")
    assert not session.history and not session.rows and result.blocks == 1
    with pytest.raises(ValueError):
        list(service.turn(result, "Oops", policy="other"))
    small = MemoryService({chain.method: chain}, max_rows=1)
    with pytest.raises(ValueError, match="限制"):
        small.feed(session, "New material")
    event, kept = next(small.turn(session, "New material", max_new_tokens=1))
    assert kept.blocks == 0 and event.text and "未写入" in kept.notice


def test_independent_sessions_in_parallel(chain, service):
    gate = Barrier(2)

    def run(fact):
        session = service.new(chain.method)
        gate.wait(timeout=10)
        fed = service.feed(session, fact)
        _, answer = list(service.turn(fed, fact, mode="free_chat", policy="off", max_new_tokens=2))[-1]
        return answer

    facts = ["蓝猫", "金鱼"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        sessions = list(pool.map(run, facts))
    for fact, session in zip(facts, sessions):
        assert session.prompt_hits > 0 and session.history[0]["content"] == fact
        assert session.blocks == 1 and len(session.rows)
        assert list(tensors(session)) and all(t.device.type == "cpu" and not t.requires_grad
                                              for t in tensors(session))
        assert chain.save(session.memory) == chain.save(chain.write(chain.empty(), fact))
    assert chain.save(sessions[0].memory) != chain.save(sessions[1].memory)
