"""CPU coverage of the native incremental readers and the interactive decoder."""
import pytest
import torch

from looped_delta_ngram.qwen8b.mean_slot import runner as mean_runner
from looped_delta_ngram.qwen8b.webui import stream


def _backbone(chain):
    return chain.runner.pilot if chain.method == "mean_slot" else chain.runner.backbone


def test_native_greedy(chain, monkeypatch):
    state = chain.write(chain.empty(), "小王住在北京。")
    before = chain.save(state)
    question = "小王住在哪里？"
    native = chain.generate(state, question)
    monkeypatch.setattr(mean_runner, "state_fingerprint", lambda _: pytest.fail("decode hash"))
    history = [{"role": "user", "content": "This must not enter the R prompt."}]
    events = list(stream.generate_stream(
        chain, state, question, history=history, temperature=0, max_new_tokens=chain.max_new_tokens))
    assert len(events) == native["generated_tokens"] + int(native["completed"])
    for i, event in enumerate(events):
        assert event.token_ids == tuple(native["token_ids"][:i + 1])
    assert all(not event.finished for event in events[:-1])
    final = events[-1]
    assert final.finished and final.truncated == (not native["completed"])
    assert final.text == native["text"] == "".join(event.delta for event in events)
    assert final.prompt_hits == native["prompt_hits"] > 0
    assert final.generated_hits == native["generated_hits"]
    assert final.fragments and len(final.fragments) <= 12
    assert chain.save(state) == before


@pytest.mark.parametrize("complete", [True, False])
def test_generated_hits_and_cache(chain, monkeypatch, complete):
    state = chain.write(chain.empty(), "北京")
    backbone = _backbone(chain)
    tokens = iter([ord("北"), ord("京"), backbone.eos])
    monkeypatch.setattr(stream, "_sample", lambda *_: next(tokens))
    observed = []
    original = stream._read

    def observe(chain, state, ids, **kwargs):
        result = original(chain, state, ids, **kwargs)
        if observed:
            assert kwargs["start"] == len(ids) - 1
            assert kwargs["cache"] is observed[-1][1] is not None
            if chain.method == "bucket_delta":
                assert kwargs["pool_state"] is observed[-1][2] is not None
        observed.append(result)
        return result

    monkeypatch.setattr(stream, "_read", observe)
    events = list(stream.generate_stream(chain, state, "城市？", max_new_tokens=3 if complete else 2))
    last = events[-1]
    assert last.text == "北京" and last.finished and last.truncated != complete
    assert last.token_ids == (ord("北"), ord("京"))
    consumed = 2 if complete or chain.method == "mean_slot" else 1
    assert len(observed) == 1 + consumed and last.generated_hits == consumed
    assert "北" in last.fragments
    if complete:
        assert last.delta == ""


def test_free_chat_history_and_immediate_eos(chain, monkeypatch):
    backbone = _backbone(chain)
    tokenizer = backbone.tokenizer
    original = tokenizer.apply_chat_template
    calls = []

    def template(messages, **kwargs):
        calls.append((messages, kwargs))
        return original(messages, **kwargs)

    monkeypatch.setattr(tokenizer, "apply_chat_template", template)
    monkeypatch.setattr(stream, "_sample", lambda *_: backbone.eos)
    history = [{"role": "user", "content": "城市？"}, {"role": "assistant", "content": "北京"}]
    state = chain.write(chain.empty(), "北京")
    with_history, = stream.generate_stream(chain, state, "继续", mode="free_chat", history=history)
    cleared, = stream.generate_stream(chain, state, "继续", mode="free_chat")
    assert len(history) == 2
    current = [{"role": "user", "content": "继续"}]
    kwargs = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert calls == [(history + current, kwargs), (current, kwargs)]
    assert "北" in with_history.fragments and "北" not in cleared.fragments
    assert with_history.prompt_hits > cleared.prompt_hits
    assert with_history.finished and not with_history.truncated
    assert with_history.text == with_history.delta == "" and not with_history.token_ids


def test_split_unicode_and_consumer_grad_mode(chain, monkeypatch):
    tokenizer = _backbone(chain).tokenizer
    tokens = iter("北".encode("utf-8"))
    monkeypatch.setattr(stream, "_sample", lambda *_: next(tokens))
    monkeypatch.setattr(tokenizer, "decode", lambda ids, **_: bytes(ids).decode(errors="replace"))
    with torch.enable_grad():
        deltas = []
        for event in stream.generate_stream(chain, chain.empty(), "hi", max_new_tokens=3):
            assert torch.is_grad_enabled()
            deltas.append(event.delta)
        assert deltas == ["", "", "北"]


def test_sampling(monkeypatch):
    logits = torch.tensor([1., 3., 2.])
    weights = []

    def choose(probs, count):
        weights.append(probs)
        return torch.tensor([1])

    monkeypatch.setattr(torch, "multinomial", choose)
    assert stream._sample(logits, 0., .1) == 1 and not weights
    assert stream._sample(logits, .5, 1.) == 1
    torch.testing.assert_close(weights[-1], (logits / .5).softmax(-1))
    assert stream._sample(logits, 1., .8) == 2
    expected = logits.sort(descending=True).values.softmax(-1)
    expected[-1] = 0
    torch.testing.assert_close(weights[-1], expected)


def test_validation_before_prefill(chain, monkeypatch):
    state = chain.empty()
    monkeypatch.setattr(stream, "_read", lambda *_: pytest.fail("unexpected model call"))
    for inputs in (dict(mode="bad"), dict(mode="free_chat", history=[{}]), dict(temperature=-1),
                   dict(temperature=float("nan")), dict(top_p=0), dict(top_p=1.1),
                   dict(max_new_tokens=True), dict(max_new_tokens=0), dict(max_context_tokens=8)):
        with pytest.raises(ValueError):
            next(stream.generate_stream(chain, state, "hi", **inputs))
    config = _backbone(chain).base.config
    with pytest.raises(ValueError, match=str(config.max_position_embeddings)):
        next(stream.generate_stream(chain, state, "hi", max_new_tokens=config.max_position_embeddings))
    monkeypatch.setattr(config, "max_position_embeddings", 8192)
    with pytest.raises(ValueError, match="4096"):
        next(stream.generate_stream(chain, state, "x" * 4000))
