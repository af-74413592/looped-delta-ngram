"""Exercise the adapters against frozen, random tiny Qwen3 models on CPU."""
import pytest
import torch
from torch.nn import functional as F

from looped_delta_ngram.qwen8b.evaluation.forward import ContextOverflow, FrozenForward
import test_chain_cpu as tiny
from test_chain_cpu import inputs, tokenizer
from looped_delta_ngram.qwen8b.evaluation.chain import BucketDeltaChain, MeanSlotChain
from looped_delta_ngram.common.text import question_prompt


@pytest.fixture(scope="module", params=["mean_slot", "bucket_delta"])
def model(request, inputs, tokenizer):
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        docs = tiny.texts(inputs, 0, 200)
        if request.param == "mean_slot":
            chain = MeanSlotChain(tiny.tiny_mean_slot(tokenizer, docs), max_new_tokens=5)
        else:
            chain = BucketDeltaChain(tiny.tiny_bucket(tokenizer, docs), max_new_tokens=5)
        state = chain.empty()
        for text in docs[:3]:
            state = chain.write(state, text)
        yield chain, state, docs[0]
    finally:
        torch.set_num_threads(original)
        if request.param == "mean_slot":
            chain.runner.close()


@torch.no_grad()
def test_empty_head_and_all_residuals_match_unmodified_model(model):
    chain, _, text = model
    f = FrozenForward(chain)
    prompt = f.ids(text)
    base = f.backbone.base
    native = []
    handle = base.model.norm.register_forward_pre_hook(lambda m, args: native.append(args[0].clone()))
    try:
        out = base.model(input_ids=torch.tensor([prompt]), use_cache=True, output_hidden_states=True)
    finally:
        handle.remove()
    pos = [-1, 0, 2, 2]
    result = f.probe(chain.empty(), prompt, positions=pos, layers=True)
    assert result["layers"].shape == (4, 2, 16)
    assert torch.equal(result["layers"][:, 0], out.hidden_states[1][0, pos])
    assert torch.equal(result["layers"][:, 1], native[0][0, pos])
    assert torch.equal(result["head"], out.last_hidden_state[0, pos])
    assert torch.equal(result["logits"], base.lm_head(out.last_hidden_state[0, pos]))
    assert result["nll"] is None and result["nll_sum"] == result["target_tokens"] == 0


@torch.no_grad()
def test_cached_scores_match_one_shot_teacher_forcing_and_keep_prompt_independent(model):
    chain, state, text = model
    f = FrozenForward(chain, prefill_chunk=9)
    prompt = f.ids(text)
    target = prompt[:41] + [f.eos]
    ids = prompt + target[:-1]
    before = chain.save(state)
    if chain.method == "mean_slot":
        hidden, _ = f.backbone.run_base(f.backbone.embeddings(ids), residual=f.runner.native(state, ids))
    else:
        out, _ = f.runner._forward(state, ids)
        hidden = out.hidden
    expected = F.cross_entropy(f._logits(hidden[len(prompt) - 1:]), torch.tensor(target), reduction="none")
    pos = [0, 8, 9, 10, -1]
    result = f.probe(state, prompt, target, positions=pos, layers=True)
    torch.testing.assert_close(result["head"], hidden[:len(prompt)][pos], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.tensor(result["token_nll"]), expected, atol=5e-6, rtol=1e-6)
    assert result["target_tokens"] == len(target)
    assert result["nll"] == pytest.approx(float(expected.mean()), abs=3e-6)
    assert result["nll_sum"] == pytest.approx(float(expected.sum()), abs=1e-4)
    other = f.probe(state, prompt, [f.eos], positions=pos, layers=True)
    for key in ("head", "logits", "layers"):
        assert torch.equal(result[key], other[key])
    only = f.probe(state, prompt, target, positions=())
    assert only["nll_sum"] == result["nll_sum"] and not only["head"].numel() and only["layers"] is None
    assert chain.save(state) == before


def test_native_and_chunked_generation(model):
    chain, state, text = model
    question = text.split("Answer:")[0].strip()
    before = chain.save(state)
    expected = chain.generate(state, question)
    for chunk in (512, 11):
        f = FrozenForward(chain, prefill_chunk=chunk)
        result = f.generate(state, f.ids(question_prompt(f.tokenizer, question, arm=chain.arm)),
                            max_new_tokens=chain.max_new_tokens)
        for key in ("text", "completed", "token_ids", "generated_tokens", "prompt_tokens"):
            assert result[key] == expected[key]
    assert chain.save(state) == before


def test_text_stop_eos_and_hard_limit(model, monkeypatch):
    chain, state, _ = model
    f = FrozenForward(chain)
    script = []

    def logits(_hidden):
        token = script.pop(0)
        out = torch.zeros(1, token + 1)
        out[0, token] = 1
        return out

    monkeypatch.setattr(f, "_logits", logits)
    prompt = f.ids("Start")
    script[:] = [f.eos]
    result = f.generate(state, prompt, max_new_tokens=1)
    assert result["stopped_on_eos"] and result["completed"] and result["generated_tokens"] == 0
    script[:] = f.ids(" first") + f.ids(" END") + f.ids("!")
    result = f.generate(state, prompt, max_new_tokens=12, stop_strings=("!", "END!"))
    assert not result["stopped_on_eos"] and result["stop_string"] == "END!"
    assert result["text"] == " first " and result["completed"] and not result["truncated"] and not script
    script[:] = f.ids(" first")
    result = f.generate(state, prompt, max_new_tokens=len(script))
    assert result["truncated"] and not result["completed"] and result["text"] == " first"


def test_invalid_inputs_and_context_budget(model):
    chain, state, _ = model
    f = FrozenForward(chain)
    for invalid in [[], [True], [-1], [f.vocab_size], [1.5]]:
        with pytest.raises(ValueError):
            f.probe(state, invalid)
    with pytest.raises(ValueError):
        f.probe(state, [1], positions=[1])
    with pytest.raises(ValueError):
        f.generate(state, [1], stop_strings=("",))
    with pytest.raises(ContextOverflow):
        f.generate(state, [1], max_new_tokens=f.max_context)
    with pytest.raises(ContextOverflow):
        f.probe(state, [1] * f.max_context, [2])


def test_exceptions_release_hooks_and_cache(model, monkeypatch):
    chain, state, text = model
    f = FrozenForward(chain)
    prompt = f.ids(text)
    before = f.probe(state, prompt)
    sizes = [len(layer._forward_hooks) for layer in f._layers]

    def fail(*args):
        raise RuntimeError("injected failure")

    with monkeypatch.context() as patch:
        patch.setattr(f, "_step", fail)
        with pytest.raises(RuntimeError, match="injected"):
            f.probe(state, prompt, layers=True)
    assert sizes == [len(layer._forward_hooks) for layer in f._layers]
    assert torch.equal(f.probe(state, prompt)["logits"], before["logits"])


def test_long_empty_prefill_uses_bounded_chunks(model, monkeypatch):
    chain, _, _ = model
    f = FrozenForward(chain)
    # Tiny Qwen3 uses the native rotary implementation with no learned position
    # table. Match the formal context limit for this synthetic long prompt.
    monkeypatch.setattr(f, "max_context", 32768)
    sizes = []
    step = f._step

    def record(state, cursor, ids, start, stop):
        sizes.append(stop - start)
        return step(state, cursor, ids, start, stop)

    monkeypatch.setattr(f, "_step", record)
    prompt = f.ids(" dialogue") * 20001
    result = f.probe(chain.empty(), prompt, [1, 2], positions=[0, -1], layers=True)
    assert result["target_tokens"] == 2 and result["head"].shape == (2, 16)
    assert sum(sizes) == len(prompt) + 1 and max(sizes) <= 512
