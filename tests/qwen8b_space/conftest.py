"""Offline CPU fixtures using both native writers and small random Qwen3 models."""
import pytest
import torch

from looped_delta_ngram.qwen8b.evaluation import address_and_timing as tiny
from looped_delta_ngram.qwen8b.evaluation.chain import MeanSlotChain, BucketDeltaChain


class CharacterTokenizer:
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def convert_ids_to_tokens(self, i):
        return chr(i) if 0 <= i < 0xd800 or 0xe000 <= i < 0x110000 else "?"

    def decode(self, ids, skip_special_tokens=True, **kwargs):
        return "".join(self.convert_ids_to_tokens(i) for i in ids
                       if not skip_special_tokens or i != self.eos_token_id)

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False, **kwargs):
        assert not enable_thinking
        prompt = "".join(m["role"] + ": " + m["content"] + "\n" for m in messages)
        if add_generation_prompt:
            prompt += "assistant: "
        return self.encode(prompt) if tokenize else prompt

    def get_vocab(self):
        return {chr(i): i for i in range(128)}


@pytest.fixture(scope="module")
def space_tokenizer():
    return CharacterTokenizer()


@pytest.fixture(scope="module", params=["mean_slot", "bucket_delta"])
def chain(request, space_tokenizer):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    docs = [f"The name of the bird is {i}." for i in range(25)]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        if request.param == "mean_slot":
            adapter = MeanSlotChain(tiny.tiny_mean_slot(space_tokenizer, docs), max_new_tokens=5)
        else:
            adapter = BucketDeltaChain(tiny.tiny_bucket(space_tokenizer, docs), max_new_tokens=5)
    adapter.checkpoint_sha256 = ("a" if request.param == "mean_slot" else "b") * 64
    try:
        yield adapter
    finally:
        if adapter.method == "mean_slot":
            adapter.runner.close()
        torch.set_num_threads(old_threads)
