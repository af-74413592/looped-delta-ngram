"""Small, offline integration fixture; never a scientific model benchmark."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from looped_delta_ngram.common.addressing import DictKeyFrequency, TokenNormalizer
from looped_delta_ngram.qwen8b.bucket_delta.backbone import FrozenQwen
from looped_delta_ngram.qwen8b.bucket_delta.checkpoint import load_checkpoint
from looped_delta_ngram.qwen8b.bucket_delta.config import MemoryConfig
from looped_delta_ngram.qwen8b.bucket_delta.features import SourceFeatures
from looped_delta_ngram.qwen8b.bucket_delta.memory import BucketMemory
from looped_delta_ngram.qwen8b.bucket_delta.runner import MemoryRunner
from looped_delta_ngram.qwen8b.bucket_delta.training import JsonlSchedule, train_records


class CharacterTokenizer:
    """ASCII-only deterministic tokenizer for the random tiny CPU model."""
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        if any(ord(character) >= 128 for character in text):
            raise ValueError("the tiny audit uses ASCII text only")
        return [ord(character) for character in text]

    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text),
                "offset_mapping": [(index, index + 1) for index in range(len(text))]}

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "\nassistant:"

    def convert_ids_to_tokens(self, token_id):
        return chr(token_id)

    def get_vocab(self):
        return {chr(index): index for index in range(128)}

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return "".join(chr(index) for index in ids if not skip_special_tokens or index != self.eos_token_id)


def tiny_runner(*, checkpoint_reader=True) -> MemoryRunner:
    from transformers import Qwen3Config, Qwen3ForCausalLM
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model_config = Qwen3Config(vocab_size=128, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=1024, eos_token_id=2, attention_dropout=0.0)
        model_config._attn_implementation = "sdpa"
        backbone = FrozenQwen(Qwen3ForCausalLM(model_config), CharacterTokenizer())
    config = MemoryConfig(hidden_size=16, writer_width=12, head_dim=4, heads=2,
        value_dim=12, key_dim=4, buckets=1024, cap_max=4.0,
        cap_frequency_scale=0.1, budget=10.0)
    normalizer = TokenNormalizer(backbone.tokenizer)
    frequencies = DictKeyFrequency(1000, {}, vocabulary_sha256=normalizer.vocabulary_fingerprint())
    features = SourceFeatures(torch.zeros(160, 160), 0.1, 0.1, right_window=4)
    memory = BucketMemory(config, normalizer, frequencies, source_features=features)
    return MemoryRunner(backbone, memory, source_prefix="prefix:\n", write_block_tokens=64,
                        checkpoint_reader=checkpoint_reader, lm_head_chunk_tokens=32)
