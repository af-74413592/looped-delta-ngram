"""occupancy frozen vocabulary center, shared forward and strict restore."""
import hashlib
import json

import pytest
import torch

from looped_delta_ngram.qwen8b.bucket_delta.checkpoint import load_checkpoint, save_checkpoint
from looped_delta_ngram.qwen8b.bucket_delta.modules import _fixed_token_tiles
from looped_delta_ngram.qwen8b.bucket_delta.numerics import unit_normalize
from test_bucket_checkpoint import make_memory


def test_calibration_uses_actual_ids_and_only_normalized_body_h1():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from looped_delta_ngram.qwen8b.bucket_delta.backbone import FrozenQwen

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(71)
        config = Qwen3Config(vocab_size=2123, hidden_size=8, intermediate_size=16,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=4,
            max_position_embeddings=256, eos_token_id=2, attention_dropout=0.)
        config._attn_implementation = "sdpa"
        base = Qwen3ForCausalLM(config)
    class Tokenizer:
        all_special_ids = [2, 100, 2050]
        eos_token_id = 2
        def get_vocab(self):
            return {str(i): i for i in range(2114) if i not in (13, 17)}
    tokenizer = Tokenizer()
    adapter = FrozenQwen(base, tokenizer)
    completed_second_layer = []
    handle = base.model.layers[1].register_forward_hook(lambda *_: completed_second_layer.append(True))
    prefix = (2, 100)
    try:
        first, receipt = adapter.calibrate_h1_center(prefix, epsilon=1e-8)
        second, repeated = adapter.calibrate_h1_center(prefix, epsilon=1e-8)
        assert completed_second_layer == [] and torch.equal(second, first) and repeated == receipt
    finally:
        handle.remove()
    ids = sorted(set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids))
    selected = [ids[i * (len(ids) - 1) // 2047] for i in range(2048)]
    assert len(set(selected)) == len(selected)
    assert receipt["body_sample_count"] == 2048 and receipt["sample_chunk_tokens"] == 128
    assert receipt["prefix_ids"] == list(prefix)
    assert receipt["sample_ids_sha256"] == hashlib.sha256(json.dumps(selected, separators=(",", ":")).encode()).hexdigest()
    assert receipt["mu_sha256"] == hashlib.sha256(first.numpy().tobytes()).hexdigest()
    with torch.no_grad():
        # Reference uses ordinary complete native model calls and excludes prefix tokens.
        expected = torch.zeros(8, dtype=torch.float64)
        for start in range(0, len(selected), 128):
            result = adapter(list(prefix) + selected[start:start+128])
            body = result.key_hidden[len(prefix):]
            expected += (body / body.norm(dim=-1, keepdim=True)).double().sum(0)
    assert first.dtype == torch.float32 and not first.requires_grad
    assert torch.equal(first, (expected / len(selected)).float())
    assert 0 < first.norm().item() < 1


def test_shared_centering_formula_and_stateless_occupancy_baseline():
    reader = make_memory().reader
    with torch.no_grad():
        reader.mu.copy_(torch.linspace(-.15,.15,reader.config.hidden_size))
    h = torch.randn(17, reader.config.hidden_size, generator=torch.Generator().manual_seed(32))
    mu_before = reader.mu.clone()
    centered, _, _, _ = reader.direction_features(h)
    expected = _fixed_token_tiles(lambda t: reader.W1(unit_normalize(unit_normalize(t)-mu_before)), h)
    assert torch.equal(centered, expected)
    baseline, _, _, _ = reader.direction_features(h, center_inputs=False)
    assert torch.equal(baseline, _fixed_token_tiles(lambda t: reader.W1(unit_normalize(t)), h))
    assert not torch.equal(centered, baseline) and torch.equal(reader.mu, mu_before)
    full, last = reader.queries(h)
    state, pieces = None, []
    for token in h.split(1):
        current, state = reader.queries(token, state)
        pieces.append(current)
    assert torch.equal(full, torch.cat(pieces)) and torch.equal(state.history, last.history)
    assert "mu" in reader.state_dict() and "mu" not in dict(reader.named_parameters())


@pytest.mark.parametrize("corruption", ["nan", "outside_ball", "changed_bytes", "missing"])
def test_checkpoint_binds_center_before_mutating_model(tmp_path, corruption):
    memory = make_memory()
    with torch.no_grad():
        memory.reader.mu.fill_(.1)
    path = tmp_path / "original.pt"
    save_checkpoint(path, memory, step=0, contract={})
    other = make_memory()
    load_checkpoint(path, other, restore_rng=False)
    assert torch.equal(other.reader.mu, memory.reader.mu)
    payload = torch.load(path, weights_only=True)
    saved = payload["model"]
    if corruption == "missing":
        del saved["reader.mu"]
    else:
        saved["reader.mu"][0] = {"nan": float("nan"), "outside_ball": 2., "changed_bytes": .2}[corruption]
    bad = tmp_path / "corrupt.pt"
    torch.save(payload, bad)
    before = {k:v.clone() for k,v in other.state_dict().items()}
    with pytest.raises(ValueError):
        load_checkpoint(bad, other, restore_rng=False)
    assert all(torch.equal(v, before[k]) for k,v in other.state_dict().items())
