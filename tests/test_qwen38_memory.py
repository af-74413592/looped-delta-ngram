import pytest
import torch

from looped_delta_ngram.train.qwen38.memory import Qwen38TrainingMemory
from looped_delta_ngram.train.qwen38.state import ActiveRowBank


def test_empty_second_layer_memory_preserves_native_rows_and_adds_no_unigram():
    memory = Qwen38TrainingMemory.empty()
    owners = torch.tensor([0, 1, 0])
    rows = torch.tensor([0, 0, 8])
    base = torch.randn(3, 160)
    assert len(memory.native) == len(memory.unigram) == 0
    torch.testing.assert_close(memory.read_native(owners, rows, base), base, rtol=0, atol=0)
    assert torch.count_nonzero(memory.read_unigram(owners, rows)) == 0
    assert memory.read_unigram(owners, rows).shape == (3, 2560)


def test_native_first_write_retains_prior_but_unigram_has_zero_base():
    memory = Qwen38TrainingMemory.empty()
    owner, row = torch.tensor([0]), torch.tensor([2])
    base = torch.full((1, 160), 3.)
    native_target = torch.full((1, 160), 5., requires_grad=True)
    unigram_target = torch.full((1, 2560), .2, requires_grad=True)
    memory = memory.write_native(owner, row, native_target, base)
    memory = memory.write_unigram(owner, row, unigram_target)
    torch.testing.assert_close(memory.read_native(owner, row, base), .99 * base + .01 * native_target)
    torch.testing.assert_close(memory.read_unigram(owner, row), unigram_target, rtol=0, atol=0)
    assert not memory.unigram.base_rows.any()
    assert memory.native.counts.tolist() == memory.unigram.counts.tolist() == [1]
    (memory.read_native(owner, row, base).sum() + memory.read_unigram(owner, row).sum()).backward()
    torch.testing.assert_close(native_target.grad, torch.full_like(native_target, .01))
    torch.testing.assert_close(unigram_target.grad, torch.ones_like(unigram_target))


def test_zero_mask_hides_only_online_contributions_and_keeps_raw_state():
    owner, row = torch.tensor([0]), torch.tensor([2])
    base = torch.full((1, 160), 3.)
    memory = Qwen38TrainingMemory.empty().write_native(owner, row, base + 2, base)
    memory = memory.write_unigram(owner, row, torch.ones(1, 2560))
    native_before, unigram_before = memory.native.delta.clone(), memory.unigram.delta.clone()
    for _ in range(3):
        torch.testing.assert_close(memory.read_native(owner, row, base, mask=0), base, rtol=0, atol=0)
        assert not memory.read_unigram(owner, row, mask=0).any()
    torch.testing.assert_close(memory.native.delta, native_before, rtol=0, atol=0)
    torch.testing.assert_close(memory.unigram.delta, unigram_before, rtol=0, atol=0)


def test_unigram_cannot_be_initialized_with_a_token_embedding_prior():
    from looped_delta_ngram.train.qwen38.state import COMPLETE_ROW_EMA
    ids = torch.tensor([0])
    invalid = ActiveRowBank.empty(2560).upsert_block(ids, ids,
        torch.ones(1, 2560), torch.ones(1, 2560), mode=COMPLETE_ROW_EMA)
    with pytest.raises(ValueError, match="no pretrained base"):
        Qwen38TrainingMemory(ActiveRowBank.empty(160), invalid)


def test_wrong_widths_are_not_silently_projected_or_concatenated():
    with pytest.raises(ValueError, match="native-160 and unigram-2560"):
        Qwen38TrainingMemory(ActiveRowBank.empty(160), ActiveRowBank.empty(4096))
