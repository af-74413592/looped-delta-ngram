"""V8 clean successor features, row updates and V7.5 checkpoint isolation."""
from types import SimpleNamespace

import pytest
import torch

from looped_delta_ngram.train.qwen38.memory import Qwen38TrainingMemory
from looped_delta_ngram.train.qwen38.source_observer import FrozenInputSuccessorLookup
from looped_delta_ngram.train.qwen38.state import StateCapConfig, StateCapPolicy
from looped_delta_ngram.train.qwen38.successor import InputSuccessorObservation, SuccessorConfig
from looped_delta_ngram.train.qwen38.writer import TwoBankWriter
from test_qwen38_successor_writer import config, fixture


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def writer(mode):
    return TwoBankWriter(feature_dim=8, native_head_dim=3, unigram_head_dim=3, vocab_size=8,
        native=config(), unigram=config(),
        successor=SuccessorConfig(mode, unigram_direct_bypass=True))


def test_frozen_lookup_reads_only_input_rows_within_the_current_source_lane_and_block():
    embedding = torch.nn.Embedding(5, 2560).requires_grad_(False)
    ids = torch.tensor([[98, 1, 0, 97, 2], [4, 3, 95, 1, 2]])
    mask = ids < 5
    source = FrozenInputSuccessorLookup(embedding, vocab_size=5)(SimpleNamespace(input_ids=ids, write_mask=mask))
    assert not hasattr(source, "output_embeddings")
    assert not source.input_embeddings.requires_grad
    assert torch.equal(source.input_embeddings[mask], embedding.weight[ids[mask]])
    expected = torch.zeros(2, 5, 2560)
    expected[0, 1] = embedding.weight[0]
    expected[1, 0] = embedding.weight[3]
    expected[1, 3] = embedding.weight[2]
    with torch.no_grad():
        embedding.weight.zero_()
        mask.zero_()
    assert torch.equal(source.next_embeddings(), expected)


def test_both_writers_take_the_same_embedding_after_repeated_writes_and_native_bucket_collisions():
    ids, base, features, _, _ = fixture(tokens=((0, 1, 0, 3),))
    values = torch.randn(1, 4, 2560, requires_grad=True)
    source = InputSuccessorObservation(values, base.write_mask)
    module = writer("input_embedding")
    memory = Qwen38TrainingMemory.empty(alpha=.98, unigram_alpha=1.)
    # Only native head zero and unigram ID one have prior active counts.
    memory = memory.write_native(torch.tensor([0]), torch.tensor([1]), torch.zeros(1, 160),
                                 base.base_rows[0, :1, 0])
    memory = memory.write_unigram(torch.tensor([0]), torch.tensor([1]), torch.zeros(1, 2560))
    with torch.no_grad():
        module.native.successor_projection.weight.normal_(std=.002)
        module.unigram.target[-1].weight.zero_()
        module.unigram.target[-1].bias.zero_()
        module.unigram.direct_coefficient.fill_(.7)
    seen = []
    handle = module.native.successor_projection.register_forward_pre_hook(
        lambda layer, args: seen.append(args[0].detach().clone()))
    try:
        events = module(features, base, ids, memory, owner_ids=base.owner_ids, successor=source)
    finally:
        handle.remove()
    shifted = torch.cat((values.detach()[:, 1:], torch.zeros(1, 1, 2560)), dim=1)
    assert len(seen) == 1 and torch.equal(seen[0], shifted)
    assert module.native.successor_projection.in_features == module.unigram.successor_projection.in_features == 2560
    assert torch.equal(events.unigram.targets, .7 * shifted[0])
    (events.native.targets.sum() + events.unigram.targets.sum()).backward()
    assert module.native.successor_projection.weight.grad.abs().sum() > 0
    torch.testing.assert_close(module.unigram.direct_coefficient.grad, shifted.sum())
    assert values.grad is None
    empty_events = module(features, base, ids, Qwen38TrainingMemory.empty(), owner_ids=base.owner_ids, successor=source)
    assert torch.equal(events.native.targets, empty_events.native.targets)
    assert torch.equal(events.unigram.targets, empty_events.unigram.targets)


def test_clean_update_averages_blocks_and_projects_the_native_delta_after_each_write():
    memory = Qwen38TrainingMemory.empty(alpha=.98, unigram_alpha=1.,
        state_caps=StateCapPolicy(native=StateCapConfig("native_relative", .1)))
    owner = torch.tensor([0])
    row = torch.tensor([7])
    base = torch.zeros(1, 160)
    base[0, 0] = 2.
    first = torch.tensor([1., 3.], requires_grad=True)
    second = torch.tensor([7.], requires_grad=True)
    third = torch.tensor([15.], requires_grad=True)
    for values, native_step in ((first, 2.), (second, 2.), (third, 100.)):
        n = len(values)
        memory = memory.write_unigram(owner.expand(n), row.expand(n), values[:, None].expand(-1, 2560))
        native_target = base.expand(n, -1).clone()
        native_target[:, 1] = native_step
        memory = memory.write_native(owner.expand(n), row.expand(n), native_target, base.expand(n, -1))
        assert torch.linalg.vector_norm(memory.native.delta.double()) <= .2
        if values is first:
            assert memory.native.delta[0, 1].item() == pytest.approx(.04)
        elif values is second:
            assert memory.native.delta[0, 1].item() == pytest.approx(.98 * .04 + .02 * 2)
    assert memory.native.delta[0, 1].item() == pytest.approx(.2)
    assert memory.native.counts.tolist() == memory.unigram.counts.tolist() == [3]
    torch.testing.assert_close(memory.unigram.delta, torch.full((1, 2560), (2 + 7 + 15)/3))
    memory.unigram.delta[0, 0].backward()
    torch.testing.assert_close(first.grad, torch.full((2,), 1/6))
    torch.testing.assert_close(second.grad, torch.tensor([1/3]))
    torch.testing.assert_close(third.grad, torch.tensor([1/3]))


def test_incompatible_successor_checkpoint_fails_before_any_parameter_copy_in_both_directions():
    clean, legacy = writer("input_embedding"), writer("v75_hidden")
    assert clean.contract_sha256 != legacy.contract_sha256
    for receiver, sender in ((clean, legacy), (legacy, clean)):
        before = {name: value.clone() for name, value in receiver.state_dict().items()}
        with pytest.raises(RuntimeError, match="incompatible target semantics"):
            receiver.load_state_dict(sender.state_dict(), strict=False)
        for name, value in receiver.state_dict().items():
            assert torch.equal(before[name], value)
