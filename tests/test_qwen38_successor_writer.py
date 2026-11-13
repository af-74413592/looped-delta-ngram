"""V7.5-like successor inputs through the Qwen3.8 two-layer MLP; CPU only.

The real 2560/160 widths are retained, with small feature/hidden dimensions.
These checks do not claim exact-key addressing or full-model equivalence to
V7.5, nor do they select a formal fusion, cap or writer-width recipe.
"""
import copy
from dataclasses import FrozenInstanceError, replace

import pytest
import torch
from torch.nn import functional as F

from looped_delta_ngram.memory.next_token import event_successor_features as v75_successors
from looped_delta_ngram.memory.v4 import smooth_target_cap as v75_cap
from looped_delta_ngram.train.qwen38.memory import Qwen38TrainingMemory
from looped_delta_ngram.train.qwen38.native_capture import NativeBaseObservation
from looped_delta_ngram.train.qwen38.state import ActiveRowBank
from looped_delta_ngram.train.qwen38.successor import (
    SourceSuccessorObservation, SuccessorConfig, event_successor_features, project_headed_successors,
)
from looped_delta_ngram.train.qwen38.writer import BankWriterConfig, TwoBankWriter, WriterFeatures


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def config(*, cap="none", shape="hypot", hidden=5):
    return BankWriterConfig(hidden, 4, .03, .02, .1, cap, shape)


def writer(mode="v75_hidden", *, cap="none", cap_shape="hypot", uni_head=3, hidden=5):
    cfg = config(cap=cap, shape=cap_shape, hidden=hidden)
    return TwoBankWriter(feature_dim=8, native_head_dim=3, vocab_size=8,
        native=cfg, unigram=cfg, successor=SuccessorConfig(mode), unigram_head_dim=uni_head)


def fixture(tokens=((0, 1, 0, 3),), *, writes=None):
    ids = torch.tensor(tokens, dtype=torch.long)
    mask = torch.ones_like(ids, dtype=torch.bool) if writes is None else torch.tensor(writes)
    b, t = ids.shape
    # All positions deliberately collide within each native head, so that
    # native bucket count differs from unigram token-ID count.
    rows = (1 + 4 * torch.arange(16))[None, None].expand(b, t, 16).clone()
    rows = torch.where(mask[..., None], rows, 0)
    base = rows[..., None].float().expand(b, t, 16, 160).clone() / 100
    owners = torch.arange(b)
    observation = NativeBaseObservation(base, (rows - 1).clamp_min(0), rows, owners,
        mask.clone(), mask.clone(), torch.bfloat16, "source-fixture", "query")
    values = torch.randn(b, t, 8, requires_grad=True)
    features = WriterFeatures(torch.where(mask[..., None], values, 0.), mask.clone())
    inputs = torch.arange(b * t * 2560).reshape(b, t, 2560).float() / 10000
    outputs = -inputs - 1
    source = SourceSuccessorObservation(inputs, outputs, mask)
    return ids, observation, features, source, values


def call(module, item, *, memory=None, source=True, **kwargs):
    ids, observation, features, successor, _ = item
    return module(features, observation, ids,
        Qwen38TrainingMemory.empty() if memory is None else memory,
        owner_ids=observation.owner_ids, successor=successor if source else None, **kwargs)


def test_successor_alignment_matches_v75_helper_without_a_second_output_shift():
    _, _, _, source, _ = fixture()
    positions = torch.tensor([0, 1, 2, 3, 0])
    counts = torch.tensor([0, 4, 0, 0, 2])
    actual = event_successor_features(source, torch.zeros_like(positions), positions, counts)
    shifted = torch.cat((source.output_embeddings[0, 1:], torch.zeros(1, 2560)))
    expected = v75_successors(source.input_embeddings[0], shifted, positions, counts)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual[:, -1].tolist() == [1, 0, 1, 0, 0]
    assert actual[3].count_nonzero() == 0  # no block-end bit or lookahead
    assert not actual.requires_grad and actual.shape == (5, 2561)


def test_successors_never_cross_templates_mask_gaps_or_lane_boundaries():
    mask = torch.tensor([[False, True, True, False, True], [True, True, False, True, True]])
    inputs = torch.randn(2, 5, 2560, requires_grad=True)
    outputs = torch.randn(2, 5, 2560, requires_grad=True)
    with torch.no_grad():
        inputs[~mask] = outputs[~mask] = float("nan")
    observation = SourceSuccessorObservation(inputs, outputs, mask)
    b, t = mask.nonzero().unbind(1)
    extra = event_successor_features(observation, b, t, torch.zeros_like(b))
    assert extra[:, -1].tolist() == [1, 0, 0, 1, 0, 1, 0]
    for index, (lane, position) in enumerate(zip(b.tolist(), t.tolist())):
        if position + 1 < 5 and mask[lane, position + 1]:
            torch.testing.assert_close(extra[index, :-1], inputs.detach()[lane, position + 1])
        else:
            assert extra[index].count_nonzero() == 0
    assert torch.isfinite(extra).all() and not extra.requires_grad
    saved = observation.input_embeddings.clone()
    with torch.no_grad():
        inputs.zero_()
        outputs.zero_()
        mask.zero_()
    assert torch.equal(observation.input_embeddings, saved)
    assert observation.source_mask.any()


@pytest.mark.parametrize("mode", ["v75_hidden"])
def test_zero_projection_preserves_old_writer_function_rng_and_parameter_ownership(mode):
    torch.manual_seed(491)
    old = writer("none")
    old_rng = torch.get_rng_state()
    torch.manual_seed(491)
    migrated = writer(mode)
    assert torch.equal(torch.get_rng_state(), old_rng)
    for name, tensor in old.state_dict().items():
        torch.testing.assert_close(migrated.state_dict()[name], tensor, rtol=0, atol=0)
    item = fixture()
    expected, actual = call(old, item, source=False), call(migrated, item)
    for bank in ("native", "unigram"):
        torch.testing.assert_close(getattr(actual, bank).targets, getattr(expected, bank).targets, rtol=0, atol=0)
        torch.testing.assert_close(getattr(actual, bank).scores, getattr(expected, bank).scores, rtol=0, atol=0)
        projection = getattr(migrated, bank).successor_projection
        assert projection.bias is None and projection.weight.count_nonzero() == 0
        assert projection.weight.dtype == torch.float32
    # Only trainable projections/head embeddings are owned here, not E/U tables.
    assert all("input_embeddings" not in name and "output_embeddings" not in name
               for name in migrated.state_dict())
    assert torch.equal(actual.unigram.base_rows, torch.zeros_like(actual.unigram.base_rows))


def test_bank_specific_preblock_counts_and_same_block_bucket_collisions_are_explicit():
    module, item = writer(), fixture()
    ids, observation, _, source, _ = item
    native = ActiveRowBank(torch.tensor([0]), torch.tensor([1]), torch.zeros(1, 160),
        torch.tensor([3]), observation.base_rows[0, :1, 0].clone())
    unigram = ActiveRowBank(torch.tensor([0]), torch.tensor([1]), torch.zeros(1, 2560),
        torch.tensor([2]), torch.zeros(1, 2560))
    memory = Qwen38TrainingMemory(native, unigram)
    captures = {}
    def capture(name):
        def hook(m, args):
            captures.setdefault(name, []).append(args[0].detach().clone())
        return hook
    with torch.no_grad():
        module.native.successor_projection.weight.normal_(std=.003)
    selected = {}
    def native_input(m, args, kwargs):
        selected["hidden"] = kwargs["successor_hidden"].detach().clone()
    handles = [getattr(module, bank).successor_projection.register_forward_pre_hook(capture(bank))
               for bank in ("native", "unigram")]
    handles.append(module.native.register_forward_pre_hook(native_input, with_kwargs=True))
    try:
        call(module, item, memory=memory)
    finally:
        for handle in handles:
            handle.remove()
    b, t, _ = observation.write_mask[..., None].expand(1, 4, 16).nonzero().unbind(1)
    counts = torch.zeros(4, 16, dtype=torch.long)
    counts[:, 0] = 3
    native_extra = event_successor_features(source, b, t, counts.flatten()).reshape(4, 16, 2561)
    torch.testing.assert_close(selected["hidden"], F.linear(native_extra.flatten(0, 1),
        module.native.successor_projection.weight), rtol=3e-5, atol=3e-6)
    assert len(captures["native"]) == 2
    assert all(value.shape == (1, 4, 2561) for value in captures["native"])
    # Bucket row 1 is repeated even though current token 0 has never been seen.
    assert native_extra[:, 0, -1].tolist() == [0, 0, 0, 0]
    torch.testing.assert_close(native_extra[0, 0, :-1], source.output_embeddings[0, 1])
    # The untouched second native head still has first-write input features.
    assert native_extra[:, 1, -1].tolist() == [1, 1, 1, 0]
    # Repeated token 0 at t=0 and t=2 uses the SAME pre-block first-write count.
    assert captures["unigram"][0][:, -1].tolist() == [1, 0, 1, 0]
    torch.testing.assert_close(captures["unigram"][0][1, :-1], source.output_embeddings[0, 2])
    assert native.counts.tolist() == [3] and unigram.counts.tolist() == [2]
    assert ids.tolist() == [[0, 1, 0, 3]]
    contract = module.contract()["successor"]
    assert "physical" in contract["native_count_namespace"]
    assert "token ID" in contract["unigram_count_namespace"]
    assert not contract["exact_v75_isomorphism"]


def test_headed_successor_factorization_matches_dense_gradients_without_saving_repeated_raw_inputs():
    torch.manual_seed(81)
    mask = torch.tensor([[False, True, True, True, False, True, True],
                         [False, True, True, True, True, True, False]])
    observation = SourceSuccessorObservation(torch.randn(2, 7, 2560), torch.randn(2, 7, 2560), mask)
    b, t, _ = mask[..., None].expand(2, 7, 16).nonzero().unbind(1)
    counts = torch.arange(len(b)) % 3
    projection = torch.nn.Linear(2561, 256, bias=False)
    reference = copy.deepcopy(projection)
    saved = []
    def pack(value):
        saved.append((tuple(value.shape), value.numel()))
        return value
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        actual = project_headed_successors(observation, projection, b, t, counts)
    expected = reference(event_successor_features(observation, b, t, counts))
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
    cotangent = torch.randn_like(actual)
    (actual * cotangent).sum().backward()
    (expected * cotangent).sum().backward()
    torch.testing.assert_close(projection.weight.grad, reference.weight.grad, rtol=5e-4, atol=3e-5)
    raw_saved = [size for shape, size in saved if len(shape) == 2 and shape[-1] == 2561]
    assert raw_saved == [2 * 7 * 2561, 2 * 7 * 2561]
    assert sum(raw_saved) < len(b) * 2561


def test_hidden_successor_enters_before_silu_and_only_changes_score_via_capped_target():
    torch.manual_seed(13)
    module = writer(cap="complete_target", cap_shape="tanh")
    reference = copy.deepcopy(module)
    with torch.no_grad():
        for bank in ("native", "unigram"):
            getattr(module, bank).successor_projection.weight.normal_(std=.005)
    reference.load_state_dict(module.state_dict())
    item = fixture()
    ids, observation, features, source, original_features = item
    other_features = features.values.detach().clone().requires_grad_()
    copied = WriterFeatures(other_features, features.context_mask)
    caps = {"native_caps": torch.full((64,), .7), "unigram_caps": torch.full((4,), .9)}
    actual = call(module, item, **caps)
    expected = {}
    for name in ("native", "unigram"):
        bank = getattr(reference, name)
        if name == "native":
            b, t, _ = observation.write_mask[..., None].expand(1, 4, 16).nonzero().unbind(1)
            dense = reference.native_event_features(copied, observation)
            base = observation.base_rows[observation.write_mask].reshape(-1, 160)
        else:
            b, t = observation.write_mask.nonzero().unbind(1)
            dense = reference.unigram_event_features(copied, observation)
            base = dense.new_zeros(len(b), 2560)
        extra = event_successor_features(source, b, t, torch.zeros_like(b))
        raw = bank.target[2](F.silu(bank.target[0](dense) + bank.successor_projection(extra)))
        target = v75_cap(raw, caps[name + "_caps"])
        score = bank.score(torch.cat((dense, base, target - base, dense.new_zeros(len(b), 1)), -1)).squeeze(-1)
        expected[name] = (target, score)
        torch.testing.assert_close(getattr(actual, name).targets, target, rtol=2e-5, atol=2e-7)
        torch.testing.assert_close(getattr(actual, name).scores, score, rtol=2e-5, atol=2e-7)
        assert bank.score[0].in_features == 8 + bank.head_dim + 2 * bank.width + 1
    loss = sum(getattr(actual, n).targets.square().sum() + getattr(actual, n).scores.square().sum()
               for n in ("native", "unigram"))
    loss.backward()
    sum(t.square().sum() + s.square().sum() for t, s in expected.values()).backward()
    torch.testing.assert_close(original_features.grad, other_features.grad, rtol=3e-4, atol=2e-7)
    for name, parameter in module.named_parameters():
        torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[name].grad,
                                   rtol=3e-4, atol=3e-7)


def test_wider_hidden_generates_independent_directions_through_the_mlp_without_bypass():
    module = writer("v75_hidden", hidden=6)
    item = fixture(tokens=((0, 1, 2, 3, 4, 5),))
    ids, observation, features, _, _ = item
    inputs = torch.zeros(1, 6, 2560, requires_grad=True)
    outputs = torch.zeros_like(inputs, requires_grad=True)
    with torch.no_grad():
        inputs[0, 1:6, :5] = torch.eye(5)
        module.unigram.target[0].weight.zero_()
        module.unigram.target[0].bias.zero_()
        module.unigram.target[-1].weight.zero_()
        module.unigram.target[-1].bias.zero_()
        module.unigram.target[-1].weight[:5, :5] = torch.eye(5)
        module.unigram.successor_projection.weight[:5, :5] = torch.eye(5)
    source = SourceSuccessorObservation(inputs, outputs, observation.write_mask)
    item = (ids, observation, features, source, item[-1])
    events = call(module, item)
    torch.testing.assert_close(events.unigram.targets[:5, :5], F.silu(torch.eye(5)), rtol=0, atol=0)
    assert torch.linalg.matrix_rank(events.unigram.targets[:5]) == 5
    assert module.native.successor_path == "hidden"
    assert module.unigram.successor_path == "hidden"
    assert module.native.successor_projection.weight.shape == (6, 2561)
    assert module.unigram.successor_projection.weight.shape == (6, 2561)
    (events.unigram.targets.sum() + events.native.targets.sum()).backward()
    assert module.unigram.successor_projection.weight.grad.count_nonzero() > 0
    assert module.native.successor_projection.weight.grad.count_nonzero() > 0
    assert inputs.grad is None and outputs.grad is None
    assert events.unigram.targets[-1].count_nonzero() == 0
    assert not module.contract()["successor"]["direct_target_bypass"]
    with pytest.raises(ValueError, match="successor mode"):
        SuccessorConfig("wide_residual")


def test_successor_passes_hidden_nonlinearity_then_target_cap_and_score():
    module = writer("v75_hidden", cap="complete_target", cap_shape="tanh", hidden=2)
    item = fixture(tokens=((0, 1),))
    with torch.no_grad():
        module.unigram.target[0].weight.zero_()
        module.unigram.target[0].bias.zero_()
        module.unigram.target[-1].weight.zero_()
        module.unigram.target[-1].weight[0, 0] = 1.
        module.unigram.target[-1].bias.zero_()
        module.unigram.successor_projection.weight[0, -1] = 2.
        module.unigram.score[0].weight.zero_()
        module.unigram.score[0].bias.zero_()
        # First score hidden unit sees capped target minus old at channel zero.
        start = module.feature_dim + module.unigram.head_dim + 2560
        module.unigram.score[0].weight[0, start] = 1.
        module.unigram.score[-1].weight.zero_()
        module.unigram.score[-1].weight[0, 0] = 1.
        module.unigram.score[-1].bias.zero_()
    events = call(module, item, native_caps=torch.ones(32), unigram_caps=torch.ones(2))
    expected = torch.tanh(F.silu(torch.tensor(2.)))
    torch.testing.assert_close(events.unigram.targets[0, 0], expected)
    torch.testing.assert_close(events.unigram.scores[0], F.silu(expected))
    assert events.unigram.targets[1].count_nonzero() == 0


@pytest.mark.parametrize("zero", [False, True])
def test_tanh_target_cap_matches_v75_numeric_values_and_raw_target_gradients(zero):
    module = writer("none", cap="complete_target", cap_shape="tanh")
    item = fixture(tokens=((0, 1),))
    if zero:
        with torch.no_grad():
            module.unigram.target[-1].weight.zero_()
            module.unigram.target[-1].bias.zero_()
    raw_values = []
    def capture(module, args, output):
        output.retain_grad()
        raw_values.append(output)
    handle = module.unigram.target[-1].register_forward_hook(capture)
    caps = torch.tensor([.3, 1.2])
    try:
        events = call(module, item, source=False, native_caps=torch.ones(32), unigram_caps=caps)
    finally:
        handle.remove()
    raw = raw_values[0]
    independent = raw.detach().clone().requires_grad_()
    expected = v75_cap(independent, caps)
    torch.testing.assert_close(events.unigram.targets, expected, rtol=0, atol=0)
    direction = torch.randn_like(expected)
    (events.unigram.targets * direction).sum().backward()
    (expected * direction).sum().backward()
    torch.testing.assert_close(raw.grad, independent.grad, rtol=0, atol=0)
    if zero:
        torch.testing.assert_close(raw.grad, direction, rtol=0, atol=0)


def test_both_bank_event_features_include_learned_head_and_preserve_feature_gradients():
    module = writer("none", uni_head=3)
    _, observation, features, _, original = fixture(writes=((True, False, True, True),))
    native = module.native_event_features(features, observation)
    unigram = module.unigram_event_features(features, observation)
    assert native.shape == (48, 11) and unigram.shape == (3, 11)
    torch.testing.assert_close(native[:, -3:], module.head_embedding.weight.repeat(3, 1))
    torch.testing.assert_close(unigram[:, -3:], module.unigram_head_embedding.weight.expand(3, -1))
    (native.sum() + unigram.sum()).backward()
    torch.testing.assert_close(original.grad[0, [0, 2, 3]], torch.full((3, 8), 17.))
    assert original.grad[0, 1].count_nonzero() == 0
    assert module.head_embedding.weight.grad.count_nonzero() > 0
    assert module.unigram_head_embedding.weight.grad.count_nonzero() > 0
    assert module.unigram.target[0].in_features == 11
    assert module.unigram.score[0].in_features == 11 + 2 * 2560 + 1


def test_contract_identity_covers_successor_cap_shape_and_unigram_head_choices():
    choices = [writer("none"), writer("v75_hidden"), writer("v75_hidden", hidden=6),
               writer("v75_hidden", cap_shape="tanh"), writer("v75_hidden", uni_head=0)]
    assert len({model.contract_sha256 for model in choices}) == len(choices)
    assert len({SuccessorConfig(mode).sha256 for mode in ("none", "v75_hidden")}) == 2
    with pytest.raises(FrozenInstanceError):
        SuccessorConfig().mode = "v75_hidden"
    legacy = choices[-1]
    assert legacy.unigram_head_embedding is None and legacy.unigram.head_dim == 0


@pytest.mark.parametrize("mode", ["v75_hidden"])
def test_missing_or_mismatched_source_observation_fails_and_empty_write_is_valid(mode):
    module, item = writer(mode), fixture()
    with pytest.raises(ValueError, match="source_mask"):
        call(module, item, source=False)
    bad = replace(item[3], source_mask=torch.tensor([[False, True, True, True]]))
    with pytest.raises(ValueError, match="source_mask"):
        call(module, (*item[:3], bad, item[-1]))
    empty = fixture(writes=((False, False, False, False),))
    result = call(module, empty)
    assert result.native.targets.shape == (0, 160) and result.unigram.targets.shape == (0, 2560)
    with pytest.raises(ValueError, match="enabled"):
        call(writer("none"), item)


@pytest.mark.parametrize("case", ["shape", "mask", "nan", "dtype"])
def test_invalid_observation_is_rejected(case):
    inputs, outputs = torch.zeros(1, 2, 2560), torch.zeros(1, 2, 2560)
    mask = torch.ones(1, 2, dtype=torch.bool)
    if case == "shape":
        outputs = outputs[..., :160]
    elif case == "mask":
        mask = mask.long()
    elif case == "nan":
        inputs[0, 0, 0] = float("nan")
    else:
        inputs = inputs.double()
    with pytest.raises(ValueError):
        SourceSuccessorObservation(inputs, outputs, mask)


@pytest.mark.parametrize("mode,width", [("unknown", 2560), ("v75_hidden", 160), ("none", True)])
def test_invalid_successor_configuration_is_rejected(mode, width):
    with pytest.raises(ValueError):
        SuccessorConfig(mode, width)


def test_invalid_cap_shape_and_head_size_are_rejected():
    with pytest.raises(ValueError, match="cap_shape"):
        config(shape="implicit")
    with pytest.raises(ValueError, match="unigram_head_dim"):
        writer(uni_head=-1)
