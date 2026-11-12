"""All native-binding additions joined on a small frozen CPU mcore-shaped model."""
import copy
from dataclasses import asdict

import pytest
import torch
from torch import nn

from looped_delta_ngram.train.qwen38.backend import NativeForwardFrame, NativeTrainingBackend, SourceFraming
from looped_delta_ngram.train.qwen38.fusion import ScopedUnigramFusion, UnigramFusionConfig, UnigramResidualFusion
from looped_delta_ngram.train.qwen38.model_binding import Qwen38ModelBinding, discover_qwen38_modules
from looped_delta_ngram.train.qwen38.native_bridge import NativeSourceEncoder
from looped_delta_ngram.train.qwen38.online import BudgetPopulation, OnlinePolicy
from looped_delta_ngram.train.qwen38.priors import BlockFrequencyBuilder, FrequencyPriorArtifact, PriorContract
from looped_delta_ngram.train.qwen38.retention import (
    RetentionCurriculum, RetentionObservation, RetentionQuery, RetentionStreamRecipe,
    RetentionTask, RetentionUpdateStream, build_retention_update,
)
from looped_delta_ngram.train.qwen38.runner import TrainingSession
from looped_delta_ngram.train.qwen38.state import ActiveRowBank
from looped_delta_ngram.train.qwen38.writer import BankWriterConfig, SourceContextFeatures, TwoBankWriter
from test_qwen38_model_binding import TinyMcore
from test_qwen38_native_bridge import adapter_context


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class Addons(nn.Module):
    """Only trainable additions; the full frozen model is excluded from saving."""
    def __init__(self):
        super().__init__()
        self.features = SourceContextFeatures(input_dim=2560, right_window=1)
        cfg = BankWriterConfig(6, 5, .02, .02, 0., "none")
        self.writer = TwoBankWriter(feature_dim=self.features.feature_dim, native_head_dim=2,
                                    vocab_size=4, native=cfg, unigram=cfg)
        self.fusion = UnigramResidualFusion(UnigramFusionConfig(
            "broadcast", "sigmoid", (.2, .3, .4, .5), None, "float32"))


def curriculum():
    update = build_retention_update(owner_id="continuous-owner", tasks=(
        RetentionTask("a", ((0, 1), (2,))), RetentionTask("b", ((3, 1),))),
        queries=(RetentionQuery("ask-a", "a", (0, 1), (2,)),
                 RetentionQuery("ask-b", "b", (3,), (1, 2))),
        observations=(RetentionObservation("own-a", "a", ("ask-a",)),
                      RetentionObservation("after-b", "b", ("ask-a", "ask-b"))))
    return RetentionCurriculum((update,))


def make_prior(adapter, binding, framing):
    layout = adapter.layout
    contract = PriorContract(model_sha256="1" * 64, tokenizer_sha256="2" * 64,
        corpus_sha256="3" * 64, framing_sha256=framing.sha256,
        address_layout_sha256="4" * 64, write_mask_sha256=framing.write_mask_sha256,
        block_size=128, tail_policy="include", empty_policy="reject",
        native_capacity=layout.row_capacity, head_offsets=layout.head_offsets,
        head_vocab_sizes=layout.head_vocab_sizes, vocab_size=4, padding_token_id=None, alpha=1., beta=1.)
    builder = BlockFrequencyBuilder(contract)
    encoder = NativeSourceEncoder(adapter, binding.output_layer)
    empty = ActiveRowBank.empty(160)
    for tokens in ((0, 1), (2, 3)):
        ids = torch.tensor([[1, *tokens, 2]])
        valid = torch.tensor([[False, True, True, False]])
        frame = NativeForwardFrame(ids, torch.ones_like(valid), valid, None, valid, valid, 0)
        observation = encoder.encode(lambda: binding.source_forward(frame, torch.zeros(1, 4, 2560)),
            input_ids=ids, valid_mask=valid, write_mask=valid, owner_ids=torch.tensor([0]),
            bank=empty, masks=torch.empty(0))
        builder.observe(observation.writer_base(), ids, contract_sha256=contract.sha256,
                        real_lanes=torch.tensor([True]))
    return builder.finish()


def assert_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_tree_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_tree_equal(x, y)
    else:
        assert a == b


def test_actual_native_callbacks_fusion_priors_long_stream_and_resume_form_one_training_path(tmp_path):
    native = pytest.importorskip("delta_ngram.qwen38_native")
    layout = native.Qwen38PLELayout(tuple(4 * i for i in range(16)), (4,) * 16)
    torch.manual_seed(517)
    model = TinyMcore().requires_grad_(False).eval()
    addons = Addons()
    frozen = copy.deepcopy(model.state_dict())
    before = copy.deepcopy(addons.state_dict())
    _, ple, head = discover_qwen38_modules(model)
    framing = SourceFraming((1,), (2,), 2, True)
    data = curriculum()
    recipe = RetentionStreamRecipe(seed=1, order="fixed", exhaustion="cycle")

    def make_session(current, adapter, prior):
        binding = Qwen38ModelBinding(model, ScopedUnigramFusion(ple, current.fusion))
        policy = OnlinePolicy(prior.sha256, (BudgetPopulation("shared", ("native", "unigram"), 2.),))
        def factory(bridge):
            return NativeTrainingBackend(adapter=adapter, output_layer=head, writer=current.writer,
                feature_producer=current.features, policy=policy, prior_probabilities=prior.priors,
                prior_contract_sha256=prior.sha256, framing=framing,
                source_forward=binding.source_forward, query_forward=binding.query_forward,
                fusion_identity="explicit-broadcast-cpu-fixture", execution_topology="single_process", bridge=bridge)
        return TrainingSession(current, torch.optim.AdamW(current.parameters(), lr=.001, foreach=False),
            RetentionUpdateStream(data, recipe), backend_factory=factory,
            manifest={"model": "tiny-mcore-fixture", "prior": prior.sha256, "fusion": current.fusion.contract(),
                      "writer": current.writer.contract(), "framing": framing.contract()},
            backward_mode="streaming", query_batch_size=1, clip_norm=.1, include_cuda_rng=False)

    with adapter_context(ple, layout) as adapter:
        binding = Qwen38ModelBinding(model, ScopedUnigramFusion(ple, addons.fusion))
        prior = make_prior(adapter, binding, framing)
        artifact_path = prior.save(tmp_path / "prior.json")
        prior = FrequencyPriorArtifact.load(artifact_path, expected_contract=prior.contract,
                                             expected_artifact_sha256=prior.sha256)
        assert prior.block_count == 2
        run = make_session(addons, adapter, prior)
        first = run.step()
        assert first.target_count == 4 and first.write_blocks == 3 and first.query_blocks == 3
        path = run.save(tmp_path / "one-long-update.pt")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        assert set(payload["module"]) == set(addons.state_dict())
        assert all(name.startswith(("writer.", "features.", "fusion.")) for name in payload["module"])
        expected = asdict(run.step())
        expected_params = copy.deepcopy(addons.state_dict())
        expected_optimizer = copy.deepcopy(run.optimizer.state_dict())
        expected_rng = torch.get_rng_state()
        assert_tree_equal(model.state_dict(), frozen)
        for prefix in ("writer.native.target.2.weight", "writer.unigram.target.2.weight",
                       "writer.native.score.2.weight", "writer.unigram.score.2.weight",
                       "features.pool_score.weight", "fusion.gate_logits"):
            assert not torch.equal(before[prefix], expected_params[prefix]), prefix
        resumed = make_session(Addons(), adapter, prior)
        resumed.restore(path)
        assert asdict(resumed.step()) == expected
        assert_tree_equal(resumed.module.state_dict(), expected_params)
        assert_tree_equal(resumed.optimizer.state_dict(), expected_optimizer)
        assert torch.equal(torch.get_rng_state(), expected_rng)
        assert not head._forward_pre_hooks
        assert adapter._read.get() is None
        assert all(p.grad is None for p in model.parameters())
    assert not ple._forward_hooks
