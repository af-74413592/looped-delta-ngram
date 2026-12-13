"""The deferred TP writer must preserve raw EMA rows as well as masked reads."""
import torch

from looped_delta_ngram.qwen38.evaluation.live_state import _memory_payload
from looped_delta_ngram.qwen38.evaluation.live_write import _update
from looped_delta_ngram.qwen38.mean_slot.checkpoint import _content_sha256
from looped_delta_ngram.qwen38.mean_slot.layout import PLELayout
from looped_delta_ngram.qwen38.mean_slot.model import MeanSlotAddons
from looped_delta_ngram.qwen38.mean_slot.online import BudgetPopulation, OnlinePolicy
from looped_delta_ngram.qwen38.mean_slot.source_features import SourceFeatures
from looped_delta_ngram.qwen38.mean_slot.state import StateCapConfig, StateCapPolicy
from looped_delta_ngram.qwen38.mean_slot.vllm_live import MeanSlotLiveWriter, TokenUnigramCaps, frame_support_block
from looped_delta_ngram.qwen38.mean_slot.vllm_snapshot import FrozenMeanSlotVLLMSnapshot


@torch.no_grad()
def test_deferred_write_matches_eager_writer_through_repeated_addresses_and_budget_solves():
    gen = torch.Generator().manual_seed(777)
    layout = PLELayout(tuple(range(0, 16 * 64, 64)), (64,) * 16)
    features = SourceFeatures(torch.tril(torch.full((131, 131), .25)), .5, .5,
                              calibration_identity_sha256="1"*64, capture_identity_sha256="2"*64)
    addons = MeanSlotAddons(features, vocab_size=256, accumulation="float32", seed=17)
    for p in addons.writer.parameters():
        if p.numel() > 1 and not p.count_nonzero():
            p.normal_(std=.02, generator=gen)
    addons.writer.unigram.direct_coefficient.fill_(.15)
    priors = {("native", i): .002 for i in range(1, layout.row_capacity + 1)}
    priors.update({("unigram", i): .005 for i in range(256)})
    policy = OnlinePolicy("3"*64, (BudgetPopulation("shared", ("native", "unigram"), .15),),
                          state_caps=StateCapPolicy(native=StateCapConfig("native_relative", .5)))
    writer = MeanSlotLiveWriter(addons=addons.requires_grad_(False).eval(), policy=policy,
                                prior_probabilities=priors, prior_contract_sha256=policy.frequency_contract_sha256,
                                caps_provider=TokenUnigramCaps(priors, c_max=.25, epsilon=.0025),
                                prefix_ids=(250, 251, 252), layout=layout, vocab_size=256)
    expected, actual = writer.empty_memory("cpu"), writer.empty_memory("cpu")
    table = torch.randn(layout.row_capacity, 160, generator=gen, dtype=torch.bfloat16)
    embedding = torch.randn(256, 2560, generator=gen)
    for epoch, body in enumerate(([10, 20, 30, 20, 40], [20, 10, 50], [50, 30, 40, 20])):
        frame = frame_support_block(body, prefix_ids=writer.prefix_ids, vocab_size=256)
        n = frame.total_length
        ids = torch.tensor(frame.input_ids)[None, :, None] % 64 + torch.tensor(layout.head_offsets)
        support = dict(framed=frame, hidden=torch.randn(1, n, 2560, generator=gen, dtype=torch.bfloat16),
                       native_ids=ids, base_embeddings=table[ids].reshape(1, n, 2560))
        attention = torch.randn(1, n, n, generator=gen).tril().masked_fill(
            torch.ones(n, n, dtype=torch.bool).triu(1), -torch.inf).softmax(-1) * 24
        embeddings = embedding[body]
        expected, frozen, _ = writer.apply_support(expected, **support, summed_attention=attention,
                                                  body_input_embeddings=embeddings, epoch=epoch)
        actual = _update(writer, actual, epoch, support, attention, embeddings)
        # Includes both banks, per-address counts, masks, prior caches, exposure ledger and warm-start q.
        assert _content_sha256(_memory_payload(actual)) == _content_sha256(_memory_payload(expected))
        ctl = actual.controllers[0, "shared"]
        assert ctl.ledger.block_count == epoch + 1 and ctl.last_q > 0
        assert ((actual.native.masks > 0) & (actual.native.masks < 1)).any()
        sealed = FrozenMeanSlotVLLMSnapshot.from_online_memory(actual, layout=layout, vocab_size=256)
        assert sealed.content_sha256 == frozen.content_sha256
        assert sealed.native_row_count > 0 and sealed.unigram_row_count > 0
