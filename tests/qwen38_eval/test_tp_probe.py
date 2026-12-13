"""Exercise the live worker's query validation and delayed residual capture on CPU."""
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from looped_delta_ngram.qwen38.evaluation.live_probe import LiveProbeMixin, decode_probe
from looped_delta_ngram.qwen38.mean_slot.vllm_snapshot import DEFAULT_VOCAB_SIZE
from looped_delta_ngram.qwen38.mean_slot.vllm_worker import MeanSlotVLLMWorkerExtension


class Layer(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.layer_idx = index
        self.mlp_hyper_connection = NS(combine=self.combine)

    def forward(self, values):
        return ((values + self.layer_idx).expand(-1, 4 * 2560), torch.ones(len(values), 2560),
                torch.arange(4).expand(len(values), -1))

    @staticmethod
    def combine(residual, block, injection):
        return residual + (injection.unsqueeze(2) * block.unsqueeze(1)).flatten(1)


class Backbone(nn.Module):
    vocab_size = DEFAULT_VOCAB_SIZE

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(Layer(i) for i in range(48))

    def forward(self, tokens):
        values = torch.tensor(tokens, dtype=torch.float32)[:, None]
        for layer in self.layers:
            layer(values)
        return values.expand(-1, 2560)


class Worker(LiveProbeMixin, MeanSlotVLLMWorkerExtension):
    def __init__(self, prompt, targets=(), rank=0):
        self.rank = rank
        self._live_backbone = Backbone()
        self._live_calls = []
        self._live_ple = NS(ple_embedding=NS(eos_token_id=248046))
        self.model_runner = NS(req_states=NS(num_reqs=0), execute_model_state=None)
        self.ids = prompt + list(targets[:-1])
        slot = NS(snapshot=object())
        self._live_rt = NS(store=NS(active=dict(kind="query", slot="test", snapshot=slot.snapshot,
                                                input_ids=self.ids), slots={"test": slot}, finish=self.finish))
        self.chunks = []

    def finish(self):
        self._live_rt.store.active = None
        return dict(kind="query")

    def _live_check(self):
        pass

    def get_model(self):
        return NS(language_model=NS(compute_logits=self.compute))

    def compute(self, hidden):
        self.chunks.append(hidden[:, 0].tolist())
        if self.rank:
            return None
        logits = torch.full((len(hidden), DEFAULT_VOCAB_SIZE), -1000.)
        logits[:, :12] = 0.
        logits[:, 3] = hidden[:, 0]
        return logits

    def generate(self):
        self._live_calls.append(dict(input_ids=torch.tensor(self.ids), positions=torch.arange(len(self.ids)),
                                     ngram_context=torch.tensor([248046]), native_ids=torch.zeros(1),
                                     query_start_loc=torch.tensor([0, len(self.ids)])))
        self._live_backbone(self.ids)


def test_prompt_last_materializes_all_four_streams_and_unpacks_full_head():
    worker = Worker([2, 4])
    assert worker.mean_slot_probe_begin(2, []) == dict(rank=0)
    worker.generate()
    assert not any(layer._forward_hooks for layer in worker._live_backbone.layers)
    assert not worker._live_backbone._forward_hooks
    assert worker.mean_slot_live_finish()["forward_calls"] == 1
    packet = worker.mean_slot_probe_finish()
    row = decode_probe(packet)
    assert row["prompt_tokens"] == 2 and row["target_tokens"] == 0 and row["nll"] is None
    assert row["layers"].shape == (1, 48, 4 * 2560) and row["layers"].dtype == torch.float32
    assert row["layers"][0, :, ::2560].tolist() == [[4 + i + stream for stream in range(4)] for i in range(48)]
    assert row["head"].shape == (1, 2560) and row["head"].eq(4).all()
    assert row["logits"].shape == (1, DEFAULT_VOCAB_SIZE) and row["logits"][0, 3] == 4
    with pytest.raises(ValueError, match="buffer"):
        decode_probe(dict(packet, logits=packet["logits"][:-1]))
    with pytest.raises(ValueError, match="no active"):
        worker.mean_slot_probe_finish()


@pytest.mark.parametrize("rank", [0, 7])
def test_teacher_forcing_all_ranks_project_identical_chunks_and_only_leader_returns_loss(rank):
    targets = [3, 6] * 16 + [3]
    worker = Worker([7, 4], targets, rank)
    worker.mean_slot_probe_begin(2, targets)
    assert not any(layer._forward_hooks for layer in worker._live_backbone.layers)
    worker.generate()
    worker.mean_slot_live_finish()
    result = worker.mean_slot_probe_finish()
    assert worker.chunks == [[4] + targets[:31], [targets[31]]]
    if rank:
        assert result == dict(rank=rank)
        return
    row = decode_probe(result)
    assert not {"layers", "head", "logits"}.intersection(row)
    assert row["target_tokens"] == len(targets) and row["prompt_tokens"] == 2
    context = torch.tensor([4] + targets[:-1], dtype=torch.float64)
    expected = (context.exp() + 11).log() - context * torch.tensor(targets).eq(3)
    assert row["token_nll"] == pytest.approx(expected.tolist(), abs=1e-6)
    assert row["nll_sum"] == sum(row["token_nll"]) and row["nll"] == row["nll_sum"] / len(targets)


def test_reject_mismatched_suffix_positions_stale_slot_and_leaked_hooks():
    worker = Worker([1, 2], [3, 4])
    with pytest.raises(ValueError, match="suffix"):
        worker.mean_slot_probe_begin(2, [5, 4])
    worker.mean_slot_probe_begin(2, [3, 4])
    with pytest.raises(ValueError, match="fresh"):
        worker.mean_slot_probe_begin(2, [3, 4])
    worker.generate()
    worker._live_calls[0]["positions"] += 1
    with pytest.raises(ValueError, match="position 0"):
        worker.mean_slot_live_finish()
    with pytest.raises(ValueError, match="finished"):
        worker.mean_slot_probe_finish()
    worker = Worker([1, 2])
    worker.mean_slot_probe_begin(2, [])
    worker.generate()
    worker.mean_slot_live_finish()
    worker._live_rt.store.slots["test"].snapshot = object()
    with pytest.raises(ValueError, match="unchanged"):
        worker.mean_slot_probe_finish()
    worker = Worker([1, 2])
    worker.mean_slot_probe_begin(2, [])
    worker._live_backbone.layers[-1].layer_idx = 0
    with pytest.raises(ValueError, match="decoder order"):
        worker.generate()
    assert not any(layer._forward_hooks for layer in worker._live_backbone.layers)
    assert not worker._live_backbone._forward_hooks
