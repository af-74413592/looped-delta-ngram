"""Actual reference adapter boundary -> writer -> native query, CPU only.

BoundaryPLE is an explicitly tiny PLE-boundary fixture, not the full model.
The added unigram is read separately here; no model fusion point is selected.
"""
import pytest
import torch

from looped_delta_ngram.train.qwen38.native_bridge import NativeSourceEncoder, build_native_read_batch
from looped_delta_ngram.train.qwen38.online import BudgetPopulation, OnlineMemory, OnlinePolicy
from looped_delta_ngram.train.qwen38.writer import BankWriterConfig, SourceContextFeatures, TwoBankWriter
from test_qwen38_native_bridge import BoundaryPLE, Head, adapter_context


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("host", [False, True])
def test_prewrite_capture_writer_budget_and_actual_native_query_are_connected(host):
    native = pytest.importorskip("delta_ngram.qwen38_native")
    layout = native.Qwen38PLELayout(tuple(4 * i for i in range(16)), (4,) * 16)
    torch.manual_seed(81)
    ple, head = BoundaryPLE(host), Head()
    features = SourceContextFeatures(input_dim=2560, right_window=2)
    bank_config = BankWriterConfig(8, 6, .03, .02, .1, "none")
    writer = TwoBankWriter(feature_dim=features.feature_dim, native_head_dim=3,
                           vocab_size=4, native=bank_config, unigram=bank_config)
    sha = "d" * 64
    state = OnlineMemory.empty(OnlinePolicy(sha, (BudgetPopulation("shared", ("native", "unigram"), 2.),)))
    owners = torch.tensor([9001, 7])
    ids = torch.tensor([[0, 1, 2], [2, 1, 0]])
    valid = torch.ones_like(ids, dtype=torch.bool)
    writes = torch.tensor([[False, True, True], [True, True, False]])
    priors = {("native", row): .1 for row in range(1, 65)}
    priors.update({("unigram", row): .1 for row in range(4)})
    with adapter_context(ple, layout) as adapter:
        encoder = NativeSourceEncoder(adapter, head)
        for block in range(2):
            old = state
            source = encoder.encode(lambda: head(ple(ids).transpose(0, 1)), input_ids=ids,
                valid_mask=valid, write_mask=writes, owner_ids=owners,
                bank=old.native.rows, masks=old.native.masks)
            assert source.local_owner_ids.tolist() == [1, 0]
            assert not source.hidden.requires_grad
            events = writer(features(source.hidden, source.base.write_mask), source.writer_base(),
                source.input_ids, old.memory, owner_ids=source.owner_ids)
            result = old.apply_block(events, block_indices={9001: block, 7: block},
                prior_probabilities=priors, prior_contract_sha256=sha)
            state = result.state
            assert all(b.projection.bound for b in result.budgets.values())
            assert all(controller.ledger.block_count == block + 1 for controller in state.controllers.values())
            assert old.controllers != state.controllers
            if block == 0:
                first_native, first_token = state.native.rows.delta, state.unigram.rows.delta
                first_native.retain_grad()
                first_token.retain_grad()
                first_source = source.hidden.clone()
            else:
                assert not torch.equal(source.hidden, first_source)  # memory-aware prewrite encoder
        assert head.calls == 0
        view = state.reader_view()
        binding = build_native_read_batch(view.native_rows, view.native_masks, owners, layout, detach=False)
        actual, capture = adapter.run_native(lambda: ple(ids), input_ids=ids,
            valid_mask=valid, owner_ids=binding.local_owner_ids, mode="query", state=binding.state)
        base = ple.ple_embedding.table[capture.native_ids]
        flat_owners = owners[:, None, None].expand_as(capture.physical_rows).reshape(-1)
        flat_rows = capture.physical_rows.reshape(-1)
        expected = view.read_native(flat_owners, flat_rows, base.reshape(-1, 160)).reshape_as(actual)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        token_read = view.read_unigram(owners[:, None].expand_as(ids).flatten(), ids.flatten())
        loss = actual.square().mean() + token_read.square().mean()
        loss.backward()
    assert first_native.grad is not None and bool(first_native.grad.count_nonzero())
    assert first_token.grad is not None and bool(first_token.grad.count_nonzero())
    assert features.pool_score.weight.grad is not None and bool(features.pool_score.weight.grad.count_nonzero())
    for branch in (writer.native, writer.unigram):
        assert bool(branch.target[-1].weight.grad.count_nonzero())
        assert bool(branch.score[-1].weight.grad.count_nonzero())
    assert all(p.grad is None for p in ple.parameters())
