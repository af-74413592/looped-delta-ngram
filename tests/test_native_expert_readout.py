"""Mean-Slot main-card reads through the audited native split adapter on CPU."""
from contextlib import contextmanager
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from looped_delta_ngram.qwen38.mean_slot.expert_code import ExpertBankIndex, ExpertCodeConfig, ExpertCodeIndex
from looped_delta_ngram.qwen38.mean_slot.fusion import UnigramFusionConfig, UnigramResidualFusion
from looped_delta_ngram.qwen38.mean_slot.native_bridge import NativeReadBatch
from looped_delta_ngram.qwen38.mean_slot.online import OnlineReadView
from looped_delta_ngram.qwen38.mean_slot.readout_binding import ScopedMeanSlotReadout
from looped_delta_ngram.qwen38.mean_slot.state import ActiveRowBank, StateCapConfig
from looped_delta_ngram.qwen38.mean_slot.adapter import NativePLEAdapter as adapter_context
from looped_delta_ngram.qwen38.mean_slot.layout import PLELayout
import importlib.util
import os
_ref_path=os.environ.get('NATIVE_REFERENCE_ADAPTER')
if not _ref_path:pytest.skip('native readout fixture requires NATIVE_REFERENCE_ADAPTER',allow_module_level=True)
_spec=importlib.util.spec_from_file_location('readout_fixture_reference',_ref_path)
_ref=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_ref)
FixtureSplitPLE=_ref.FixtureSplitPLE


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@contextmanager
def native_scope():
    layout_type = PLELayout
    layout = layout_type(tuple(range(0, 64, 4)), (4,) * 16)
    ple = FixtureSplitPLE()
    with torch.no_grad():
        # Unit receiver radius for the borrowed token, larger radius on the donor.
        ple.ple_embedding.ngram_embedding.weight.zero_()
        ple.ple_embedding.ngram_embedding.weight[:, 0] = 1.
        ple.ple_embedding.ngram_embedding.weight[0, 0] = 10.
    fusion = UnigramResidualFusion(UnigramFusionConfig("broadcast", "fixed", (1.,) * 4, None, "float32"))
    with adapter_context(ple, layout) as adapter:
        scope = ScopedMeanSlotReadout(adapter, ple, fusion=fusion)
        yield scope
        assert scope._bound.get() is None and not scope._running and scope.precision.delta_provider is None


def memory():
    def bank(width, owners, rows, pairs):
        delta = torch.zeros(len(rows), width)
        delta[:, :2] = torch.tensor(pairs)
        base = torch.zeros_like(delta)
        if width == 160:
            base[:, 0] = 1.
            base[0, 0] = 10.
        return ActiveRowBank(torch.tensor(owners), torch.tensor(rows), delta.requires_grad_(),
                             torch.ones(len(rows), dtype=torch.int64), base)
    native = bank(160, [0, 0, 0, 1], [1, 2, 5, 3], [(3, 4), (.0001, 0), (0, 1), (0, 13)])
    unigram = bank(2560, [0, 0, 1], [0, 1, 2], [(2, 1), (0, 2), (9, 9)])
    return OnlineReadView(native, unigram, torch.tensor([.5, .25, .5, .25], requires_grad=True),
                          torch.tensor([.125, .75, .25], requires_grad=True))


def expert(view, *, threshold=1, previous_hit=False):
    cfg = ExpertCodeConfig(1, 2, 1, threshold, "a" * 64, "b" * 64,
                           only_after_exact_hit=previous_hit)
    def index(bank, codes):
        return ExpertBankIndex(bank.owner_ids, bank.row_ids, torch.tensor(codes).reshape(-1, 1, 1))
    return ExpertCodeIndex(cfg, index(view.native_rows, [1, 0, 0, 1]), index(view.unigram_rows, [1, 0, 1]))


def read(scope, view, *, source=False, inference=False, index=None, ids=(0, 1, 2), mask=(False, True, True), cap=1.):
    ids, mask = torch.tensor([ids]), torch.tensor([mask])
    frame = SimpleNamespace(input_ids=ids, owner_id=0, address_mask=mask, labels=None if source or inference else ids,
                            inference_only=inference)
    hidden = torch.ones(ids.shape[1], 1, 10240)
    packets, unigram = [], []
    scope.precision.delta_observer = lambda packet: packets.append(packet["dense_delta"])
    handle = scope.fusion.register_forward_pre_hook(lambda module, args: unigram.append(args[1]))
    try:
        with torch.set_grad_enabled(not source and not inference):
            binding = NativeReadBatch.base_only(torch.tensor([frame.owner_id]))
            assert binding.adapter_mode == "evidence" and binding.state is None
            expert_options = {} if index is None else {
                "expert_index": index,
                "expert_codes": torch.ones(*ids.shape, 1, 1, dtype=torch.uint16),
                "native_state_cap": StateCapConfig("native_relative", cap),
            }
            with scope.bind(frame, view, **expert_options):
                output, _ = scope.adapter.run_native(
                    lambda: scope.run(lambda: scope.ple_module(hidden, ids), valid_mask=mask,
                                      unigram=torch.full((*ids.shape, 2560), float("nan"))),
                    input_ids=ids, valid_mask=mask, owner_ids=binding.local_owner_ids,
                    mode=binding.adapter_mode, state=binding.state)
            return packets[0].reshape(*ids.shape, 16, 160), unigram[0], output
    finally:
        handle.remove()
        scope.precision.delta_observer = None


def test_source_and_query_read_identical_fp32_exact_rows_and_ignore_templates(monkeypatch):
    from looped_delta_ngram.qwen38.mean_slot import readout_binding
    def unexpected(*args, **kwargs):
        pytest.fail("exact Mean-Slot reads must not select donors or contextual slots")
    monkeypatch.setattr(readout_binding, "select_expert_rows", unexpected)
    view = memory()
    with native_scope() as scope:
        source = read(scope, view, source=True)
        native, unigram, output = read(scope, view)
        for observed, expected in zip((native, unigram, output), source):
            torch.testing.assert_close(observed, expected, atol=0, rtol=0)
        assert native.dtype == torch.float32 and native.count_nonzero() == unigram.count_nonzero() == 1
        assert native[0, 1, 0, 0] == .25 * view.native_rows.delta[1, 0]
        assert (1. + native[0, 1, 0, 0]).bfloat16() == 1.
        assert unigram[0, 1, 1] == 1.5
        (native.sum() + unigram.sum()).backward()
        assert torch.equal(view.native_rows.delta.grad[1], torch.full((160,), .25))
        assert torch.equal(view.unigram_rows.delta.grad[1], torch.full((2560,), .75))
        assert view.native_masks.grad.tolist() == [0., view.native_rows.delta[1, 0].item(), 0., 0.]
        assert view.unigram_masks.grad.tolist() == [0., 2., 0.]


def test_query_rejects_detached_native_ple_output_before_unigram_fusion(monkeypatch):
    view = memory()
    with native_scope() as scope:
        native_forward = scope.ple_module.forward
        def detach_output(*args, **kwargs):
            output = native_forward(*args, **kwargs)
            assert output.requires_grad
            return output.detach()

        def unexpected_fusion(*args, **kwargs):
            pytest.fail("unigram fusion must not conceal the missing native gradient")

        monkeypatch.setattr(scope.ple_module, "forward", detach_output)
        monkeypatch.setattr(scope.fusion, "forward", unexpected_fusion)
        with pytest.raises(RuntimeError, match="native PLE output lost"):
            read(scope, view)


def test_source_reads_exact_rows_while_query_can_borrow_and_project_a_donor():
    view = memory()
    with native_scope() as scope:
        index = expert(view)
        readout_contract, expert_contract = scope.contract(), index.config.contract()
        for field in ("source_read", "expert_fallback"):
            assert readout_contract[field] == expert_contract[field]
        with pytest.raises(ValueError, match="query-only"):
            read(scope, view, source=True, index=index)
        source_native, source_unigram, _ = read(scope, view, source=True)
        assert source_native[0, 1, 0, 0] == .25 * view.native_rows.delta[1, 0]
        assert source_unigram[0, 1, 1] == 1.5
        assert source_native[0, 2].count_nonzero() == source_unigram[0, 2].count_nonzero() == 0

        native, unigram, _ = read(scope, view, index=index)
        torch.testing.assert_close(native[0, 1], source_native[0, 1], rtol=0, atol=0)
        torch.testing.assert_close(unigram[0, 1], source_unigram[0, 1], rtol=0, atol=0)
        assert native[0, 0].count_nonzero() == unigram[0, 0].count_nonzero() == 0
        assert native[0, 1, 0, 0] == .25 * view.native_rows.delta[1, 0]   # exact overrides code mismatch
        torch.testing.assert_close(native[0, 2, 0, :2], torch.tensor([.6, .8]))
        assert native[0, 2, 1:].count_nonzero() == 0                       # no cross-head borrowing
        torch.testing.assert_close(unigram[0, 2, :2], torch.tensor([.25, .125]))
        (native[0, 2, 0, 0] + unigram[0, 2, 1]).backward()
        torch.testing.assert_close(view.native_rows.delta.grad[0, :2], torch.tensor([.128, -.096]))
        assert view.native_rows.delta.grad[1:].count_nonzero() == 0
        assert view.unigram_masks.grad.tolist() == [1., 0., 0.]
        assert view.unigram_rows.delta.grad[0, 1] == .125
        for observed, expected in zip(read(scope, view, index=expert(view, threshold=2)), read(scope, view)):
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)


def test_optional_previous_hit_trigger_stays_in_same_head_and_excludes_template_history():
    view = memory()
    with native_scope() as scope:
        native, unigram, _ = read(scope, view, index=expert(view, previous_hit=True),
                                  ids=(0, 2, 1, 2), mask=(False, True, True, True))
        assert native[0, :2].count_nonzero() == unigram[0, :2].count_nonzero() == 0
        torch.testing.assert_close(native[0, 3, 0, :2], torch.tensor([.6, .8]))
        torch.testing.assert_close(unigram[0, 3, :2], torch.tensor([.25, .125]))


def test_unlabelled_inference_borrows_identically_and_is_traced_as_query():
    view = memory()
    with native_scope() as scope:
        index = expert(view)
        expected = read(scope, view, index=index)
        events = []
        with scope.observe_expert_reads(events.append):
            actual = read(scope, view, inference=True, index=index)
        for observed, value in zip(actual, expected):
            torch.testing.assert_close(observed, value, rtol=0, atol=0)
            assert not observed.requires_grad
        assert events and {event.phase for event in events} == {'query'}
        with pytest.raises(ValueError, match='query-only'):
            read(scope, view, source=True, index=index)


def test_below_receiver_cap_borrowed_native_mask_and_value_retain_gradient():
    view = memory()
    with native_scope() as scope:
        native, _, _ = read(scope, view, index=expert(view), cap=4.)
        torch.testing.assert_close(native[0, 2, 0, :2], torch.tensor([1.5, 2.]))
        native[0, 2, 0, 0].backward()
        assert view.native_masks.grad.tolist() == [3., 0., 0., 0.]
        assert view.native_rows.delta.grad[0, 0] == .5


def test_empty_memory_and_all_template_reads_have_identical_zero_injection():
    empty = OnlineReadView(ActiveRowBank.empty(160), ActiveRowBank.empty(2560),
                           torch.empty(0), torch.empty(0))
    with native_scope() as scope:
        native, unigram, baseline = read(scope, empty, mask=(True, True, True))
        assert native.count_nonzero() == unigram.count_nonzero() == 0
        view = memory()
        for index in (None, expert(view)):
            native, unigram, output = read(scope, view, mask=(False, False, False), index=index)
            assert native.count_nonzero() == unigram.count_nonzero() == 0
            torch.testing.assert_close(output, baseline, rtol=0, atol=0)


def test_validation_observer_counts_every_addressed_miss_and_identifies_the_donor():
    view = memory()
    empty = OnlineReadView(ActiveRowBank.empty(160), ActiveRowBank.empty(2560),
                           torch.empty(0), torch.empty(0))
    with native_scope() as scope:
        events = []
        with scope.observe_expert_reads(events.append):
            read(scope, view, source=True)
            assert events == []
            read(scope, view)
            assert events == []
            read(scope, view, index=expert(view))
            assert {e.phase for e in events} == {"query"}
            assert {e.token_position for e in events} == {1, 2}
            assert {(e.owner_id, e.batch_index) for e in events} == {(0, 0)}
            assert sum(e.outcome != "exact" for e in events) == 32
            assert Counter((e.bank, e.outcome) for e in events) == {
                ("native", "miss"): 30, ("native", "exact"): 1, ("native", "borrowed"): 1,
                ("unigram", "exact"): 1, ("unigram", "borrowed"): 1}
            assert [(e.bank, e.native_head, e.token_id, e.receiver_row, e.selected_row)
                    for e in events if e.outcome == "borrowed"] == [
                        ("unigram", None, 2, 2, 0), ("native", 0, 2, 3, 1)]
            assert all(e.selected_row is None for e in events if e.outcome == "miss")
            events.clear()
            read(scope, view, index=expert(view, threshold=2))
            assert {e.phase for e in events} == {"query"}
            assert Counter(e.outcome for e in events) == {"miss": 32, "exact": 2}
            events.clear()
            read(scope, empty, index=ExpertCodeIndex.empty(expert(view).config))
            assert len(events) == 34 and all(e.outcome == "miss" and e.selected_row is None for e in events)
        events.clear()
        read(scope, view, index=expert(view))
        assert events == []
