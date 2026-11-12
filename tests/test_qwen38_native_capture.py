"""CPU observer contracts, with optional real delta-ngram hook integrations.

Tiny PLE fixtures below replace the expensive model/runtime. These tests do
not constitute a full Qwen3.8 native forward or TP/GPU acceptance test.
"""
from contextvars import ContextVar
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from looped_delta_ngram.train.qwen38.native_capture import NativeBaseCollector


class TinyLayout:
    input_dim, row_width = 6, 3

    def physical_rows(self, ids, mask):
        return torch.where(mask[..., None], ids + 1, 0)


class Adapter:
    """Minimal bound-call protocol; no optional package is needed."""

    def __init__(self, dtype=torch.float32, headed=False):
        self.layout, self.backend = TinyLayout(), "fixture-device"
        self._read = ContextVar(f"fixture_read_{id(self)}", default=None)
        self.tokens = torch.tensor([[0, 1, 2], [2, 3, 0]])
        self.ids = torch.stack((self.tokens, self.tokens + 4), -1)
        self.valid = torch.tensor([[True, True, True], [True, True, False]])
        self.owners = torch.tensor([7, 2])
        self.write = torch.tensor([[False, True, True], [False, True, False]])
        self.base = (torch.arange(36).reshape(2, 3, 6).float() / 32).to(dtype)
        if headed:
            self.base = self.base.reshape(2, 3, 2, 3)
        self.delta = (torch.arange(36).reshape_as(self.base).float() / 100).requires_grad_()
        self.calls = 0
        self.fail_after = False
        self.last_overlay_return = None

    def _current(self):
        read = self._read.get()
        if read is None:
            raise RuntimeError("unbound native fixture")
        return read

    def _overlay(self, native_ids, base):
        read = self._current()
        self.calls += 1
        read.capture = SimpleNamespace(
            native_ids=native_ids.detach().clone(),
            physical_rows=self.layout.physical_rows(native_ids, read.valid_mask),
            owner_ids=read.owner_ids, valid_mask=read.valid_mask)
        if read.mode == "evidence":
            value = base.detach()
        else:
            delta = (read.state if isinstance(read.state, torch.Tensor)
                     else read.state.lookup(read.capture.physical_rows)[0])
            value = (base.detach().float() + delta.reshape_as(base)).to(base.dtype)
        self.last_overlay_return = value
        return value

    def compute(self):
        return self._overlay(self.ids, self.base)

    def forward(self):
        value = self.compute()
        if self.fail_after:
            raise RuntimeError("forward failed after lookup")
        self._current().ple_completed = True
        return value

    def run_native(self, call, *, input_ids, valid_mask, owner_ids, mode, state=None):
        if self._read.get() is not None:
            raise RuntimeError("nested native read")
        read = SimpleNamespace(
            input_ids=input_ids.detach().clone(), valid_mask=valid_mask.detach().clone(),
            owner_ids=owner_ids.detach().clone(), mode=mode, state=state,
            capture=None, ple_completed=False)
        token = self._read.set(read)
        try:
            result = call()
            if read.capture is None or not read.ple_completed:
                raise RuntimeError("incomplete native read")
            self.last_native_return = (result, read.capture)
            return self.last_native_return
        finally:
            self._read.reset(token)


def delegate(adapter, mode="query", state=None):
    return lambda: adapter.run_native(
        adapter.forward, input_ids=adapter.tokens, valid_mask=adapter.valid,
        owner_ids=adapter.owners, mode=mode,
        state=adapter.delta if state is None and mode == "query" else state)


class SplitLikePrecision:
    """Reproduce split precision's saved-overlay chain and LIFO restoration."""

    def __init__(self, adapter):
        self.adapter = adapter

    def __enter__(self):
        self.had = "_overlay" in self.adapter.__dict__
        self.previous_instance = self.adapter.__dict__.get("_overlay")
        self.original = self.adapter._overlay
        self.adapter._overlay = self.overlay
        return self

    def overlay(self, ids, base):
        self.original(ids, base)  # Validation/capture; original return is unused.
        self.last_return = base.detach() + 2 * self.adapter.delta.reshape_as(base)
        return self.last_return

    def __exit__(self, *exc):
        if self.had:
            self.adapter._overlay = self.previous_instance
        else:
            del self.adapter._overlay


@pytest.mark.parametrize("headed", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_complete_rows_metadata_masks_and_native_return_identity(headed, dtype):
    adapter = Adapter(dtype, headed)
    original_overlay = adapter._overlay
    with NativeBaseCollector(adapter) as collector:
        native_return, snapshot = collector.run_native(delegate(adapter), write_mask=adapter.write)
        assert native_return is adapter.last_native_return
        assert native_return[0] is adapter.last_overlay_return
        assert adapter.calls == 1
        assert snapshot is collector.last_capture
        assert snapshot.native_dtype == dtype
        assert snapshot.lookup_backend == "fixture-device" and snapshot.mode == "query"
        assert snapshot.base_rows.shape == (2, 3, 2, 3)
        assert snapshot.base_rows.dtype == torch.float32
        assert not snapshot.base_rows.requires_grad and snapshot.base_rows.grad_fn is None
        torch.testing.assert_close(snapshot.base_rows, adapter.base.reshape(2, 3, 2, 3).float())
        assert torch.equal(snapshot.native_ids, adapter.ids)
        assert snapshot.native_ids[0, 0, 0] == 0
        assert snapshot.physical_rows[0, 0, 0] == 1
        assert snapshot.physical_rows[1, 2].count_nonzero() == 0
        assert torch.equal(snapshot.owner_ids, torch.tensor([7, 2]))
        assert torch.equal(snapshot.valid_mask, adapter.valid)
        assert torch.equal(snapshot.write_mask, adapter.write)
        assert not torch.equal(snapshot.write_mask, snapshot.valid_mask)
    assert collector.last_capture is None
    assert adapter._overlay == original_overlay and "_overlay" not in adapter.__dict__


def test_observation_is_independent_and_capture_keeps_native_gradients_exact():
    adapter = Adapter()
    adapter.base.requires_grad_()
    reference = delegate(adapter)()[0]
    expected, = torch.autograd.grad(reference.square().sum(), adapter.delta)
    with NativeBaseCollector(adapter) as collector:
        (output, native_capture), snapshot = collector.run_native(
            delegate(adapter), write_mask=adapter.write)
        actual, = torch.autograd.grad(output.square().sum(), adapter.delta)
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert adapter.base.grad is None
        originals = [tensor.clone() for tensor in (
            snapshot.base_rows, snapshot.native_ids, snapshot.owner_ids,
            snapshot.valid_mask, snapshot.write_mask, snapshot.physical_rows)]
        with torch.no_grad():
            adapter.base.add_(99)
        adapter.ids.add_(1)
        adapter.owners.zero_()
        adapter.valid.zero_()
        adapter.write.zero_()
        native_capture.physical_rows.zero_()
        native_capture.owner_ids.zero_()
        native_capture.valid_mask.zero_()
        for actual_tensor, expected_tensor in zip((
                snapshot.base_rows, snapshot.native_ids, snapshot.owner_ids,
                snapshot.valid_mask, snapshot.write_mask, snapshot.physical_rows), originals):
            assert torch.equal(actual_tensor, expected_tensor)


@pytest.mark.parametrize("capture_outer", [True, False])
def test_both_normal_split_nesting_orders_preserve_output_gradient_and_restore(capture_outer):
    adapter = Adapter()
    original = adapter._overlay
    with SplitLikePrecision(adapter):
        expected = delegate(adapter)()[0]
        expected_gradient, = torch.autograd.grad(expected.sum(), adapter.delta)
    collector, precision = NativeBaseCollector(adapter), SplitLikePrecision(adapter)
    outer, inner = (collector, precision) if capture_outer else (precision, collector)
    before_calls = adapter.calls
    with outer:
        outer_overlay = adapter._overlay
        with inner:
            (output, _), snapshot = collector.run_native(delegate(adapter), write_mask=adapter.write)
            assert output is precision.last_return
            assert adapter.calls == before_calls + 1
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            gradient, = torch.autograd.grad(output.sum(), adapter.delta)
            torch.testing.assert_close(gradient, expected_gradient, rtol=0, atol=0)
            torch.testing.assert_close(snapshot.base_rows.flatten(-2), adapter.base)
        assert adapter._overlay == outer_overlay
    assert adapter._overlay == original and "_overlay" not in adapter.__dict__


def test_out_of_order_close_rejects_without_overwriting_another_hook():
    adapter = Adapter()
    collector = NativeBaseCollector(adapter)
    with collector:
        with SplitLikePrecision(adapter):
            split_hook = adapter._overlay
            with pytest.raises(RuntimeError, match="LIFO"):
                collector.close()
            assert adapter._overlay == split_hook
        collector.run_native(delegate(adapter), write_mask=adapter.write)
    assert "_overlay" not in adapter.__dict__


def test_foreign_early_cleanup_is_detected_without_resurrecting_exited_hook():
    adapter = Adapter()
    precision = SplitLikePrecision(adapter)
    precision.__enter__()
    collector = NativeBaseCollector(adapter)
    collector.__enter__()
    installed = adapter._overlay
    precision.__exit__(None, None, None)  # Incorrect caller order, deliberately.
    displaced = adapter._overlay
    with pytest.raises(RuntimeError, match="LIFO"):
        collector.close()
    assert adapter._overlay == displaced
    # Restore the ownership stack explicitly only to clean this broken fixture.
    adapter._overlay = installed
    collector.close()
    precision.__exit__(None, None, None)


def test_failed_outer_forward_clears_pending_and_previous_success_then_recovers():
    adapter = Adapter()
    with NativeBaseCollector(adapter) as collector:
        collector.run_native(delegate(adapter), write_mask=adapter.write)
        adapter.fail_after = True
        with pytest.raises(RuntimeError, match="after lookup"):
            collector.run_native(delegate(adapter), write_mask=adapter.write)
        assert collector.last_capture is None and collector._request.get() is None
        assert adapter._read.get() is None
        adapter.fail_after = False
        _, observation = collector.run_native(delegate(adapter), write_mask=adapter.write)
        assert observation is collector.last_capture


@pytest.mark.parametrize("bad_delegate", ["none", "twice", "wrong_return", "raises_after_success"])
def test_delegate_must_return_one_complete_native_read(bad_delegate):
    adapter = Adapter()
    with NativeBaseCollector(adapter) as collector:
        def run():
            if bad_delegate == "none":
                return torch.tensor(0), None
            original = delegate(adapter)()
            if bad_delegate == "twice":
                return delegate(adapter)()
            if bad_delegate == "raises_after_success":
                raise RuntimeError("outer model failed")
            return original[0], SimpleNamespace()
        with pytest.raises(RuntimeError):
            collector.run_native(run, write_mask=adapter.write)
        assert collector.last_capture is None and collector._request.get() is None
        collector.run_native(delegate(adapter), write_mask=adapter.write)


@pytest.mark.parametrize("bad_mask", ["absent", "dtype", "shape", "outside_read"])
def test_write_mask_is_explicit_and_must_be_a_subset(bad_mask):
    adapter = Adapter()
    masks = {"absent": None, "dtype": adapter.write.long(),
             "shape": adapter.write[:, :1], "outside_read": torch.ones_like(adapter.write)}
    with NativeBaseCollector(adapter) as collector:
        with pytest.raises(ValueError, match="write_mask"):
            collector.run_native(delegate(adapter), write_mask=masks[bad_mask])
        assert collector.last_capture is None
        _, observation = collector.run_native(
            delegate(adapter, "evidence"), write_mask=torch.zeros_like(adapter.write))
        assert observation.write_mask.count_nonzero() == 0


def test_direct_calls_pass_through_and_instance_hook_restores_even_after_exception():
    adapter = Adapter()
    original = adapter._overlay
    prior_instance = lambda ids, base: original(ids, base)
    adapter._overlay = prior_instance
    with pytest.raises(RuntimeError, match="test failure"):
        with NativeBaseCollector(adapter) as collector:
            result = delegate(adapter)()
            assert result[0] is adapter.last_overlay_return
            assert collector.last_capture is None
            with pytest.raises(RuntimeError, match="already installed"):
                with NativeBaseCollector(adapter):
                    pass
            raise RuntimeError("test failure")
    assert adapter.__dict__["_overlay"] is prior_instance
    assert not hasattr(adapter, NativeBaseCollector._marker)


def test_nested_capture_and_close_during_read_are_rejected_without_poisoning_outer_call():
    adapter = Adapter()
    with NativeBaseCollector(adapter) as collector:
        original_compute = adapter.compute
        def compute():
            with pytest.raises(RuntimeError, match="nested"):
                collector.run_native(delegate(adapter), write_mask=adapter.write)
            with pytest.raises(RuntimeError, match="during a read"):
                collector.close()
            return original_compute()
        adapter.compute = compute
        collector.run_native(delegate(adapter), write_mask=adapter.write)


@pytest.mark.parametrize("host", [False, True])
def test_optional_real_native_adapter_receives_dequantized_complete_lookup(host):
    native_module = pytest.importorskip("delta_ngram.qwen38_adapter")
    layout_module = pytest.importorskip("delta_ngram.qwen38_native")

    class Embedding(nn.Module):
        def __init__(self):
            super().__init__()
            self.cpu_offload, self.ngram_size, self.heads_per_ngram = host, 3, 8
            self.register_buffer("ngram_heads_offsets", torch.arange(16) * 4)
            self.register_buffer("ngram_heads_vocab_sizes", torch.full((16,), 4))
            raw = (torch.arange(64 * 160).reshape(64, 160).float() % 8).to(torch.float8_e4m3fn)
            self.register_buffer("table", (raw.float() * .125).bfloat16())
            self.ngram_embedding = nn.Embedding.from_pretrained(self.table.clone(), freeze=True)

        def _host_lookup(self, native_ids):
            return self.table[native_ids].flatten(-2)

        def forward(self, input_ids):
            native_ids = input_ids[..., None].remainder(4) + self.ngram_heads_offsets
            return (self._host_lookup(native_ids) if self.cpu_offload
                    else self.ngram_embedding(native_ids).flatten(-2))

    class BoundaryPLE(nn.Module):
        # Only the actual adapter boundary is exercised, not the full native PLE.
        hidden_size, hc_count = 2560, 4

        def __init__(self):
            super().__init__()
            self.ple_embedding = Embedding()

        def compute(self, input_ids):
            return self.ple_embedding(input_ids)

        def forward(self, input_ids):
            return self.compute(input_ids)

    ple = BoundaryPLE()
    layout = layout_module.Qwen38PLELayout(tuple(4 * i for i in range(16)), (4,) * 16)
    tokens = torch.tensor([[0, 1, 2], [3, 1, 0]])
    valid = torch.tensor([[True, True, True], [True, True, False]])
    write = torch.tensor([[False, True, True], [False, True, False]])
    with native_module.Qwen38NativePLEAdapter(ple, layout) as adapter:
        def native_call():
            return adapter.run_native(lambda: ple(tokens), input_ids=tokens, valid_mask=valid,
                                      owner_ids=torch.tensor([2, 0]), mode="evidence")
        expected = native_call()[0]
        with NativeBaseCollector(adapter) as collector:
            (output, capture), observation = collector.run_native(native_call, write_mask=write)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(observation.base_rows,
                                   ple.ple_embedding.table[capture.native_ids].float(), rtol=0, atol=0)
        assert observation.lookup_backend == ("host" if host else "device")
        assert observation.native_dtype == torch.bfloat16


@pytest.mark.parametrize("capture_outer", [False, True])
def test_optional_actual_split_precision_keeps_output_and_memory_gradients(capture_outer):
    precision_module = pytest.importorskip("delta_ngram.qwen38_precision")
    batching_module = pytest.importorskip("delta_ngram.batching")
    state_module = pytest.importorskip("delta_ngram.state")
    adapter = Adapter(torch.bfloat16)
    adapter.owners = torch.arange(2)

    class Norm(nn.Module):
        def __init__(self):
            super().__init__()
            self.group_size, self.eps = 6, 1e-6
            self.weight = nn.Parameter(torch.zeros(12, dtype=torch.bfloat16), requires_grad=False)

    class Linear(nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight = nn.Parameter(weight.bfloat16(), requires_grad=False)

        def forward(self, value):
            return torch.nn.functional.linear(value, self.weight), None

    class Embedding(nn.Module):
        def forward(self, ids):
            return adapter._overlay(adapter.ids, adapter.base)

    class PLE(nn.Module):
        hidden_size, hc_count, short_conv_state_len = 6, 2, 2

        def __init__(self):
            super().__init__()
            self.key_proj = Linear(torch.cat((torch.eye(6), torch.eye(6) * .7)))
            self.value_proj = Linear(torch.eye(6) * .4)
            self.norm_key, self.norm_query, self.norm_conv = Norm(), Norm(), Norm()
            self.conv1d = nn.Conv1d(12, 12, 3, groups=12, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                self.conv1d.weight.fill_(.003)
            self.ple_embedding = Embedding()
            self.requires_grad_(False)

        def compute(self, hidden, ids):
            raise AssertionError("test requires actual split precision compute")

    adapter.ple_layer = PLE()
    hidden = torch.arange(72).reshape(2, 3, 12).bfloat16() / 32
    adapter.compute = lambda: adapter.ple_layer.compute(hidden, adapter.tokens)
    values = (torch.arange(48).reshape(16, 3).float() / 1000).requires_grad_()
    states = [state_module.SparseMemoryState(torch.arange(1, 9), value, torch.ones(8))
              for value in values.chunk(2)]
    memory = batching_module.BatchMemoryState.from_states(states, 8)
    with precision_module.Qwen38SplitPLEPrecision(adapter):
        expected = delegate(adapter, state=memory)()[0]
        expected_gradient, = torch.autograd.grad(expected.float().square().sum(), values,
                                                 retain_graph=True)
    collector = NativeBaseCollector(adapter)
    precision = precision_module.Qwen38SplitPLEPrecision(adapter)
    outer, inner = (collector, precision) if capture_outer else (precision, collector)
    prior_compute, prior_overlay = adapter.ple_layer.compute, adapter._overlay
    with outer:
        with inner:
            (output, _), observation = collector.run_native(
                delegate(adapter, state=memory), write_mask=adapter.write)
            actual_gradient, = torch.autograd.grad(output.float().square().sum(), values)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)
            torch.testing.assert_close(observation.base_rows.flatten(-2), adapter.base.float())
    assert adapter._overlay == prior_overlay
    assert adapter.ple_layer.compute == prior_compute
    assert all(parameter.grad is None for parameter in adapter.ple_layer.parameters())
