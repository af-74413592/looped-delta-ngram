"""CPU boundary checks using the real optional native adapter/state classes."""
import builtins
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from looped_delta_ngram.train.qwen38.native_bridge import (
    NativeSourceEncoder, build_native_read_batch,
)
from looped_delta_ngram.train.qwen38.state import ActiveRowBank


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def layout():
    native = pytest.importorskip("delta_ngram.qwen38_native")
    return native.Qwen38PLELayout(tuple(4 * head for head in range(16)), (4,) * 16)


def make_bank(*, requires_grad=True):
    owners = torch.tensor([7, 7, 42, 9001, 9001, 99999])
    rows = torch.tensor([1, 7, 5, 2, 8, 4])
    values = (torch.arange(6 * 160).reshape(6, 160).float() / 1000).requires_grad_(requires_grad)
    counts = torch.arange(1, 7)
    return ActiveRowBank(owners, rows, values, counts, torch.full_like(values, 99.))


class Embedding(nn.Module):
    def __init__(self, host=False):
        super().__init__()
        self.cpu_offload, self.ngram_size, self.heads_per_ngram = host, 3, 8
        self.register_buffer("ngram_heads_offsets", torch.arange(16) * 4)
        self.register_buffer("ngram_heads_vocab_sizes", torch.full((16,), 4))
        table = (torch.arange(64 * 160).reshape(64, 160).float() % 29) / 32
        self.register_buffer("table", table)
        self.ngram_embedding = nn.Embedding.from_pretrained(table.clone(), freeze=True)

    def _host_lookup(self, native_ids):
        return self.table[native_ids].flatten(-2)

    def forward(self, ids):
        native = ids[..., None].remainder(4) + self.ngram_heads_offsets
        return (self._host_lookup(native) if self.cpu_offload else
                self.ngram_embedding(native).flatten(-2))


class BoundaryPLE(nn.Module):
    # An actual adapter integration at its PLE boundary, not a full backbone.
    hidden_size, hc_count = 2560, 4

    def __init__(self, host=False):
        super().__init__()
        self.ple_embedding = Embedding(host)

    def compute(self, ids):
        return self.ple_embedding(ids)

    def forward(self, ids):
        return self.compute(ids)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, hidden_states):
        self.calls += 1
        raise AssertionError("source encoding must stop before the LM head executes")


def adapter_context(ple, layout):
    module = pytest.importorskip("delta_ngram.qwen38_adapter")
    return module.Qwen38NativePLEAdapter(ple, layout)


def test_dense_owner_mapping_and_only_requested_owners_are_exported(layout):
    bank = make_bank()
    owners = torch.tensor([9001, 7, 9001, 42])
    masks = torch.tensor([.2, .4, .6, .8, 1., 0.], requires_grad=True)
    result = build_native_read_batch(bank, masks, owners, layout, detach=False)
    state_module = pytest.importorskip("delta_ngram.state")
    batch_module = pytest.importorskip("delta_ngram.batching")
    assert type(result.state) is batch_module.BatchMemoryState
    assert type(result.state.memory) is state_module.SparseMemoryState
    assert result.owner_keys.tolist() == [7, 42, 9001]
    assert result.local_owner_ids.tolist() == [2, 0, 2, 1]
    assert result.state.batch_size == 3 and result.state.row_capacity == 64
    assert result.state.rows.tolist() == [1, 7, 70, 132, 138]
    assert result.state.counts.dtype == torch.float32
    assert result.state.counts.tolist() == [1., 2., 3., 4., 5.]
    torch.testing.assert_close(result.state.values, bank.delta[:5] * masks[:5, None])
    result.state.values.sum().backward()
    torch.testing.assert_close(bank.delta.grad[:5], masks[:5, None].expand(5, 160))
    assert bank.delta.grad[-1].count_nonzero() == masks.grad[-1].count_nonzero() == 0
    assert result.state.values.grad_fn is not None


def test_detached_source_snapshot_owns_bytes_and_does_not_replace_writer_history(layout):
    bank = make_bank()
    owners = torch.tensor([9001, 7])
    masks = torch.ones(len(bank), requires_grad=True)
    result = build_native_read_batch(bank, masks, owners, layout, detach=True)
    saved = result.state.values.clone()
    saved_rows, saved_counts = result.state.rows.clone(), result.state.counts.clone()
    with torch.no_grad():
        bank.delta.add_(10.)
        masks.zero_()
        bank.row_ids.add_(1)
        bank.counts.add_(100)
        owners.zero_()
    torch.testing.assert_close(result.state.values, saved, rtol=0, atol=0)
    assert torch.equal(result.state.rows, saved_rows)
    assert torch.equal(result.state.counts, saved_counts)
    assert result.owner_ids.tolist() == [9001, 7]
    assert result.state.values.grad_fn is None and not result.state.values.requires_grad
    assert bank.delta.requires_grad and masks.requires_grad


@pytest.mark.parametrize("host", [False, True])
def test_actual_adapter_reads_masks_owner_repeats_and_query_gradients(layout, host):
    ple = BoundaryPLE(host)
    bank = make_bank()
    owners = torch.tensor([9001, 7, 9001, 42])
    masks = torch.tensor([.2, .4, .6, .8, 1., 0.], requires_grad=True)
    ids = torch.tensor([[1, 3, 0], [0, 2, 1], [3, 1, 1], [0, 1, 2]])
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[-1, -1] = False
    binding = build_native_read_batch(bank, masks, owners, layout, detach=False)
    with adapter_context(ple, layout) as adapter:
        actual, capture = adapter.run_native(lambda: ple(ids), input_ids=ids,
            valid_mask=valid, owner_ids=binding.local_owner_ids, mode="query", state=binding.state)
    expected = ple.ple_embedding.table[capture.native_ids].clone()
    for row in range(len(bank)):
        match = ((owners[:, None, None] == bank.owner_ids[row])
                 & (capture.physical_rows == bank.row_ids[row]))
        expected = expected + match[..., None] * bank.delta[row] * masks[row]
    expected = expected.flatten(-2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    weight = torch.arange(actual.numel()).reshape_as(actual).float() / 10000
    actual_grad = torch.autograd.grad((actual * weight).sum(), (bank.delta, masks), retain_graph=True)
    expected_grad = torch.autograd.grad((expected * weight).sum(), (bank.delta, masks))
    for observed, reference in zip(actual_grad, expected_grad):
        torch.testing.assert_close(observed, reference, rtol=1e-6, atol=1e-6)


def test_empty_snapshot_has_no_false_training_gradient_requirement(layout):
    bank = make_bank()
    masks = torch.ones(len(bank), requires_grad=True)
    binding = build_native_read_batch(bank, masks, torch.tensor([1234]), layout, detach=False)
    assert binding.state.values.shape == (0, 160)
    assert not binding.state.values.requires_grad
    ple = BoundaryPLE()
    ids = torch.tensor([[0, 1, 2]])
    with adapter_context(ple, layout) as adapter:
        base, _ = adapter.run_native(lambda: ple(ids), input_ids=ids,
            valid_mask=torch.ones_like(ids, dtype=torch.bool), owner_ids=torch.tensor([0]), mode="evidence")
        query, _ = adapter.run_native(lambda: ple(ids), input_ids=ids,
            valid_mask=torch.ones_like(ids, dtype=torch.bool), owner_ids=binding.local_owner_ids,
            mode="query", state=binding.state)
    torch.testing.assert_close(query, base, rtol=0, atol=0)


@pytest.mark.parametrize("mutation", ["native_zero", "native_overflow", "mask_dtype", "mask_shape", "mask_nan", "mask_range", "owners_dtype", "owners_negative", "owners_empty", "detach_type", "wrong_width"])
def test_bridge_rejects_ambiguous_or_invalid_bindings(layout, mutation):
    bank = make_bank()
    masks, owners, detach = torch.ones(len(bank)), torch.tensor([7]), False
    if mutation == "native_zero":
        bank.row_ids[0] = 0
    elif mutation == "native_overflow":
        bank.row_ids[-1] = 65
    elif mutation == "mask_dtype":
        masks = masks.double()
    elif mutation == "mask_shape":
        masks = masks[:, None]
    elif mutation == "mask_nan":
        masks[0] = float("nan")
    elif mutation == "mask_range":
        masks[0] = 1.1
    elif mutation == "owners_dtype":
        owners = owners.float()
    elif mutation == "owners_negative":
        owners = torch.tensor([-1])
    elif mutation == "owners_empty":
        owners = torch.empty(0, dtype=torch.long)
    elif mutation == "detach_type":
        detach = 1
    elif mutation == "wrong_width":
        bank, masks = ActiveRowBank.empty(2560), torch.empty(0)
    with pytest.raises(ValueError):
        build_native_read_batch(bank, masks, owners, layout, detach=detach)


def test_query_graph_cannot_be_silently_dropped_under_no_grad(layout):
    bank = make_bank()
    with torch.no_grad(), pytest.raises(RuntimeError, match="gradients"):
        build_native_read_batch(bank, torch.ones(len(bank)), torch.tensor([7]), layout, detach=False)


def test_namespace_overflow_and_optional_import_error_are_explicit(layout, monkeypatch):
    huge = SimpleNamespace(input_dim=2560, row_width=160, row_capacity=torch.iinfo(torch.long).max)
    with pytest.raises(ValueError, match="overflow"):
        build_native_read_batch(make_bank(), torch.ones(6), torch.tensor([7, 42]), huge, detach=False)
    original = builtins.__import__
    def blocked(name, *args, **kwargs):
        if name.startswith("delta_ngram"):
            raise ImportError("optional package unavailable")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(ImportError, match="separately installed"):
        build_native_read_batch(make_bank(), torch.ones(6), torch.tensor([7]), layout, detach=False)


@pytest.mark.parametrize("host", [False, True])
def test_source_encoder_uses_prewrite_masked_state_and_crops_only_new_tokens(layout, host):
    ple, head = BoundaryPLE(host), Head()
    bank, masks = make_bank(), torch.tensor([.2, .4, .6, .8, 1., 0.], requires_grad=True)
    owners = torch.tensor([9001, 7])
    ids = torch.tensor([[1, 3, 0], [0, 2, 1]])
    valid = torch.tensor([[True, True, True], [True, True, False]])
    write = torch.tensor([[False, True, True], [False, True, False]])
    before, count_before = bank.delta.clone(), bank.counts.clone()
    with adapter_context(ple, layout) as adapter:
        source = NativeSourceEncoder(adapter, head)
        original_overlay = adapter._overlay
        with torch.no_grad():
            binding = build_native_read_batch(bank, masks, owners, layout, detach=True)
            expected, _ = adapter.run_native(lambda: ple(ids), input_ids=ids,
                valid_mask=valid, owner_ids=binding.local_owner_ids, mode="query", state=binding.state)
        result = source.encode(lambda: head(ple(ids).transpose(0, 1)), input_ids=ids,
            valid_mask=valid, write_mask=write, owner_ids=owners, bank=bank, masks=masks)
        assert adapter._overlay == original_overlay and adapter._read.get() is None
        assert not head._forward_pre_hooks and head.calls == 0
    torch.testing.assert_close(result.hidden, expected, rtol=0, atol=0)
    assert result.hidden.grad_fn is None and not result.hidden.requires_grad
    assert result.owner_ids.tolist() == [9001, 7]
    assert result.base.owner_ids.tolist() == result.local_owner_ids.tolist() == [1, 0]
    assert result.base.mode == "query"
    writer_base = result.writer_base()
    assert writer_base.owner_ids.tolist() == [9001, 7]
    assert writer_base.base_rows is result.base.base_rows
    assert writer_base.physical_rows is result.base.physical_rows
    assert writer_base.write_mask is result.base.write_mask
    assert writer_base.owner_ids.data_ptr() != result.owner_ids.data_ptr()
    torch.testing.assert_close(result.base.base_rows,
        ple.ple_embedding.table[result.base.native_ids], rtol=0, atol=0)
    lanes = result.written_lanes()
    assert [lane.owner_id for lane in lanes] == [9001, 7]
    assert [lane.positions.tolist() for lane in lanes] == [[1, 2], [1]]
    assert [lane.input_ids.tolist() for lane in lanes] == [[3, 0], [2]]
    assert lanes[0].hidden.shape == (2, 2560) and lanes[1].base_rows.shape == (1, 16, 160)
    torch.testing.assert_close(lanes[0].hidden, expected[0, [1, 2]])
    torch.testing.assert_close(bank.delta, before, rtol=0, atol=0)
    assert torch.equal(bank.counts, count_before)
    assert bank.delta.grad is None and masks.grad is None
    # Cropped feature storage stays independent of the full capture.
    first_lane = lanes[0].hidden.clone()
    result.hidden.zero_()
    torch.testing.assert_close(lanes[0].hidden, first_lane, rtol=0, atol=0)


@pytest.mark.parametrize("failure", ["before_ple", "missing_head", "bad_head_shape", "missing_ple", "swallowed_stop"])
def test_source_failure_removes_hooks_and_allows_a_later_valid_call(layout, failure):
    ple, head = BoundaryPLE(), Head()
    bank, masks = make_bank(), torch.ones(6)
    ids, owners = torch.tensor([[0, 1, 2]]), torch.tensor([7])
    valid = torch.ones_like(ids, dtype=torch.bool)
    with adapter_context(ple, layout) as adapter:
        encoder = NativeSourceEncoder(adapter, head)
        original = adapter._overlay
        def broken():
            if failure == "before_ple":
                raise RuntimeError("model failed")
            if failure == "missing_ple":
                return head(torch.zeros(3, 1, 2560))
            value = ple(ids).transpose(0, 1)
            if failure == "missing_head":
                return value
            if failure == "bad_head_shape":
                return head(value[..., :-1])
            try:
                return head(value)
            except Exception:
                return None
        with pytest.raises((RuntimeError, ValueError)):
            encoder.encode(broken, input_ids=ids, valid_mask=valid, write_mask=valid,
                owner_ids=owners, bank=bank, masks=masks)
        assert adapter._overlay == original and adapter._read.get() is None
        assert not head._forward_pre_hooks and not encoder._running
        good = encoder.encode(lambda: head(ple(ids).transpose(0, 1)), input_ids=ids,
            valid_mask=valid, write_mask=valid, owner_ids=owners, bank=bank, masks=masks)
        assert good.hidden.shape == (1, 3, 2560)


def test_empty_write_lanes_and_input_snapshots_are_preserved(layout):
    ple, head = BoundaryPLE(), Head()
    bank, masks = ActiveRowBank.empty(160), torch.empty(0)
    ids, owners = torch.tensor([[0, 1], [2, 3]]), torch.tensor([9, 9])
    valid = torch.ones_like(ids, dtype=torch.bool)
    writes = torch.zeros_like(valid)
    with adapter_context(ple, layout) as adapter:
        result = NativeSourceEncoder(adapter, head).encode(
            lambda: head(ple(ids).transpose(0, 1)), input_ids=ids, valid_mask=valid,
            write_mask=writes, owner_ids=owners, bank=bank, masks=masks)
    ids.zero_()
    owners.zero_()
    assert result.input_ids.tolist() == [[0, 1], [2, 3]]
    assert result.owner_ids.tolist() == [9, 9] and result.local_owner_ids.tolist() == [0, 0]
    assert all(lane.hidden.shape == (0, 2560) for lane in result.written_lanes())


@pytest.mark.parametrize("unrelated_context", ["thread", "fresh_context"])
def test_source_head_hook_ignores_unrelated_execution_context(layout, unrelated_context):
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import Context

    class SharedHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.inputs = []

        def forward(self, value):
            self.inputs.append(value.detach().clone())
            return value + 2

    ple, head = BoundaryPLE(), SharedHead()
    bank, masks = make_bank(), torch.ones(6)
    ids, owners = torch.tensor([[0, 1, 2]]), torch.tensor([7])
    valid = torch.ones_like(ids, dtype=torch.bool)
    unrelated = torch.tensor([3.])
    with adapter_context(ple, layout) as adapter, ThreadPoolExecutor(max_workers=1) as pool:
        encoder = NativeSourceEncoder(adapter, head)

        def source_call():
            if unrelated_context == "thread":
                actual = pool.submit(lambda: head(unrelated)).result()
            else:
                actual = Context().run(lambda: head(unrelated))
            torch.testing.assert_close(actual, unrelated + 2)
            return head(ple(ids).transpose(0, 1))

        result = encoder.encode(source_call, input_ids=ids, valid_mask=valid,
            write_mask=valid, owner_ids=owners, bank=bank, masks=masks)
        assert encoder._request.get() is None and not encoder._running
        assert not head._forward_pre_hooks
    assert len(head.inputs) == 1
    torch.testing.assert_close(head.inputs[0], unrelated)
    assert result.hidden.shape == (1, 3, 2560)


def test_source_head_request_resets_and_preserves_original_exception(layout):
    from looped_delta_ngram.train.qwen38.native_bridge import _HeadReached

    ple, head = BoundaryPLE(), Head()
    bank, masks = make_bank(), torch.ones(6)
    ids, owners = torch.tensor([[0, 1, 2]]), torch.tensor([7])
    valid = torch.ones_like(ids, dtype=torch.bool)
    with adapter_context(ple, layout) as adapter:
        encoder = NativeSourceEncoder(adapter, head)
        for error in (RuntimeError("source failed"), _HeadReached("unrelated stop")):
            def broken():
                ple(ids)
                raise error

            with pytest.raises(type(error)) as raised:
                encoder.encode(broken, input_ids=ids, valid_mask=valid,
                    write_mask=valid, owner_ids=owners, bank=bank, masks=masks)
            assert raised.value is error
            assert encoder._request.get() is None and not encoder._running
            assert not head._forward_pre_hooks and adapter._read.get() is None
        result = encoder.encode(lambda: head(ple(ids).transpose(0, 1)), input_ids=ids,
            valid_mask=valid, write_mask=valid, owner_ids=owners, bank=bank, masks=masks)
        assert result.hidden.shape == (1, 3, 2560)


def test_actual_split_precision_keeps_query_gradients_and_source_capture(layout):
    precision = pytest.importorskip("delta_ngram.qwen38_precision")

    class Linear(nn.Module):
        def __init__(self, outputs):
            super().__init__()
            # A frozen, low-rank CPU fixture avoids a pretrained-model load.
            self.weight = nn.Parameter(torch.full((1, 2560), 1 / 2560,
                dtype=torch.bfloat16).expand(outputs, -1), requires_grad=False)

        def forward(self, value):
            return torch.nn.functional.linear(value, self.weight), None

    class Norm(nn.Module):
        def __init__(self):
            super().__init__()
            self.group_size, self.eps = 2560, 1.e-6
            self.weight = nn.Parameter(torch.zeros(10240, dtype=torch.bfloat16), requires_grad=False)

    class SplitPLE(BoundaryPLE):
        def __init__(self):
            super().__init__()
            self.ple_embedding.to(dtype=torch.bfloat16)
            self.key_proj, self.value_proj = Linear(10240), Linear(2560)
            self.norm_key, self.norm_query, self.norm_conv = Norm(), Norm(), Norm()
            self.short_conv_state_len = 2
            self.conv1d = nn.Conv1d(10240, 10240, 3, groups=10240,
                bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                self.conv1d.weight.fill_(.003)
            self.requires_grad_(False)

        def compute(self, hidden, ids):
            raise AssertionError("actual split-precision context must implement this compute")

        def forward(self, hidden, ids):
            return self.compute(hidden, ids)

    ple, head = SplitPLE(), Head()
    bank, masks = make_bank(), torch.full((6,), .7, requires_grad=True)
    ids, owners = torch.tensor([[0, 2], [1, 3]]), torch.tensor([7, 9001])
    valid = torch.ones_like(ids, dtype=torch.bool)
    hidden = torch.ones(2, 2, 10240, dtype=torch.bfloat16)
    binding = build_native_read_batch(bank, masks, owners, layout, detach=False)
    with adapter_context(ple, layout) as adapter:
        original_compute, original_overlay = ple.compute, adapter._overlay
        with precision.Qwen38SplitPLEPrecision(adapter):
            expected, _ = adapter.run_native(lambda: ple(hidden, ids), input_ids=ids,
                valid_mask=valid, owner_ids=binding.local_owner_ids, mode="query", state=binding.state)
            gradients = torch.autograd.grad(expected.float().sum(), (bank.delta, masks))
            assert all(torch.isfinite(value).all() and torch.count_nonzero(value) for value in gradients)
            source = NativeSourceEncoder(adapter, head).encode(
                lambda: head(ple(hidden, ids).reshape(2, 2, 4, 2560).mean(-2).transpose(0, 1)),
                input_ids=ids, valid_mask=valid, write_mask=valid, owner_ids=owners,
                bank=bank, masks=masks)
            torch.testing.assert_close(source.hidden,
                expected.detach().reshape(2, 2, 4, 2560).mean(-2), rtol=0, atol=0)
            torch.testing.assert_close(source.base.base_rows,
                ple.ple_embedding.table[source.base.native_ids].float(), rtol=0, atol=0)
            assert not source.hidden.requires_grad and head.calls == 0
        assert ple.compute == original_compute and adapter._overlay == original_overlay
