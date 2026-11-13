"""Actual split arithmetic with contextual packets, not a BF16 base overlay."""
import pytest
import torch

from looped_delta_ngram.train.qwen38.read_precision import make_contextual_precision, SPLIT_MARKER, PROTOCOL
from test_qwen38_v75_integration import bound_stack, source, write, query, FixtureMcore


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_source_mixed_and_query_occurrence_enter_one_fp32_packet_with_unchanged_base():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(817)
        model = FixtureMcore()
    with torch.no_grad():
        model.decoder.layers[1].ple.ple_embedding.table.fill_(.25)
        model.decoder.layers[1].ple.ple_embedding.ngram_embedding.weight.fill_(.25)
    with bound_stack(model=model) as (model, addons, adapter, backend, capture):
        ple, precision = adapter.ple_layer, backend.read_scope.precision
        with torch.no_grad():
            addons.writer.native.target[-1].bias.fill_(1e-6)
        state = backend.create_state("owner")
        state, _ = write(backend, state, (0, 1, 2))
        state, _ = write(backend, state, (0, 2, 1))
        packets, bases, routed, reports = [], [], [], []
        precision.delta_observer = packets.append
        precision.observer = reports.append
        handle = ple.key_proj.register_forward_pre_hook(lambda mod, args: bases.append(args[0].detach().clone()))
        gate_handle = addons.native_readout.register_forward_hook(lambda mod, args, out: routed.append(out))
        try:
            _, encoded = source(backend, state, (0, 1, 2))
            packet = packets[-1]
            physical = packet["physical_rows"].flatten()
            owners = torch.full_like(physical, state.owner_id)
            expected = state.memory.native.rows.lookup(owners, physical).delta
            expected = expected * state.memory.native.read_mask(owners, physical)[:, None]
            torch.testing.assert_close(packet["dense_delta"], expected.reshape_as(packet["dense_delta"]), rtol=0, atol=0)
            assert not routed  # Source never invokes the occurrence gate.
            assert torch.equal(encoded[0].observation.base.base_rows.flatten(-2), bases[-1].float())
            with torch.no_grad():
                addons.native_readout.bias_mixed.fill_(-4.)
                addons.native_readout.bias_occurrence.fill_(4.)
                addons.native_readout.tau.fill_(0.)
            result = query(backend, state)
            packet = packets[-1]
            assert packet["dense_delta"].dtype == torch.float32
            torch.testing.assert_close(packet["dense_delta"], routed[-1].reshape_as(packet["dense_delta"]), rtol=0, atol=0)
            base = ple.ple_embedding.table[packet["native_ids"]].flatten(-2)
            assert base.dtype == torch.bfloat16 and torch.equal(bases[-1], base)
            # The old implementation would round this selected signal away
            # before the native projection. The actual split packet preserves it.
            assert torch.equal((base.float() + packet["dense_delta"]).bfloat16(), base)
            assert packet["dense_delta"].count_nonzero() > 0
            assert reports[-1]["key_projection_add"]["changed_fraction_of_nonzero_requested"] > 0
            packet["dense_delta"].retain_grad()
            result.loss_sum.backward()
            assert packet["dense_delta"].grad is not None
            assert packet["dense_delta"].grad.count_nonzero() > 0
            contract = backend.readout_contract["native_precision"]
            assert contract["contextual_protocol"] == PROTOCOL
            assert len(contract["implementation_sha256"]) == len(contract["contextual_implementation_sha256"]) == 64
        finally:
            handle.remove()
            gate_handle.remove()
            precision.delta_observer = precision.observer = None
        assert not hasattr(ple, SPLIT_MARKER)


def test_existing_external_split_is_rejected_and_failure_restores_owned_hooks():
    from delta_ngram.qwen38_precision import Qwen38SplitPLEPrecision
    with bound_stack() as (model, addons, adapter, backend, capture):
        ple, precision = adapter.ple_layer, backend.read_scope.precision
        state = backend.create_state("owner")
        original_compute, original_overlay = ple.compute, adapter._overlay
        with Qwen38SplitPLEPrecision(adapter) as external:
            with pytest.raises(ValueError, match="external split"):
                make_contextual_precision(adapter)
            with pytest.raises(ValueError, match="already installed"):
                query(backend, state)
            assert getattr(ple, SPLIT_MARKER) is external
        assert ple.compute == original_compute and adapter._overlay == original_overlay
        def fail(packet):
            raise RuntimeError("diagnostic failure")
        precision.delta_observer = fail
        with pytest.raises(RuntimeError, match="diagnostic failure"):
            query(backend, state)
        assert ple.compute == original_compute and adapter._overlay == original_overlay
        assert precision.delta_provider is None and not hasattr(ple, SPLIT_MARKER)
        precision.delta_observer = None
        assert torch.isfinite(query(backend, state).loss_sum)


@pytest.mark.parametrize("displace", ["overlay", "marker"])
def test_displaced_hooks_or_marker_fail_without_overwriting_foreign_owner(displace):
    with bound_stack() as (model, addons, adapter, backend, capture):
        ple, precision = adapter.ple_layer, backend.read_scope.precision
        original_compute, original_overlay = ple.compute, adapter._overlay
        foreign = object() if displace == "marker" else lambda *args: None
        precision.delta_provider = lambda ids, base: torch.zeros_like(base.float())
        try:
            with pytest.raises(RuntimeError, match="displaced"):
                with precision:
                    if displace == "marker":
                        setattr(ple, SPLIT_MARKER, foreign)
                    else:
                        adapter._overlay = foreign
            assert ple.compute == original_compute
            if displace == "marker":
                assert getattr(ple, SPLIT_MARKER) is foreign
                delattr(ple, SPLIT_MARKER)
                assert adapter._overlay == original_overlay
            else:
                assert adapter._overlay is foreign
                delattr(adapter, "_overlay")
                assert not hasattr(ple, SPLIT_MARKER)
        finally:
            precision.delta_provider = None
