"""CPU parity, snapshot, fork-patching, and multi-TP worker tests for Qwen3.8 vLLM."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from looped_delta_ngram.qwen38.mean_slot.cli import main as cli_main
from looped_delta_ngram.qwen38.mean_slot.fusion import UnigramFusionConfig, UnigramResidualFusion
from looped_delta_ngram.qwen38.mean_slot.layout import PLELayout
from looped_delta_ngram.qwen38.mean_slot.model import MeanSlotAddons
from looped_delta_ngram.qwen38.mean_slot.online import BudgetPopulation, OnlineMemory, OnlinePolicy
from looped_delta_ngram.qwen38.mean_slot.source_features import SourceFeatures
from looped_delta_ngram.qwen38.mean_slot.split_precision import ple_body_fp32, split_projections
from looped_delta_ngram.qwen38.mean_slot.state import ActiveRowBank, StateCapConfig, StateCapPolicy
from looped_delta_ngram.qwen38.mean_slot.vllm_fork import (
    PATCH_SHA256,
    UPSTREAM_RELEASE,
    patch_vllm_source,
    prepare_vllm_fork,
    verify_vllm_fork,
)
from looped_delta_ngram.qwen38.mean_slot.vllm_live import (
    LIVE_PROTOCOL,
    MeanSlotLiveWriter,
    TokenUnigramCaps,
    assemble_tp_attention_sum,
    frame_support_block,
    qsa_local_head_probabilities,
)
from looped_delta_ngram.qwen38.mean_slot.vllm_ple import (
    BINDING_ENV,
    BINDING_SHA_ENV,
    reset_binding_state_for_tests,
    split_cached_body,
    split_ple_forward,
    write_vllm_binding,
)
from looped_delta_ngram.qwen38.mean_slot.vllm_snapshot import (
    FrozenMeanSlotVLLMSnapshot,
    load_vllm_snapshot,
    save_vllm_snapshot,
)
from looped_delta_ngram.qwen38.mean_slot.vllm_worker import MeanSlotVLLMWorkerExtension


def _test_layout() -> PLELayout:
    sizes = tuple(64 + i for i in range(16))
    offsets = []
    acc = 0
    for sz in sizes:
        offsets.append(acc)
        acc += sz
    return PLELayout(tuple(offsets), sizes)


@pytest.fixture(autouse=True)
def _clean_vllm_binding_env(monkeypatch):
    monkeypatch.delenv(BINDING_ENV, raising=False)
    monkeypatch.delenv(BINDING_SHA_ENV, raising=False)
    reset_binding_state_for_tests()
    yield
    reset_binding_state_for_tests()


class _NormModule(nn.Module):
    def __init__(self, width: int, group_size: int, eps: float = 1e-6):
        super().__init__()
        self.group_size = group_size
        self.eps = eps
        self.weight = nn.Parameter(torch.linspace(-0.05, 0.05, width, dtype=torch.bfloat16), requires_grad=False)


class _DualPLEFixture(nn.Module):
    """Exposes both Megatron (key_proj/value_proj) and vLLM (merged kv_proj + _short_conv) interfaces."""

    def __init__(self, layout: PLELayout, vocab_size: int = 512, eos_token_id: int = 500):
        super().__init__()
        self.layout = layout
        self.vocab_size = vocab_size
        self.layer_idx = 1
        self.ple_dense_layer_id = 0
        self.prefix = "model.layers.1.ple"
        self.hidden_size = 2560
        self.hc_count = 4
        self.short_conv_dilation = 3
        self.short_conv_state_len = 6

        gen = torch.Generator().manual_seed(1234)
        self.base_table = torch.randn((layout.row_capacity, 160), generator=gen, dtype=torch.bfloat16) * 0.2

        kv_weight = torch.randn((12800, 2560), generator=gen, dtype=torch.bfloat16) * (2560 ** -0.5)
        self.kv_proj = nn.Linear(2560, 12800, bias=False, dtype=torch.bfloat16)
        self.kv_proj.weight = nn.Parameter(kv_weight, requires_grad=False)
        self.kv_proj.output_sizes = (10240, 2560)

        self.key_proj = nn.Linear(2560, 10240, bias=False, dtype=torch.bfloat16)
        self.key_proj.weight = nn.Parameter(kv_weight[:10240].clone(), requires_grad=False)
        self.value_proj = nn.Linear(2560, 2560, bias=False, dtype=torch.bfloat16)
        self.value_proj.weight = nn.Parameter(kv_weight[10240:].clone(), requires_grad=False)

        self.norm_key = _NormModule(10240, 2560)
        self.norm_query = _NormModule(10240, 2560)
        self.norm_conv = _NormModule(10240, 2560)

        self.conv1d = nn.Conv1d(10240, 10240, kernel_size=3, groups=10240, dilation=3, padding=0, bias=False, dtype=torch.bfloat16)
        conv_w = torch.randn((10240, 1, 3), generator=gen, dtype=torch.bfloat16) * 0.1
        self.conv1d.weight = nn.Parameter(conv_w, requires_grad=False)
        self.kv_cache = (torch.zeros((2, 10240, 7), dtype=torch.float32),)

        offsets_t = torch.tensor(layout.head_offsets, dtype=torch.long)
        sizes_t = torch.tensor(layout.head_vocab_sizes, dtype=torch.long)

        class _Embedding(nn.Module):
            def __init__(self, outer):
                super().__init__()
                self._outer_ref = (outer,)
                self.embedding_dim = 2560
                self.head_dim = 160
                self.heads_per_ngram = 8
                self.ngram_size = 3
                self.eos_token_id = eos_token_id
                self.register_buffer("ngram_heads_offsets", offsets_t)
                self.register_buffer("ngram_heads_vocab_sizes", sizes_t)

            def compute_ngram_ids(self, input_ids, query_start_loc, ngram_context):
                ids = input_ids.reshape(-1)
                n = ids.shape[0]
                prev1 = torch.empty_like(ids)
                prev2 = torch.empty_like(ids)
                prev1[0] = ngram_context[0, 1]
                prev2[0] = ngram_context[0, 0]
                if n > 1:
                    prev1[1:] = ids[:-1]
                    prev2[1] = ngram_context[0, 1]
                if n > 2:
                    prev2[2:] = ids[:-2]
                cols = []
                for h in range(16):
                    off = int(self.ngram_heads_offsets[h])
                    sz = int(self.ngram_heads_vocab_sizes[h])
                    if h < 8:
                        raw = (prev1 * 131 + ids * (17 + h)) % sz
                    else:
                        raw = (prev2 * 257 + prev1 * 131 + ids * (31 + h)) % sz
                    cols.append(off + raw)
                return torch.stack(cols, dim=-1).to(dtype=torch.long)

            def forward(self, hidden_states, input_ids, query_start_loc, ngram_context):
                nids = self.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
                return self._outer_ref[0].base_table[nids].reshape(input_ids.reshape(-1).shape[0], 2560)

        self.ple_embedding = _Embedding(self)
        self.requires_grad_(False).eval()

    def get_state_dtype(self):
        return (torch.float32,)

    def _dequantize_embeddings(self, embeddings, dtype):
        return embeddings.to(dtype=dtype)

    def _short_conv(self, inputs, residual, outer_residual):
        # Exact FP32 depthwise dilated causal cross-correlation matching depthwise_causal_fp32.
        w = self.conv1d.weight.detach().float()
        dilation = self.short_conv_dilation
        length = inputs.shape[0]
        x = inputs.unsqueeze(0)  # [1, T, C]
        padded = F.pad(x.transpose(1, 2), (self.short_conv_state_len, 0))
        out = padded[..., :length] * w[:, 0, 0][None, :, None]
        for k in range(1, w.shape[-1]):
            off = k * dilation
            out = out + padded[..., off:off + length] * w[:, 0, k][None, :, None]
        conv_act = F.silu(out.transpose(1, 2).squeeze(0))
        residual.add_(conv_act).add_(outer_residual)


def test_two_bank_snapshot_roundtrip_masks_and_guards(tmp_path):
    layout = _test_layout()
    policy = OnlinePolicy(
        "a" * 64,
        (BudgetPopulation("shared", ("native", "unigram"), 34.0),),
        state_caps=StateCapPolicy(native=StateCapConfig("native_relative", 0.5)),
        readout="mean_slot",
    )
    empty_mem = OnlineMemory.empty(policy)
    base_row = torch.full((1, 160), 2.0, dtype=torch.float32)
    nat_bank = ActiveRowBank(
        owner_ids=torch.tensor([0, 0], dtype=torch.long),
        row_ids=torch.tensor([1, 70], dtype=torch.long),
        delta=torch.cat([torch.full((1, 160), 0.25), torch.full((1, 160), 0.5)], dim=0),
        counts=torch.tensor([1, 2], dtype=torch.long),
        base_rows=base_row.expand(2, 160).clone(),
    )
    uni_bank = ActiveRowBank(
        owner_ids=torch.tensor([0, 0], dtype=torch.long),
        row_ids=torch.tensor([7, 42], dtype=torch.long),
        delta=torch.cat([torch.full((1, 2560), -0.125), torch.full((1, 2560), 0.75)], dim=0),
        counts=torch.tensor([1, 1], dtype=torch.long),
        base_rows=torch.zeros((2, 2560), dtype=torch.float32),
    )
    from looped_delta_ngram.qwen38.mean_slot.online import OnlineReadView
    view = OnlineReadView(
        native_rows=nat_bank,
        unigram_rows=uni_bank,
        native_masks=torch.tensor([0.5, 0.0], dtype=torch.float32),  # row 70 zero-masked -> dropped
        unigram_masks=torch.tensor([1.0, 0.25], dtype=torch.float32),
    )
    snap_path = tmp_path / "two_bank.snapshot.pt"
    receipt = save_vllm_snapshot(
        snap_path,
        view=view,
        layout=layout,
        vocab_size=512,
        identity={"world": "w1"},
    )
    assert receipt["native_rows"] == 1
    assert receipt["unigram_rows"] == 2

    loaded = load_vllm_snapshot(
        snap_path,
        expected_sha256=receipt["sha256"],
        expected_identity={"world": "w1"},
        expected_layout=layout,
        expected_vocab_size=512,
    )
    # Query with 3 tokens where token 0 is masked out (e.g., source prefix).
    nids = torch.tensor([layout.head_offsets, [off + 5 for off in layout.head_offsets], layout.head_offsets], dtype=torch.long)
    # Token 0 & 2 hit head 0 native_id=0 -> physical_row=1 (effective 0.5 * 0.25 = 0.125).
    # Token 1 hits head 0 native_id=5 -> physical_row=6 (miss -> 0.0); head 1 off+5=69 -> physical_row=70 (pruned -> 0.0).
    valid = torch.tensor([False, True, True], dtype=torch.bool)
    nat_out = loaded.lookup_native(nids, valid_mask=valid)
    assert nat_out.shape == (3, 2560) and nat_out.dtype == torch.float32
    assert torch.all(nat_out[0] == 0.0)
    assert torch.all(nat_out[1] == 0.0)
    assert torch.allclose(nat_out[2, :160], torch.full((160,), 0.125))
    assert torch.all(nat_out[2, 160:] == 0.0)

    uni_out = loaded.lookup_unigram(torch.tensor([7, 7, 42]), valid_mask=valid)
    assert torch.all(uni_out[0] == 0.0)
    assert torch.allclose(uni_out[1], torch.full((2560,), -0.125))
    assert torch.allclose(uni_out[2], torch.full((2560,), 0.75 * 0.25))

    # Out-of-range native head ID and out-of-range token ID fail cleanly.
    bad_nids = nids.clone()
    bad_nids[0, 0] = layout.head_vocab_sizes[0]  # belongs to head 1, invalid for head 0
    with pytest.raises(ValueError, match="head region"):
        loaded.lookup_native(bad_nids)
    with pytest.raises(ValueError, match="vocabulary"):
        loaded.lookup_unigram(torch.tensor([512]))

    # Wrong SHA256 fails on load.
    with pytest.raises(ValueError, match="SHA256"):
        load_vllm_snapshot(snap_path, expected_sha256="0" * 64)

    # Native state cap check rejects an unprojected residual > 0.5 * ||T0||.
    over_cap_nat = ActiveRowBank(
        owner_ids=torch.tensor([0], dtype=torch.long),
        row_ids=torch.tensor([1], dtype=torch.long),
        delta=torch.full((1, 160), 1.5, dtype=torch.float32),  # > 0.5 * 2.0
        counts=torch.tensor([1], dtype=torch.long),
        base_rows=torch.full((1, 160), 2.0, dtype=torch.float32),
    )
    from looped_delta_ngram.qwen38.mean_slot.controller import BudgetController
    from looped_delta_ngram.qwen38.mean_slot.online import ScoredBank
    over_mem = OnlineMemory(
        policy,
        ScoredBank(over_cap_nat, torch.zeros(1), torch.ones(1), torch.full((1,), 0.1, dtype=torch.float64)),
        empty_mem.unigram,
        {(0, "shared"): BudgetController.empty(contract_sha256="a" * 64, budget=34.0)},
    )
    with pytest.raises(ValueError, match="native_state_cap"):
        FrozenMeanSlotVLLMSnapshot.from_online_memory(over_mem, layout=layout, vocab_size=512)


def test_split_cached_body_matches_megatron_fusion_boundary_bitwise(tmp_path, monkeypatch):
    layout = _test_layout()
    ple = _DualPLEFixture(layout)
    gen = torch.Generator().manual_seed(99)
    tokens = 6
    # Large outer hidden_states (~64.0) + small unigram delta (~0.02) exposes BF16 rounding order!
    hidden = (torch.randn((tokens, 10240), generator=gen, dtype=torch.float32) * 32.0 + 64.0).to(torch.bfloat16)
    input_ids = torch.tensor([3, 7, 11, 7, 19, 42], dtype=torch.long)
    qsl = torch.tensor([0, tokens], dtype=torch.long)
    ctx = torch.tensor([[500, 500]], dtype=torch.long)

    base_2d = ple.ple_embedding(hidden, input_ids, qsl, ctx)
    nids = ple.ple_embedding.compute_ngram_ids(input_ids, qsl, ctx)

    snap = FrozenMeanSlotVLLMSnapshot.from_tensors(
        native_rows=torch.tensor([int(nids[0, 0]) + 1, int(nids[2, 5]) + 1], dtype=torch.long).sort().values,
        native_values=torch.randn((2, 160), generator=gen, dtype=torch.float32) * 0.03,
        unigram_rows=torch.tensor([7, 42], dtype=torch.long),
        unigram_values=torch.randn((2, 2560), generator=gen, dtype=torch.float32) * 0.02,
        layout=layout,
        vocab_size=512,
        identity={"test": "parity"},
    )
    nat_delta = snap.lookup_native(nids)
    uni_delta = snap.lookup_unigram(input_ids)
    fp32_weight = ple.kv_proj.weight.detach().float().clone()

    # 1. vLLM split_cached_body result
    vllm_out = split_cached_body(
        ple, hidden, base_2d, nat_delta, fp32_weight, unigram_delta=uni_delta,
    )

    # 2. Exact Megatron training readout: split_projections -> ple_body_fp32 -> BF16 -> UnigramResidualFusion -> + outer hidden
    base_3d = base_2d.unsqueeze(0)  # [1, T, 2560]
    hidden_3d = hidden.unsqueeze(0)  # [1, T, 10240]
    base_key = ple.key_proj(base_3d)
    base_val = ple.value_proj(base_3d)
    key_3d, val_3d, _, _ = split_projections(base_key, base_val, nat_delta.unsqueeze(0), ple)
    ple_only_bf16 = ple_body_fp32(hidden_3d, key_3d, val_3d, ple).to(torch.bfloat16)  # [1, T, 10240]
    fusion = UnigramResidualFusion(UnigramFusionConfig("broadcast", "fixed", (1.0, 1.0, 1.0, 1.0), None, "float32"))
    # UnigramResidualFusion expects native_output [T, B, 10240], unigram [B, T, 2560], valid_mask [B, T]
    fused_ple_tb = fusion(
        ple_only_bf16.transpose(0, 1),
        uni_delta.unsqueeze(0),
        torch.ones((1, tokens), dtype=torch.bool),
    )
    megatron_out = hidden + fused_ple_tb.squeeze(1)

    assert torch.equal(vllm_out, megatron_out)

    # Verify Tier-A fixed_snapshot end-to-end binding & idle hot-swap RPC.
    snap1_receipt = save_vllm_snapshot(tmp_path / "s1.pt", snapshot=snap)
    empty_snap = FrozenMeanSlotVLLMSnapshot.empty(layout=layout, vocab_size=512, identity={"test": "empty"})
    snap2_receipt = save_vllm_snapshot(tmp_path / "s2.pt", snapshot=empty_snap)
    bind = write_vllm_binding(
        tmp_path / "binding.json",
        layout=layout,
        mode="fixed_snapshot",
        snapshot_path=snap1_receipt["path"],
        snapshot_sha256=snap1_receipt["sha256"],
        allow_idle_replace=True,
        vocab_size=512,
    )
    monkeypatch.setenv(BINDING_ENV, bind["binding_path"])
    monkeypatch.setenv(BINDING_SHA_ENV, bind["binding_sha256"])

    ple.__class__.__name__ = "Qwen4ExpPLELayer"
    try:
        out_bound = split_ple_forward(ple, hidden, input_ids, qsl, ctx)
        assert torch.equal(out_bound, megatron_out)

        class _DummyModel(nn.Module):
            def __init__(self, p):
                super().__init__()
                self.ple = p

        ext = MeanSlotVLLMWorkerExtension()
        ext.rank = 0
        ext.get_model = lambda: _DummyModel(ple)
        ext.model_runner = SimpleNamespace(req_states=SimpleNamespace(num_reqs=0), execute_model_state=None)
        ident1 = ext.mean_slot_vllm_identity()
        assert ident1["native_rows"] == 2 and ident1["unigram_rows"] == 2

        # Busy scheduler blocks hot-swap.
        ext.model_runner.req_states.num_reqs = 1
        with pytest.raises(ValueError, match="active requests"):
            ext.mean_slot_vllm_replace_snapshot(snap2_receipt["path"], snap2_receipt["sha256"])

        ext.model_runner.req_states.num_reqs = 0
        ident2 = ext.mean_slot_vllm_replace_snapshot(snap2_receipt["path"], snap2_receipt["sha256"])
        assert ident2["native_rows"] == 0 and ident2["unigram_rows"] == 0 and ident2["replacement_count"] == 1
    finally:
        ple.__class__.__name__ = "_DualPLEFixture"


def test_prepare_vllm_fork_against_archived_0_30_0_sources(tmp_path):
    default = Path(__file__).resolve().parents[3] / "artifacts/qwen38_a800_forward_20261021/vllm_installed_0_30_0/vllm"
    archived = Path(os.environ.get("QWEN38_VLLM_SOURCE", default))
    ple_rel = "models/qwen4_exp/nvidia/ple_layer.py"
    mod_rel = "models/qwen4_exp/nvidia/model.py"
    if not (archived / ple_rel).is_file():
        pytest.skip("archived vLLM 0.30.0 source snapshot not present in outer workspace")

    # Build a minimal self-contained synthetic site-packages/vllm using the real 0.30.0 target files.
    site_pkgs = tmp_path / "site_packages"
    src_vllm = site_pkgs / "vllm"
    for rel in (ple_rel, mod_rel):
        dst = src_vllm / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw = (archived / rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == PATCH_SHA256[rel]
        dst.write_bytes(raw)
    (src_vllm / "__init__.py").write_text("__version__ = '0.30.0'\n", encoding="utf-8")
    (src_vllm / "_dummy_ext.so").write_bytes(b"\x7fELFstub")
    dist_info = site_pkgs / f"vllm-{UPSTREAM_RELEASE}.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: vllm\nVersion: {UPSTREAM_RELEASE}\n", encoding="utf-8")

    fork_out = tmp_path / "fork_out"
    result = prepare_vllm_fork(src_vllm, fork_out)
    manifest_file = fork_out / "fork_manifest.json"
    assert manifest_file.is_file()
    verified = verify_vllm_fork(manifest_file, fork_out / "vllm/__init__.py")
    assert verified["upstream_release"] == UPSTREAM_RELEASE
    patched_ple = (fork_out / "vllm" / ple_rel).read_text(encoding="utf-8")
    assert "looped_delta_ngram.qwen38.mean_slot.vllm_ple" in patched_ple
    assert "_ldn_mean_slot_split_enabled" in patched_ple

    # Tampering with upstream source SHA is rejected.
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        patch_vllm_source(ple_rel, b"tampered")


def test_qsa_attention_capture_tp_sharding_and_packed_topk_bitwise_parity():
    gen = torch.Generator().manual_seed(2026)
    length, total_q_heads, total_kv_heads, head_dim = 11, 16, 4, 32
    tp_size = 4
    n_layers = 3
    scaling = head_dim ** -0.5

    qs = [torch.randn((length, total_q_heads, head_dim), generator=gen, dtype=torch.bfloat16) for _ in range(n_layers)]
    ks = [torch.randn((length, total_kv_heads, head_dim), generator=gen, dtype=torch.bfloat16) for _ in range(n_layers)]

    # Build a sparse QSA packed top-k buffer [T, W] where later tokens attend to a causal subset (max 4 keys).
    packed_w = 5  # 4 indices + 1 trailing count column
    selected = torch.full((length, packed_w), -1, dtype=torch.int32)
    blocked_ref = torch.ones((length, length), dtype=torch.bool)
    for t in range(length):
        chosen = list(range(max(0, t - 3), t + 1))
        selected[t, -1] = len(chosen)
        for j, idx in enumerate(chosen):
            selected[t, j] = idx
            blocked_ref[t, idx] = False

    # TP=1 reference matching source_features.py NativeAttentionSumCapture._probability_sum
    ref_total = None
    for q_full, k_full in zip(qs, ks):
        q = q_full.permute(1, 0, 2)
        k = k_full.permute(1, 0, 2).repeat_interleave(total_q_heads // total_kv_heads, dim=0)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scaling
        scores = scores.masked_fill(blocked_ref[None, :, :], -torch.inf)
        layer_sum = scores.softmax(-1, dtype=torch.float32).sum(0, keepdim=True)
        ref_total = layer_sum if ref_total is None else ref_total + layer_sum

    # TP=4 sharded capture + Rank-0 head-ordered assembly
    q_per_rank = total_q_heads // tp_size
    kv_per_rank = total_kv_heads // tp_size
    per_rank_layers = []
    for r in range(tp_size):
        rank_obs = []
        for q_full, k_full in zip(qs, ks):
            q_shard = q_full[:, r * q_per_rank:(r + 1) * q_per_rank, :]
            k_shard = k_full[:, r * kv_per_rank:(r + 1) * kv_per_rank, :]
            probs = qsa_local_head_probabilities(q_shard, k_shard, scaling=scaling, selected=selected)
            rank_obs.append(probs)
        per_rank_layers.append(rank_obs)

    assembled = assemble_tp_attention_sum(
        per_rank_layers,
        expected_layers=n_layers,
        expected_total_heads=total_q_heads,
        expected_length=length,
        device="cpu",
    )
    assert torch.equal(assembled, ref_total)

    # Non-causal future key in packed buffer must be rejected.
    bad_selected = selected.clone()
    bad_selected[2, 0] = 3  # future index > t=2
    with pytest.raises(ValueError, match="non-causal"):
        qsa_local_head_probabilities(qs[0][:, :4], ks[0][:, :1], scaling=scaling, selected=bad_selected)


def test_tier_b_multi_tp_live_worker_end_to_end_matches_reference_writer(tmp_path, monkeypatch):
    """Simulate 4 TP workers (with VocabParallelEmbedding & head-sharded QSA) across 2 writes + query + export."""
    layout = _test_layout()
    vocab_size = 256
    tp_size = 4
    prefix_ids = (250, 251, 252)
    eos_id = 255
    total_q_heads, total_kv_heads, head_dim = 8, 4, 16

    bind = write_vllm_binding(
        tmp_path / "live_binding.json",
        layout=layout,
        mode="live",
        vocab_size=vocab_size,
        prefix_ids=prefix_ids,
        slots=("default", "empty"),
    )
    monkeypatch.setenv(BINDING_ENV, bind["binding_path"])
    monkeypatch.setenv(BINDING_SHA_ENV, bind["binding_sha256"])

    # Shared deterministic weights decomposed across 4 TP shards.
    gen = torch.Generator().manual_seed(777)
    full_embed = torch.randn((vocab_size, 2560), generator=gen, dtype=torch.bfloat16) * 0.1
    q_proj_full = [torch.randn((total_q_heads * head_dim, 2560), generator=gen, dtype=torch.bfloat16) * 0.05 for _ in range(2)]
    k_proj_full = [torch.randn((total_kv_heads * head_dim, 2560), generator=gen, dtype=torch.bfloat16) * 0.05 for _ in range(2)]
    out_proj_w = torch.randn((2560, 10240), generator=gen, dtype=torch.bfloat16) * 0.05

    # Build real MeanSlotAddons (8,626,501 params, non-zero output weights so writes are non-trivial!).
    baseline = torch.tril(torch.full((131, 131), 0.25, dtype=torch.float32))
    src_feat = SourceFeatures(
        baseline, 0.5, 0.5,
        calibration_identity_sha256="1" * 64,
        capture_identity_sha256="2" * 64,
    )
    addons = MeanSlotAddons(src_feat, vocab_size=vocab_size, accumulation="float32", seed=17)
    with torch.no_grad():
        for p in addons.writer.parameters():
            if p.numel() > 1 and float(p.abs().max()) == 0.0:
                p.normal_(mean=0.0, std=0.02, generator=gen)
        addons.writer.unigram.direct_coefficient.fill_(0.15)
    addons.requires_grad_(False).eval()

    prior_sha = "3" * 64
    priors = {
        **{("native", r): 0.002 for r in range(1, layout.row_capacity + 1)},
        **{("unigram", u): 0.005 for u in range(vocab_size)},
    }
    policy = OnlinePolicy(
        prior_sha,
        (BudgetPopulation("shared", ("native", "unigram"), 34.0),),
        state_caps=StateCapPolicy(native=StateCapConfig("native_relative", 0.5)),
        readout="mean_slot",
    )
    caps_provider = TokenUnigramCaps(priors, c_max=0.25, epsilon=0.0025)

    live_writer = MeanSlotLiveWriter(
        addons=addons,
        policy=policy,
        prior_probabilities=priors,
        prior_contract_sha256=prior_sha,
        caps_provider=caps_provider,
        prefix_ids=prefix_ids,
        layout=layout,
        vocab_size=vocab_size,
    )

    # Collective bus connecting the 4 simulated TP workers in lockstep.
    bus: dict[str, list] = {}

    class VocabParallelStub(nn.Module):
        def __init__(self, rank: int):
            super().__init__()
            self.rank = rank
            shard = vocab_size // tp_size
            self.lo = rank * shard
            self.hi = (rank + 1) * shard
            self.weight = nn.Parameter(full_embed[self.lo:self.hi].clone(), requires_grad=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            if "embed_sum" in bus:
                return bus["embed_sum"]
            mask = (ids >= self.lo) & (ids < self.hi)
            safe = (ids - self.lo).clamp(0, self.hi - self.lo - 1)
            local = torch.where(mask[:, None], self.weight[safe], torch.zeros((ids.shape[0], 2560), dtype=self.weight.dtype))
            bus.setdefault("embed", [None] * tp_size)[self.rank] = local
            return local

    class Qwen4ExpQSAAttention(nn.Module):
        def __init__(self, rank: int, q_w: torch.Tensor, k_w: torch.Tensor):
            super().__init__()
            q_per = total_q_heads // tp_size
            kv_per = total_kv_heads // tp_size
            self.num_heads = q_per
            self.total_num_heads = total_q_heads
            self.num_kv_heads = kv_per
            self.head_dim = head_dim
            self.scaling = head_dim ** -0.5
            self.q_proj = nn.Linear(2560, q_per * head_dim, bias=False, dtype=torch.bfloat16)
            self.q_proj.weight = nn.Parameter(q_w[rank * q_per * head_dim:(rank + 1) * q_per * head_dim].clone(), requires_grad=False)
            self.k_proj = nn.Linear(2560, kv_per * head_dim, bias=False, dtype=torch.bfloat16)
            self.k_proj.weight = nn.Parameter(k_w[rank * kv_per * head_dim:(rank + 1) * kv_per * head_dim].clone(), requires_grad=False)
            self.topk_indices_buffer = torch.tensor([])

        def _run_qsa(self, projected_qk, positions, query, key, value, output, output_gate):
            output.copy_(query)

        def forward(self, positions, hidden_states):
            t = hidden_states.shape[0]
            q = self.q_proj(hidden_states).view(t, self.num_heads, self.head_dim)
            k = self.k_proj(hidden_states).view(t, self.num_kv_heads, self.head_dim)
            out = torch.empty_like(q)
            self._run_qsa(None, positions, q, k, k, out, None)
            return out.reshape(t, -1)

    class Qwen4ExpDecoderLayer(nn.Module):
        def __init__(self, layer_idx: int, layer_type: str, attn_mod: nn.Module, ple_mod: nn.Module | None = None):
            super().__init__()
            self.layer_idx = layer_idx
            self.layer_type = layer_type
            self.ple = ple_mod
            if layer_type == "full_attention":
                self.self_attn = attn_mod
            else:
                self.linear_attn = attn_mod

    class Qwen4ExpModel(nn.Module):
        def __init__(self, rank: int, ple_mod: nn.Module):
            super().__init__()
            self.embed_tokens = VocabParallelStub(rank)
            gdn_stub = nn.Identity()
            qsa0 = Qwen4ExpQSAAttention(rank, q_proj_full[0], k_proj_full[0])
            qsa1 = Qwen4ExpQSAAttention(rank, q_proj_full[1], k_proj_full[1])
            self.layers = nn.ModuleList([
                Qwen4ExpDecoderLayer(0, "linear_attention", gdn_stub),
                Qwen4ExpDecoderLayer(1, "full_attention", qsa0, ple_mod=ple_mod),
                Qwen4ExpDecoderLayer(2, "full_attention", qsa1),
            ])
            self.down = nn.Linear(10240, 2560, bias=False, dtype=torch.bfloat16)
            self.down.weight = nn.Parameter(out_proj_w.clone(), requires_grad=False)
            self.ple_ref = ple_mod

        def forward(self, input_ids, positions, query_start_loc, ngram_context):
            # Replicated hidden stream from full_embed so all TP workers share identical trunk states.
            h2560 = full_embed[input_ids.reshape(-1)]
            h10240 = h2560.repeat(1, 4)
            h10240 = split_ple_forward(self.ple_ref, h10240, input_ids, query_start_loc, ngram_context)
            cur = self.down(h10240)
            for layer in self.layers:
                if layer.layer_type == "full_attention":
                    _ = layer.self_attn(positions, cur)
            return cur

    class Qwen4ExpPLELayer(_DualPLEFixture):
        pass

    # Create 4 independent TP worker instances with identical base PLE weights (disable_tp=True).
    base_ple_template = Qwen4ExpPLELayer(layout, vocab_size=vocab_size, eos_token_id=eos_id)
    workers: list[MeanSlotVLLMWorkerExtension] = []
    models: list[Qwen4ExpModel] = []
    for r in range(tp_size):
        ple_r = Qwen4ExpPLELayer(layout, vocab_size=vocab_size, eos_token_id=eos_id)
        ple_r.load_state_dict(base_ple_template.state_dict(), strict=True)
        ple_r.base_table = base_ple_template.base_table.clone()
        ple_r.requires_grad_(False).eval()
        mod_r = Qwen4ExpModel(r, ple_r)
        mod_r.requires_grad_(False).eval()
        models.append(mod_r)

        w = MeanSlotVLLMWorkerExtension()
        w.rank = r
        w.device = torch.device("cpu")
        w.get_model = lambda m=mod_r: m
        w.model_runner = SimpleNamespace(
            req_states=SimpleNamespace(num_reqs=0),
            execute_model_state=None,
            batch_sharder=None,
        )
        w._injected_tp_world_size = tp_size
        if r == 0:
            w._injected_live_writer = live_writer
        workers.append(w)

    for w in workers:
        init_rep = w.mean_slot_live_initialize()
        assert init_rep["protocol"] == LIVE_PROTOCOL
        assert init_rep["qsa_layer_count"] == 2 and init_rep["qsa_total_heads"] == total_q_heads

    def run_lockstep_commit():
        """Execute mean_slot_live_commit across the 4 in-process TP workers without OS processes."""
        # Step 1: sum VocabParallelStub outputs across all 4 ranks (simulating VocabParallelEmbedding all_reduce).
        bus.pop("embed_sum", None)
        framed = workers[0]._pending_support["framed"]
        body_ids = torch.tensor(list(framed.body_tokens), dtype=torch.long)
        sharded_embs = [m.embed_tokens(body_ids) for m in models]
        bus["embed_sum"] = sum(sharded_embs)
        all_qsa = [
            [workers[r]._pending_support["qsa_probs"][li].clone() for r in range(tp_size)]
            for li in range(2)
        ]
        shared_box = {}
        results = []
        try:
            for r, w in enumerate(workers):
                qsa_iter = iter(all_qsa)
                w._tp_all_gather_qsa_layer = lambda local_p, _it=qsa_iter: next(_it)
                if r == 0:
                    w._tp_broadcast_object = lambda val: shared_box.setdefault("hdr", val)
                    t_list = []
                    w._tp_broadcast_tensor = lambda t: (t_list.append(t.clone()), t)[1]
                    shared_box["tensors"] = t_list
                else:
                    w._tp_broadcast_object = lambda val: shared_box["hdr"]
                    t_iter = iter(shared_box["tensors"])
                    w._tp_broadcast_tensor = lambda t, _ti=t_iter: t.copy_(next(_ti))
                w._tp_all_gather_objects = lambda obj: [obj] * tp_size
                results.append(w.mean_slot_live_commit())
        finally:
            bus.pop("embed_sum", None)
        assert all(res["content_sha256"] == results[0]["content_sha256"] for res in results)
        assert all(res["identity_sha256"] == results[0]["identity_sha256"] for res in results)
        return results[0]

    # Write 2 sequential blocks into "default" slot, reading evolving memory on block 2!
    blocks = [[10, 20, 30, 40, 20, 50], [20, 30, 60, 70, 80]]
    ref_writer = MeanSlotLiveWriter(
        addons=addons,
        policy=policy,
        prior_probabilities=priors,
        prior_contract_sha256=prior_sha,
        caps_provider=caps_provider,
        prefix_ids=prefix_ids,
        layout=layout,
        vocab_size=vocab_size,
    )
    ref_mem = ref_writer.empty_memory("cpu")
    ref_snap = None

    for epoch, body in enumerate(blocks):
        frame_info = workers[0].mean_slot_live_frame_support(body)
        full_ids = frame_info["input_ids"]
        assert full_ids[:3] == list(prefix_ids)

        for w in workers:
            w.mean_slot_live_begin("default", "support", f"req-{epoch}", epoch, full_ids)

        ids_t = torch.tensor(full_ids, dtype=torch.long)
        pos_t = torch.arange(len(full_ids), dtype=torch.long)
        qsl_t = torch.tensor([0, len(full_ids)], dtype=torch.long)
        ctx_t = torch.tensor([[eos_id, eos_id]], dtype=torch.long)

        # Verify prefix tokens (first 3 positions) receive zero native/unigram delta during support!
        if epoch == 1:
            nids_check = models[0].ple_ref.ple_embedding.compute_ngram_ids(ids_t, qsl_t, ctx_t)
            nd_chk, ud_chk = workers[0]._live_rt.store.lookup(ids_t, nids_check)
            assert torch.all(nd_chk[:3] == 0.0) and torch.all(ud_chk[:3] == 0.0)

        h_outs = [m(ids_t, pos_t, qsl_t, ctx_t) for m in models]
        for w in workers:
            w.mean_slot_live_finish()
        committed = run_lockstep_commit()
        assert committed["epoch"] == epoch + 1
        assert committed["native_rows"] > 0 and committed["unigram_rows"] > 0

        # Single-process TP=1 reference update from identical inputs:
        framed_ref = frame_support_block(body, prefix_ids=prefix_ids, vocab_size=vocab_size)
        nids_ref = models[0].ple_ref.ple_embedding.compute_ngram_ids(ids_t, qsl_t, ctx_t)
        base_ref = models[0].ple_ref.ple_embedding(torch.zeros((len(full_ids), 10240), dtype=torch.bfloat16), ids_t, qsl_t, ctx_t)
        attn_total = None
        for q_w, k_w in zip(q_proj_full, k_proj_full):
            q = F.linear(h_outs[0], q_w).view(len(full_ids), total_q_heads, head_dim)
            k = F.linear(h_outs[0], k_w).view(len(full_ids), total_kv_heads, head_dim)
            probs = qsa_local_head_probabilities(q, k, scaling=head_dim ** -0.5)
            s = probs.sum(dim=0, keepdim=True)
            attn_total = s if attn_total is None else attn_total + s
        ref_mem, ref_snap, _ = ref_writer.apply_support(
            ref_mem,
            framed=framed_ref,
            hidden=h_outs[0].unsqueeze(0),
            native_ids=nids_ref.unsqueeze(0),
            base_embeddings=base_ref.unsqueeze(0),
            summed_attention=attn_total,
            body_input_embeddings=full_embed[torch.tensor(body, dtype=torch.long)].float(),
            slot_name="default",
            epoch=epoch,
        )
        assert committed["content_sha256"] == ref_snap.content_sha256

    # Run a read-only "query" request across all 4 TP workers and confirm state hash invariance.
    before_sha = workers[0]._live_rt.store.slots["default"].identity_sha256
    q_tokens = [20, 30, 90, 91]
    for w in workers:
        w.mean_slot_live_begin("default", "query", "q-1", 2, q_tokens)
    q_outs = [
        m(
            torch.tensor(q_tokens, dtype=torch.long),
            torch.arange(len(q_tokens), dtype=torch.long),
            torch.tensor([0, len(q_tokens)], dtype=torch.long),
            torch.tensor([[eos_id, eos_id]], dtype=torch.long),
        )
        for m in models
    ]
    assert all(torch.equal(q_outs[0], qo) for qo in q_outs[1:])
    for w in workers:
        fin = w.mean_slot_live_finish()
        assert fin["kind"] == "query" and fin["epoch"] == 2
        assert w._live_rt.store.slots["default"].identity_sha256 == before_sha

    # Export Tier-B live slot to a Tier-A snapshot file, reset slot, and reload snapshot!
    exported_path = str(tmp_path / "exported_from_live.pt")
    workers[0]._tp_all_gather_objects = lambda obj: [obj] * tp_size
    workers[0]._tp_broadcast_object = lambda val: val
    exp_receipt = workers[0].mean_slot_live_export_snapshot("default", exported_path)
    assert exp_receipt["content_sha256"] == ref_snap.content_sha256

    for w in workers:
        w._tp_all_gather_objects = lambda obj: [obj] * tp_size
        rst = w.mean_slot_live_reset_slot("default")
        assert rst["epoch"] == 0 and rst["native_rows"] == 0

    for w in workers:
        loaded_rep = w.mean_slot_live_load_snapshot("default", exported_path, exp_receipt["sha256"], epoch=2)
        assert loaded_rep["content_sha256"] == ref_snap.content_sha256
        assert loaded_rep["readonly_until_reset"] is True

    # Imported effective snapshot blocks accidental incremental support writes until reset_slot().
    with pytest.raises(ValueError, match="read-only"):
        workers[0].mean_slot_live_begin("default", "support", "illegal-write", 2, full_ids)
    with pytest.raises(ValueError, match="read-only"):
        workers[0].mean_slot_live_begin("empty", "support", "illegal-empty", 0, full_ids)


def test_cli_export_empty_vllm_snapshot(tmp_path):
    layout = _test_layout()
    cal_dir = tmp_path / "cal"
    cal_dir.mkdir()
    (cal_dir / "calibration.json").write_text(
        json.dumps({
            "prior": {
                "contract": {
                    "head_offsets": list(layout.head_offsets),
                    "head_vocab_sizes": list(layout.head_vocab_sizes),
                    "vocab_size": 248320,
                }
            }
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "empty_out"
    res = cli_main([
        "export-vllm-snapshot",
        "--calibration", str(cal_dir),
        "--empty",
        "--allow-idle-replace",
        "--out", str(out_dir),
    ])
    assert Path(res["path"]).is_file()
    assert Path(res["binding_path"]).is_file()
    assert res["native_rows"] == 0 and res["unigram_rows"] == 0


def test_snapshot_owner_inference_masked_sentinels_and_integer_rows(tmp_path):
    from looped_delta_ngram.qwen38.mean_slot.writer import BankWriteEvents, TwoBankWriteEvents

    layout = _test_layout()
    contract = "a" * 64
    policy = OnlinePolicy(contract, (BudgetPopulation("shared", ("native", "unigram"), 34.0),))

    # Build a single-owner memory belonging to owner_id=1 (non-zero owner).
    owner1 = torch.tensor([1], dtype=torch.long)
    events1 = TwoBankWriteEvents(
        owner1,
        BankWriteEvents("native", owner1, torch.tensor([1]), torch.ones(1, 160), torch.ones(1), torch.full((1, 160), 0.5)),
        BankWriteEvents("unigram", owner1, torch.tensor([7]), torch.ones(1, 2560), torch.ones(1), torch.zeros(1, 2560)),
    )
    mem1 = OnlineMemory.empty(policy).apply_block(
        events1,
        block_indices={1: 0},
        prior_probabilities={("native", 1): 0.1, ("unigram", 7): 0.1},
        prior_contract_sha256=contract,
    ).state

    # Default export infers the unique non-zero owner instead of silently writing an empty snapshot.
    auto_receipt = save_vllm_snapshot(tmp_path / "auto_owner.pt", memory=mem1, layout=layout, vocab_size=512)
    assert auto_receipt["native_rows"] == 1 and auto_receipt["unigram_rows"] == 1

    # Explicitly requesting an absent owner fails loudly.
    with pytest.raises(ValueError, match="absent from non-empty memory owners"):
        save_vllm_snapshot(tmp_path / "wrong_owner.pt", memory=mem1, layout=layout, vocab_size=512, source_owner_id=0)

    # Multi-owner memory requires explicit source_owner_id.
    owner2 = torch.tensor([2], dtype=torch.long)
    events2 = TwoBankWriteEvents(
        owner2,
        BankWriteEvents("native", owner2, torch.tensor([1]), torch.ones(1, 160), torch.ones(1), torch.full((1, 160), 0.5)),
        BankWriteEvents("unigram", owner2, torch.tensor([7]), torch.ones(1, 2560), torch.ones(1), torch.zeros(1, 2560)),
    )
    mem12 = mem1.apply_block(
        events2,
        block_indices={2: 0},
        prior_probabilities={("native", 1): 0.1, ("unigram", 7): 0.1},
        prior_contract_sha256=contract,
    ).state
    with pytest.raises(ValueError, match="explicit source_owner_id"):
        save_vllm_snapshot(tmp_path / "ambig_owner.pt", memory=mem12, layout=layout, vocab_size=512)

    # Non-integer float row IDs are rejected rather than truncated.
    with pytest.raises(ValueError, match="integer tensors"):
        FrozenMeanSlotVLLMSnapshot.from_tensors(
            native_rows=torch.tensor([1.75]),
            native_values=torch.zeros((1, 160), dtype=torch.float32),
            unigram_rows=torch.empty(0, dtype=torch.long),
            unigram_values=torch.empty((0, 2560), dtype=torch.float32),
            layout=layout,
            vocab_size=512,
        )

    # Masked-out sentinel IDs (e.g. 0 on head>0 or -1 token ID) are ignored on valid_mask=False positions.
    loaded = load_vllm_snapshot(tmp_path / "auto_owner.pt", expected_sha256=auto_receipt["sha256"])
    nids = torch.tensor([layout.head_offsets, layout.head_offsets], dtype=torch.long)
    nids[0] = 0  # invalid for heads 1..15, but masked out
    valid = torch.tensor([False, True], dtype=torch.bool)
    nat_out = loaded.lookup_native(nids, valid_mask=valid)
    assert torch.all(nat_out[0] == 0.0) and float(nat_out[1, 0]) != 0.0
    uni_out = loaded.lookup_unigram(torch.tensor([-1, 7], dtype=torch.long), valid_mask=valid)
    assert torch.all(uni_out[0] == 0.0) and float(uni_out[1, 0]) == 1.0


def test_prefix_caching_guard_and_live_runner_edge_cases(tmp_path, monkeypatch):
    layout = _test_layout()
    vocab_size = 128
    eos_id = 127
    prefix_ids = (120, 121, 122)

    # 1. Tier-A swap rejects enable_prefix_caching=True.
    empty_snap = FrozenMeanSlotVLLMSnapshot.empty(layout=layout, vocab_size=vocab_size)
    s1 = save_vllm_snapshot(tmp_path / "s1.pt", snapshot=empty_snap)
    s2 = save_vllm_snapshot(tmp_path / "s2.pt", snapshot=empty_snap)
    bind_a = write_vllm_binding(
        tmp_path / "bind_a.json",
        layout=layout,
        mode="fixed_snapshot",
        snapshot_path=s1["path"],
        snapshot_sha256=s1["sha256"],
        allow_idle_replace=True,
        vocab_size=vocab_size,
    )
    monkeypatch.setenv(BINDING_ENV, bind_a["binding_path"])
    monkeypatch.setenv(BINDING_SHA_ENV, bind_a["binding_sha256"])

    class Qwen4ExpPLELayer(_DualPLEFixture):
        pass

    ple_a = Qwen4ExpPLELayer(layout, vocab_size=vocab_size, eos_token_id=eos_id)
    ext_a = MeanSlotVLLMWorkerExtension()
    ext_a.rank = 0
    ext_a.get_model = lambda: ple_a
    ext_a.model_runner = SimpleNamespace(
        req_states=SimpleNamespace(num_reqs=0),
        execute_model_state=None,
        cache_config=SimpleNamespace(enable_prefix_caching=True),
    )
    with pytest.raises(ValueError, match="enable_prefix_caching=False"):
        ext_a.mean_slot_vllm_replace_snapshot(s2["path"], s2["sha256"])
    ext_a.model_runner.cache_config.enable_prefix_caching = False
    assert ext_a.mean_slot_vllm_replace_snapshot(s2["path"], s2["sha256"])["replacement_count"] == 1

    # 2. Tier-B live worker: padded query_start_loc, 3D M-RoPE positions, multi-step decode,
    #    corrupted sparse QSA rejection, and retryable commit after broadcast transport failure.
    reset_binding_state_for_tests()
    bind_b = write_vllm_binding(
        tmp_path / "bind_b.json",
        layout=layout,
        mode="live",
        vocab_size=vocab_size,
        prefix_ids=prefix_ids,
        slots=("default", "empty"),
    )
    monkeypatch.setenv(BINDING_ENV, bind_b["binding_path"])
    monkeypatch.setenv(BINDING_SHA_ENV, bind_b["binding_sha256"])

    gen = torch.Generator().manual_seed(321)
    full_embed = torch.randn((vocab_size, 2560), generator=gen, dtype=torch.bfloat16) * 0.1
    baseline = torch.tril(torch.full((131, 131), 0.25, dtype=torch.float32))
    src_feat = SourceFeatures(baseline, 0.5, 0.5, calibration_identity_sha256="1" * 64, capture_identity_sha256="2" * 64)
    addons = MeanSlotAddons(src_feat, vocab_size=vocab_size, accumulation="float32", seed=17).requires_grad_(False).eval()
    prior_sha = "3" * 64
    priors = {
        **{("native", r): 0.01 for r in range(1, layout.row_capacity + 1)},
        **{("unigram", u): 0.01 for u in range(vocab_size)},
    }
    policy = OnlinePolicy(
        prior_sha,
        (BudgetPopulation("shared", ("native", "unigram"), 34.0),),
        state_caps=StateCapPolicy(native=StateCapConfig("native_relative", 0.5)),
        readout="mean_slot",
    )
    writer = MeanSlotLiveWriter(
        addons=addons,
        policy=policy,
        prior_probabilities=priors,
        prior_contract_sha256=prior_sha,
        caps_provider=TokenUnigramCaps(priors, c_max=0.25, epsilon=0.0025),
        prefix_ids=prefix_ids,
        layout=layout,
        vocab_size=vocab_size,
    )

    class Qwen4ExpQSAAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = 4
            self.total_num_heads = 4
            self.num_kv_heads = 2
            self.head_dim = 16
            self.scaling = 0.25
            self.q_proj = nn.Linear(2560, 64, bias=False, dtype=torch.bfloat16)
            self.k_proj = nn.Linear(2560, 32, bias=False, dtype=torch.bfloat16)
            self.topk_indices_buffer = torch.tensor([])

        def _run_qsa(self, projected_qk, positions, query, key, value, output, output_gate):
            output.copy_(query)

        def forward(self, positions, hidden_states):
            t = hidden_states.shape[0]
            q = self.q_proj(hidden_states).view(t, 4, 16)
            k = self.k_proj(hidden_states).view(t, 2, 16)
            out = torch.empty_like(q)
            self._run_qsa(None, positions, q, k, k, out, None)
            return out.reshape(t, -1)

    class Qwen4ExpModel(nn.Module):
        def __init__(self, ple_mod):
            super().__init__()
            self.embed_tokens = nn.Embedding.from_pretrained(full_embed, freeze=True)
            self.qsa = Qwen4ExpQSAAttention()
            self.down = nn.Linear(10240, 2560, bias=False, dtype=torch.bfloat16)
            self.ple_ref = ple_mod

        def forward(self, input_ids, positions, query_start_loc, ngram_context):
            h10240 = full_embed[input_ids.reshape(-1)].repeat(1, 4)
            h10240 = split_ple_forward(self.ple_ref, h10240, input_ids, query_start_loc, ngram_context)
            cur = self.down(h10240)
            _ = self.qsa(positions, cur)
            return cur

    ple_b = Qwen4ExpPLELayer(layout, vocab_size=vocab_size, eos_token_id=eos_id)
    mod_b = Qwen4ExpModel(ple_b).requires_grad_(False).eval()
    w = MeanSlotVLLMWorkerExtension()
    w.rank = 0
    w.device = torch.device("cpu")
    w.get_model = lambda: mod_b
    w.model_runner = SimpleNamespace(req_states=SimpleNamespace(num_reqs=0), execute_model_state=None, batch_sharder=None)
    w._injected_tp_world_size = 1
    w._injected_live_writer = writer
    w.mean_slot_live_initialize()

    # Padded fixed-capacity query_start_loc [0, n, n, n, n] + 3D M-RoPE positions [3, n] succeeds on support.
    framed = w.mean_slot_live_frame_support([5, 6, 7, 8])["input_ids"]
    n = len(framed)
    w.mean_slot_live_begin("default", "support", "sup-0", 0, framed)
    ids_t = torch.tensor(framed, dtype=torch.long)
    mrope_pos = torch.arange(n, dtype=torch.long).unsqueeze(0).expand(3, -1).contiguous()
    padded_qsl = torch.tensor([0, n, n, n, n], dtype=torch.int32)
    padded_ctx = torch.full((4, 2), eos_id, dtype=torch.int32)
    _ = mod_b(ids_t, mrope_pos, padded_qsl, padded_ctx)
    w.mean_slot_live_finish()

    # Simulate broadcast failure during commit -> internal block clock stays 0 -> immediate retry succeeds!
    orig_bcast = w._tp_broadcast_object
    w._tp_broadcast_object = lambda val: (_ for _ in ()).throw(RuntimeError("injected transport failure"))
    with pytest.raises(RuntimeError, match="injected transport failure"):
        w.mean_slot_live_commit()
    assert w._live_rt.store.slots["default"].epoch == 0
    assert not w._live_memories["default"].controllers
    w._tp_broadcast_object = orig_bcast
    committed = w.mean_slot_live_commit()
    assert committed["epoch"] == 1

    # Query: chunked prefill (2 + 2) + 1-token contiguous decode succeeds, while an extra prefill from pos 0 fails.
    w.mean_slot_live_begin("default", "query", "q-good", 1, [10, 11, 12, 13])
    _ = mod_b(torch.tensor([10, 11]), torch.arange(0, 2), torch.tensor([0, 2, 2]), torch.full((2, 2), eos_id))
    _ = mod_b(torch.tensor([12, 13]), torch.arange(2, 4), torch.tensor([0, 2, 2]), torch.tensor([[10, 11], [eos_id, eos_id]]))
    _ = mod_b(torch.tensor([14]), torch.tensor([4]), torch.tensor([0, 1, 1]), torch.tensor([[12, 13], [eos_id, eos_id]]))
    assert w.mean_slot_live_finish()["forward_calls"] == 3

    w.mean_slot_live_begin("default", "query", "q-extra", 1, [10, 11, 12, 13])
    _ = mod_b(torch.tensor([10, 11, 12, 13]), torch.arange(4), torch.tensor([0, 4]), torch.tensor([[eos_id, eos_id]]))
    _ = mod_b(torch.tensor([20, 21, 22]), torch.arange(3), torch.tensor([0, 3]), torch.tensor([[eos_id, eos_id]]))
    with pytest.raises(ValueError, match="contiguous step"):
        w.mean_slot_live_finish()
    # Clean up aborted active request via store for next check.
    w._live_rt.store.active = None
    w._live_calls.clear()

    # Corrupted sparse QSA topk_indices_buffer with row count 0 raises ValueError instead of dense fallback.
    bad_topk = torch.zeros((16, 3), dtype=torch.int32)
    bad_topk[1:, -1] = 1
    mod_b.qsa.topk_indices_buffer = bad_topk
    w.mean_slot_live_begin("default", "support", "sup-bad-qsa", 1, framed)
    with pytest.raises(ValueError, match="row counts"):
        _ = mod_b(ids_t, torch.arange(n), torch.tensor([0, n]), torch.tensor([[eos_id, eos_id]]))


def test_try_forward_metadata_handles_unset_vllm_forward_context(monkeypatch):
    import sys
    import types
    from looped_delta_ngram.qwen38.mean_slot.vllm_worker import _try_forward_metadata

    fake_vllm = types.ModuleType("vllm")
    fake_fc = types.ModuleType("vllm.forward_context")

    def _raise_unset():
        raise AssertionError("Forward context is not set")

    fake_fc.get_forward_context = _raise_unset
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", fake_fc)
    assert _try_forward_metadata("model.layers.1.ple") is None
