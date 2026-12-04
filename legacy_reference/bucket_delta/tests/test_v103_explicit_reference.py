"""Compare the 129-coordinate path with an explicit 4096-coordinate Delta state."""

from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from bucket_delta.addressing import DictKeyFrequency, TokenNormalizer
from bucket_delta.config import MemoryConfig
from bucket_delta.features import SourceFeatures
from bucket_delta.memory import BucketMemory


def fixture(dtype, *, nonzero_bias=True):
    cfg = MemoryConfig(
        hidden_size=4096,
        value_dim=128,
        writer_width=128,
        heads=2,
        key_dim=32,
        orders=(1,),
        head_dim=2,
        buckets=13,
        cap_max=0.12,
        cap_frequency_scale=0.12,
        fixed_write_beta=(0.8, 0.02),
    )
    memory = BucketMemory(
        cfg,
        TokenNormalizer(pieces={0: "a", 1: "b"}),
        DictKeyFrequency(10, {}),
        source_features=SourceFeatures(torch.zeros(3, 3), 0.1, 0.2),
    ).to(dtype)
    memory.source_features.float()  # Frozen observations and pools run in FP32.
    if nonzero_bias:
        with torch.no_grad():
            memory.reader.up.bias.normal_(std=0.004)
            memory.writer.successor_projection.weight.normal_(std=0.004)
    return memory


def radial(vector, cap):
    radius = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    # Test inputs here are all nonzero. The separate origin tests cover its limit.
    return vector * (cap * (radius / cap).tanh() / radius.clamp_min(1e-30))


def physical_reference(memory, blocks, query):
    cfg, writer, reader = memory.config, memory.writer, memory.reader
    h, d, k = cfg.heads, cfg.hidden_size, cfg.key_dim
    zero = query.new_zeros
    dense = zero((h, d, k))
    mean = zero((h, d))
    companion = zero((h, k))
    # Budget scores consume latent features by contract. This independent side
    # state mirrors only their detached inputs; it never enters the dense read.
    score_state = zero((h, cfg.stored_value_dim, k))
    occ = torch.zeros(h, k, k)
    beta = writer._base_beta.float()
    scores = []
    for n, (obs, attn, successors, keys_hidden) in enumerate(blocks, 1):
        ctx = memory.source_features(obs, attn)[1].to(query.dtype)
        feature = torch.cat((ctx, writer.head_embedding.weight[0]))
        hidden = F.silu(writer.value_in(feature) + writer.successor_projection(successors[1]))
        raw = reader.up(hidden)
        cap = cfg.cap_max
        target = radial(raw, cap)
        scale = cap * (raw.norm() / cap).tanh() / raw.norm()
        stored = torch.cat((hidden, hidden.new_ones(1))) * scale
        key = reader.keys(keys_hidden[1:2])[0]
        with torch.no_grad():
            c = key.float()
            cc = c.unsqueeze(-1) * c.unsqueeze(-2)
            a = torch.eye(k) - (1 - (1 - beta).sqrt())[:, None, None] * cc
            occ = a @ occ @ a + beta[:, None, None] * cc
            rate = (
                beta / ((occ @ c[..., None]).squeeze(-1) * c).sum(-1).clamp_min(beta).clamp_max(1)
            ).to(key)
        # Score the same observed event using its latent prediction; budget
        # occupancy and score Jacobians follow the contract's stop gradients.
        score_pred = (score_state @ key[..., None]).squeeze(-1).detach()
        score_in = torch.cat(
            (
                feature,
                score_pred.flatten(),
                (stored - score_pred).flatten(),
                query.new_tensor([n - 1]).log1p(),
                score_state.detach().norm().log1p()[None],
            )
        )
        scores.append(writer.gate_mlp(score_in).squeeze())
        pred = (dense @ key[..., None]).squeeze(-1)
        dense = dense + rate[:, None, None] * (target - pred).unsqueeze(-1) * key.unsqueeze(-2)
        companion = companion + rate[:, None] * (1 - (companion * key).sum(-1, keepdim=True)) * key
        score_state = score_state + rate[:, None, None] * (stored - score_pred).unsqueeze(
            -1
        ) * key.unsqueeze(-2)
        weight = (beta.double() / (1 - (1 - beta.double()).pow(n))).to(key)
        mean = mean + weight[:, None] * (target - mean)
    directions, gates, _ = reader.query_components(query)
    delta = dense - mean.unsqueeze(-1) * companion.unsqueeze(-2)
    per_head = mean + torch.einsum("hdk,thk->thd", delta, directions)
    volume, mix = gates.unbind(-1)
    combined = volume[:, None] * (mix[:, None] * per_head[:, 0] + (1 - mix[:, None]) * per_head[:, 1])
    score = torch.stack(scores).amax()
    # Slack budget, one live row: the minimum is detached in the clamp.
    mask = (1.0 + (score - score.detach())).clamp(0, 1)
    residual = mask * radial(combined, cfg.cap_max)
    # Address 1 was never written.
    return torch.cat((residual[:1], torch.zeros_like(residual[1:2]), residual[2:])), scores, dense, mean


@pytest.mark.parametrize("count", [1, 3], ids=["single", "conflicting_blocks"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["fp64", "fp32"])
def test_explicit_dense_reference_all_parameter_adjoints(count, dtype):
    torch.manual_seed(149)
    memory = fixture(dtype)
    reference = deepcopy(memory)
    # Only the middle pooled observation is written. Its past and future are
    # both present so the reference exercises both trainable pooling scalars.
    blocks = [
        (
            torch.randn(3, 4096),
            torch.rand(3, 3),
            torch.randn(3, 4096, dtype=dtype),
            torch.randn(3, 4096, dtype=dtype),
        )
        for _ in range(count)
    ]
    state = memory.empty()
    scores = []
    for obs, attn, successors, key_hidden in blocks:
        context = memory.source_features(obs, attn)[1:2]
        result = memory.write(state, [0], context, successors[1:2], key_hidden=key_hidden[1:2])
        state = result.state
        scores.append(next(iter(state.rows.values())).score)
    query = torch.randn(3, 4096, dtype=dtype)
    read = memory.read(state, [0, 1, 0], query)
    assert read.rows[1] is None and read.residual[1].count_nonzero() == 0
    expected, history, dense, mean = physical_reference(reference, blocks, query)
    # All source writes see a one-token key sequence in the production reader.
    (row,) = state.rows.values()
    atol, rtol = (2e-6, 1e-5) if dtype == torch.float32 else (4e-8, 3e-6)
    torch.testing.assert_close(read.residual, expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(memory.reader.project(row.mean), mean, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        memory.reader.project(row.matrix[:, :-1].transpose(1, 2)).transpose(1, 2),
        dense,
        atol=atol,
        rtol=rtol,
    )
    probe = torch.randn_like(expected)
    # With a slack budget, include a score adjoint to exercise gate_mlp too.
    # The state uses the lifetime max of per-block scores.
    ((read.residual * probe).sum() + scores[-1]).backward()
    ((expected * probe).sum() + torch.stack(history).amax()).backward()
    for (name, a), (other, b) in zip(
        memory.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == other and a.grad is not None and b.grad is not None, name
        torch.testing.assert_close(a.grad, b.grad, atol=atol, rtol=rtol, msg=lambda m: f"{name}: {m}")
        if name.startswith(("reader.W1.", "reader.W2.", "reader.short_conv.")) and count == 1:
            assert a.grad.abs().max() < 5 * torch.finfo(dtype).eps, name
        elif count > 1:
            assert a.grad.abs().max() > 0, name


def test_value_scale_checkpoint_recomputation_matches_eager_bitwise():
    from dataclasses import replace
    from bucket_delta.modules import DeltaWriter, DeltaReader

    cfg = MemoryConfig(
        hidden_size=4096, writer_width=8, value_dim=8, key_dim=3, cap_max=0.12, cap_frequency_scale=0.12
    )
    torch.manual_seed(403)
    context = torch.randn(3, 4 * cfg.hidden_size)
    successor = torch.randn(3, cfg.hidden_size)
    probe = torch.randn(3, cfg.stored_value_dim)
    results = []
    for setting in [False, True]:
        writer = DeltaWriter(replace(cfg, checkpoint_value_scale=setting))
        reader = DeltaReader(cfg)
        resident = []

        def pack(x):
            resident.append(tuple(x.shape))
            return x

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            _, u, diag = writer.encode_values(
                context,
                torch.arange(3),
                successor,
                up=reader.up,
                caps=torch.full((3,), 0.12),
                return_diagnostics=True,
            )
        gradients = torch.autograd.grad(
            (u * probe).sum(),
            (
                writer.value_in.weight,
                writer.successor_projection.weight,
                reader.up.weight,
                reader.up.bias,
            ),
        )
        results.append((u, diag, gradients, resident.count((3, 4096))))
    a, b = results
    assert torch.equal(a[0], b[0])
    assert all(torch.equal(a[1][n], b[1][n]) for n in a[1])
    assert all(torch.equal(x, y) for x, y in zip(a[2], b[2], strict=True))
    assert b[3] < a[3]  # Fewer event-by-4096 tensors held for backward.


@torch.no_grad()
def test_homogeneous_prefill_and_cached_reads_are_bitwise_identical():
    mem = fixture(torch.float32)
    state = mem.empty()
    for seed in (831, 320):
        gen = torch.Generator().manual_seed(seed)
        args = [torch.randn(4, d, generator=gen) for d in (4 * 4096, 4096, 4096)]
        state = mem.write(state, [0] * 4, args[0], args[1], key_hidden=args[2]).state
    query = torch.randn(35, 4096)
    ids = [int(i % 4 == 2) for i in range(len(query))]
    whole = mem.read(state, ids, query)
    pieces, cache = [], None
    for i in range(len(query)):
        got = mem.read(state, ids[: i + 1], query[i : i + 1], pool_state=cache)
        cache = got.pool_state
        pieces.append(got.residual)
    assert torch.equal(torch.cat(pieces), whole.residual)
    assert whole.residual[whole.hits].abs().max() > 0
    assert whole.residual[~whole.hits].count_nonzero() == 0


def test_v5_step_zero_roundtrip_checks_physical_mean_with_saved_projection(tmp_path):
    from bucket_delta.checkpoint import save_checkpoint, load_checkpoint
    from dataclasses import replace

    mem = fixture(torch.float32, nonzero_bias=False)
    with torch.no_grad():
        state = mem.write(
            mem.empty(),
            [0],
            torch.randn(1, 4 * 4096),
            torch.randn(1, 4096),
            key_hidden=torch.randn(1, 4096),
        ).state
        rowid, row = next(iter(state.rows.items()))
        assert (row.mean.norm(dim=-1) > row.cap).all()
        assert (mem.reader.project(row.mean).norm(dim=-1) <= row.cap * (1 + 1e-6)).all()
    ck = tmp_path / "step-zero.pt"
    save_checkpoint(ck, mem, step=0, contract={}, state=state)
    loaded = fixture(torch.float32)
    with torch.no_grad():
        loaded.reader.up.bias.fill_(1000.0)
    data = load_checkpoint(ck, loaded, restore_rng=False)
    assert data["schema"] == "bucket_delta.checkpoint.v5" and data["step"] == 0
    assert torch.equal(data["state"].rows[rowid].mean, row.mean)
    with torch.no_grad():
        # Only the stored homogeneous bias coordinate is nonzero.
        bad = row.mean.clone().zero_()
        bad[:, -1] = 1
        mem.reader.up.bias.fill_(row.cap)
        badstate = replace(state, rows={rowid: replace(row, mean=bad)})
    with pytest.raises(ValueError, match="mean.*cap"):
        save_checkpoint(tmp_path / "bad.pt", mem, step=0, contract={}, state=badstate)
    payload = torch.load(ck, weights_only=True)
    payload["schema"] = "bucket_delta.checkpoint.v4"
    old = tmp_path / "v4.pt"
    torch.save(payload, old)
    with pytest.raises(ValueError, match=r"requires bucket_delta\.checkpoint\.v5"):
        load_checkpoint(old, loaded)
