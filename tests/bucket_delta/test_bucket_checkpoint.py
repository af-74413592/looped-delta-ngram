from dataclasses import replace
import random

import pytest
import torch

from looped_delta_ngram.common.addressing import DictKeyFrequency, TokenNormalizer
from looped_delta_ngram.qwen8b.bucket_delta.checkpoint import SCHEMA, load_checkpoint, save_checkpoint
from looped_delta_ngram.qwen8b.bucket_delta.config import MemoryConfig
from looped_delta_ngram.qwen8b.bucket_delta.memory import BucketMemory


CONTRACT = {"base_model": "local-fixture", "data": {"sha256": "0123456789", "split": "train"}, "orders": [1]}


def frozen_inputs(memory, token_ids):
    table = torch.randn(3, memory.config.hidden_size, generator=torch.Generator().manual_seed(197))
    return {"key_hidden": table[token_ids].to(memory.device)}


def make_memory(config=None):
    config = config or MemoryConfig(hidden_size=8, writer_width=3, head_dim=2, heads=2,
        value_dim=3, key_dim=2, orders=(1,), buckets=64, budget=0.2, seed=17,
        cap_max=32., cap_frequency_scale=.32)
    normalizer = TokenNormalizer(pieces={0: " A", 1: "B", 2: "C"})
    frequencies = DictKeyFrequency(10, {("a",): 2, ("b",): 3, ("c",): 1})
    return BucketMemory(config, normalizer, frequencies)


def train_once(memory, optimizer, inputs):
    context, successors, hidden, goal = inputs
    result = memory.write(memory.empty(), [0, 1, 0], context, successors,
                          **frozen_inputs(memory, [0, 1, 0]))
    residual = memory.read(result.state, [0, 1], hidden).residual
    loss = (residual - goal).square().mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def trained_fixture():
    torch.manual_seed(48)
    random.seed(52)
    memory = make_memory()
    optimizer = torch.optim.AdamW(memory.parameters(), lr=0.01)
    inputs = (torch.randn(3, 4 * 8), torch.randn(3, 8), torch.randn(2, 8), torch.randn(2, 8))
    train_once(memory, optimizer, inputs)
    state = memory.write(memory.empty(), [0, 1, 0], inputs[0], inputs[1],
                         **frozen_inputs(memory, [0, 1, 0])).state
    return memory, optimizer, state, inputs


def mutate_checkpoint(original, destination, mutate):
    payload = torch.load(original, weights_only=True)
    mutate(payload)
    torch.save(payload, destination)
    return destination


def assert_model_equal(first, second):
    for key, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[key], rtol=0, atol=0)


def test_roundtrip_runtime_optimizer_rng_and_exact_next_step(tmp_path):
    memory, optimizer, state, inputs = trained_fixture()
    checkpoint = tmp_path / "step-1.pt"
    receipt = save_checkpoint(checkpoint, memory, optimizer, step=1, contract=CONTRACT, state=state)
    expected_torch = torch.rand(6)
    expected_python = [random.random() for _ in range(4)]
    resumed = make_memory()
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.123)
    result = load_checkpoint(checkpoint, resumed, resumed_optimizer, expected_contract=CONTRACT)
    assert receipt["schema"] == result["schema"] == SCHEMA == "bucket_delta.checkpoint"
    assert receipt["content_sha256"] == result["content_sha256"]
    assert receipt["sha256"] == result["sha256"]
    assert receipt["bytes"] == checkpoint.stat().st_size
    assert result["step"] == 1 and result["optimizer_restored"]
    torch.testing.assert_close(torch.rand(6), expected_torch, rtol=0, atol=0)
    assert [random.random() for _ in range(4)] == expected_python
    assert_model_equal(memory, resumed)
    assert result["state"].rows.keys() == state.rows.keys()
    assert result["state"].write_blocks == state.write_blocks
    for row_id, original in state.rows.items():
        loaded = result["state"].rows[row_id]
        assert (loaded.key, loaded.blocks, loaded.cap, loaded.frequency) == (original.key, original.blocks, original.cap, original.frequency)
        for field in ("matrix", "mean", "event_counts", "occupancy", "score", "mask"):
            torch.testing.assert_close(getattr(loaded, field), getattr(original, field), rtol=0, atol=0)
            assert not getattr(loaded, field).requires_grad
    expected_read = memory.read(state, [0, 1], inputs[2]).residual
    resumed_read = resumed.read(result["state"], [0, 1], inputs[2]).residual
    torch.testing.assert_close(expected_read, resumed_read, rtol=0, atol=0)
    continued = memory.write(state, [0, 1, 0], inputs[0], inputs[1], **frozen_inputs(memory, [0, 1, 0]))
    restored = resumed.write(result["state"], [0, 1, 0], inputs[0], inputs[1], **frozen_inputs(resumed, [0, 1, 0]))
    assert torch.equal(continued.beta, restored.beta)
    for row_id, row in continued.state.rows.items():
        assert torch.equal(row.matrix, restored.state.rows[row_id].matrix)
        assert torch.equal(row.occupancy, restored.state.rows[row_id].occupancy)
        assert torch.equal(row.mean, restored.state.rows[row_id].mean)
        assert torch.equal(row.event_counts, restored.state.rows[row_id].event_counts)
    assert train_once(memory, optimizer, inputs) == train_once(resumed, resumed_optimizer, inputs)
    assert_model_equal(memory, resumed)


def test_weights_only_cpu_payload_and_model_only_loading(tmp_path):
    memory = make_memory()
    memory.eval()
    path = tmp_path / "model-only.pt"
    save_checkpoint(path, memory, step=0, contract=CONTRACT)
    payload = torch.load(path, weights_only=True, map_location="cpu")
    assert all(value.device.type == "cpu" for value in payload["model"].values())
    before = torch.get_rng_state().clone()
    python_before = random.getstate()
    loaded = make_memory()
    result = load_checkpoint(path, loaded, restore_rng=False)
    assert result["state"] is None and not result["optimizer_restored"]
    assert not loaded.training
    assert torch.equal(before, torch.get_rng_state())
    assert python_before == random.getstate()
    with pytest.raises(ValueError, match="no optimizer"):
        load_checkpoint(path, loaded, torch.optim.AdamW(loaded.parameters()))


def test_checkpoint_is_new_path_only_and_failure_cleans_temporary(tmp_path, monkeypatch):
    memory = make_memory()
    path = tmp_path / "existing.pt"
    path.write_bytes(b"untouched")
    with pytest.raises(FileExistsError):
        save_checkpoint(path, memory, step=0, contract=CONTRACT)
    assert path.read_bytes() == b"untouched"

    def fail(*args, **kwargs):
        raise RuntimeError("injected serialization failure")
    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(RuntimeError, match="injected"):
        save_checkpoint(tmp_path / "never-published.pt", memory, step=0, contract=CONTRACT)
    assert sorted(file.name for file in tmp_path.iterdir()) == ["existing.pt"]


@pytest.mark.parametrize("mutation", [
    lambda payload: payload.update(schema="historical-vector-checkpoint"),
    lambda payload: payload.update(schema="unsupported_checkpoint"),
    lambda payload: payload["contract"].update(data={"sha256": "changed"}),
    lambda payload: payload["config"].update(seed=18),
    lambda payload: payload["model"].pop("reader.up.bias"),
    lambda payload: payload["model"].update({"reader.up.weight": torch.ones(1)}),
    lambda payload: payload["model"]["reader.up.weight"].fill_(torch.nan),
    lambda payload: payload["model"]["reader.up.weight"].add_(.125),
    lambda payload: payload.update(step=2),
    lambda payload: payload.update(step=True),
    lambda payload: payload["rng"].update(torch_cpu=torch.zeros(2, dtype=torch.uint8)),
])
def test_invalid_checkpoint_rejected_before_model_or_rng_mutation(tmp_path, mutation):
    memory = make_memory()
    original = tmp_path / "valid.pt"
    save_checkpoint(original, memory, step=0, contract=CONTRACT)
    corrupted = mutate_checkpoint(original, tmp_path / "invalid.pt", mutation)
    with torch.no_grad():
        memory.reader.up.bias.fill_(0.5)
    before = {name: tensor.clone() for name, tensor in memory.state_dict().items()}
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        load_checkpoint(corrupted, memory)
    for name, tensor in memory.state_dict().items():
        assert torch.equal(tensor, before[name])
    assert torch.equal(rng, torch.get_rng_state())


def test_config_contract_and_optimizer_identity_must_match(tmp_path):
    memory, optimizer, _, _ = trained_fixture()
    path = tmp_path / "trained.pt"
    save_checkpoint(path, memory, optimizer, step=1, contract=CONTRACT)
    with pytest.raises(ValueError, match="MemoryConfig differs"):
        load_checkpoint(path, make_memory(replace(memory.config, seed=99)))
    with pytest.raises(ValueError, match="contract differs"):
        load_checkpoint(path, memory, expected_contract={"different": True})
    with pytest.raises(ValueError, match="optimizer class"):
        load_checkpoint(path, memory, torch.optim.SGD(memory.parameters(), lr=0.1))
    reversed_optimizer = torch.optim.AdamW(list(memory.parameters())[::-1])
    with pytest.raises(ValueError, match="parameter group ordering"):
        load_checkpoint(path, memory, reversed_optimizer)


def test_optimizer_tensor_corruption_is_rejected_even_for_model_only_load(tmp_path):
    memory, optimizer, _, _ = trained_fixture()
    original = tmp_path / "valid-optimizer.pt"
    save_checkpoint(original, memory, optimizer, step=1, contract=CONTRACT)
    def damage(payload):
        values = next(iter(payload["optimizer"]["state"].values()))
        values["exp_avg"] = torch.ones(1)
    corrupted = mutate_checkpoint(original, tmp_path / "invalid-optimizer.pt", damage)
    with pytest.raises(ValueError, match="optimizer exp_avg"):
        load_checkpoint(corrupted, memory)


@pytest.mark.parametrize("mutation", [
    lambda row: row.update(matrix=torch.zeros(2, 3, 3)),
    lambda row: row.update(matrix=row["matrix"].double()),
    lambda row: row["matrix"].fill_(torch.inf),
    lambda row: row.update(matrix=row["matrix"][:, :-1]),
    lambda row: row.update(mean=row["mean"].double()),
    lambda row: row.update(mean=row["mean"][:, :-1]),
    lambda row: row["mean"].fill_(float("nan")),
    lambda row: row["mean"].fill_(100000.),
    lambda row: row.update(event_counts=row["event_counts"].float()),
    lambda row: row.update(event_counts=row["event_counts"][:1]),
    lambda row: row["event_counts"].fill_(-1),
    lambda row: row["event_counts"].fill_(999),
    lambda row: row["event_counts"].zero_(),
    lambda row: row.pop("occupancy"),
    lambda row: row.update(occupancy=row["occupancy"].double()),
    lambda row: row["occupancy"][0, 0, 1].add_(.3),
    lambda row: row["occupancy"].fill_(-3),
    lambda row: row.update(key=["UPPERCASE"]),
    lambda row: row.update(bucket=(row["bucket"] + 1) % 64),
    lambda row: row.update(blocks=0),
    lambda row: row.update(cap=row["cap"] * 2),
    lambda row: row.update(frequency=0.99),
    lambda row: row.update(mask=torch.tensor(0.0)),
    lambda row: row.update(score=torch.tensor(float("nan"))),
])
def test_runtime_state_validation(tmp_path, mutation):
    memory, _, state, _ = trained_fixture()
    original = tmp_path / "state.pt"
    save_checkpoint(original, memory, step=1, contract=CONTRACT, state=state)
    corrupted = mutate_checkpoint(original, tmp_path / "bad-state.pt",
        lambda payload: mutation(payload["state"]["rows"][0]))
    with pytest.raises(ValueError):
        load_checkpoint(corrupted, memory)


def test_runtime_budget_and_duplicate_rows_are_rejected(tmp_path):
    memory, _, state, _ = trained_fixture()
    original = tmp_path / "state.pt"
    save_checkpoint(original, memory, step=1, contract=CONTRACT, state=state)
    excessive = mutate_checkpoint(original, tmp_path / "excessive.pt",
        lambda payload: [row.update(mask=torch.tensor(1.0)) for row in payload["state"]["rows"]])
    with pytest.raises(ValueError, match="frequency budget"):
        load_checkpoint(excessive, memory)
    duplicate = mutate_checkpoint(original, tmp_path / "duplicate.pt",
        lambda payload: payload["state"]["rows"].append(payload["state"]["rows"][0]))
    with pytest.raises(ValueError, match="duplicate address"):
        load_checkpoint(duplicate, memory)


@pytest.mark.parametrize("field", ["matrix", "mean", "optimizer", "rng"])
def test_checkpoint_hash_detects_well_formed_content_changes(tmp_path, field):
    memory, optimizer, state, _ = trained_fixture()
    original = tmp_path / "original.pt"
    save_checkpoint(original, memory, optimizer, step=1, contract=CONTRACT, state=state)
    def corrupt(payload):
        row = payload["state"]["rows"][0]
        if field == "matrix":
            row["matrix"][0, -1, 0].add_(0.01)
        elif field == "mean":
            row["mean"][0, 0].add_(0.0001)
        elif field == "optimizer":
            next(iter(payload["optimizer"]["state"].values()))["exp_avg"].add_(0.01)
        else:
            payload["rng"]["python"] = random.Random(116).getstate()
    damaged = mutate_checkpoint(original, tmp_path / "damaged.pt", corrupt)
    with pytest.raises(ValueError, match="payload content hash"):
        load_checkpoint(damaged, memory, optimizer)


def test_non_json_contract_and_foreign_optimizer_parameters_are_rejected(tmp_path):
    memory = make_memory()
    with pytest.raises(ValueError, match="JSON primitives"):
        save_checkpoint(tmp_path / "bad-contract.pt", memory, step=0, contract={"bad": torch.tensor(1)})
    foreign_optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(2))], lr=0.1)
    with pytest.raises(ValueError, match="outside this memory"):
        save_checkpoint(tmp_path / "foreign.pt", memory, foreign_optimizer, step=0, contract=CONTRACT)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('contract', [
    {},
    {'readout_arm': 'R'},
    {'readout_arm': 'X', 'config': {'readout_arm': 'R'}},
])
def test_expected_arm_rejects_missing_wrong_or_conflicting_contract_without_mutation(tmp_path, contract):
    source, destination = make_memory(), make_memory()
    with torch.no_grad():
        source.reader.mu.fill_(.25)
        next(source.parameters()).fill_(.125)
        destination.reader.mu.fill_(.75)
    path = tmp_path / 'arm.pt'
    save_checkpoint(path, source, step=1, contract=contract)
    before = {name: value.clone() for name, value in destination.state_dict().items()}
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match='readout arm'):
        load_checkpoint(path, destination, expected_readout_arm='X')
    assert torch.equal(torch.get_rng_state(), rng)
    for name, value in destination.state_dict().items():
        assert torch.equal(value, before[name]), name


@pytest.mark.parametrize('contract', [
    {'readout_arm': 'X'},
    {'config': {'readout_arm': 'X'}},
    {'arm': 'X', 'config': {'readout_arm': 'X'}},
])
def test_expected_arm_accepts_matching_contract_and_restores_center(tmp_path, contract):
    source, destination = make_memory(), make_memory()
    with torch.no_grad():
        source.reader.mu.fill_(.25)
        next(source.parameters()).fill_(.125)
    path = tmp_path / 'matching-arm.pt'
    save_checkpoint(path, source, step=1, contract=contract)
    load_checkpoint(path, destination, expected_readout_arm='X', restore_rng=False)
    assert_model_equal(source, destination)
