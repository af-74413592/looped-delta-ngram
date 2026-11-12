"""Actual tiny V7 write chains, not sentence-count stand-ins."""
import copy
import json
from pathlib import Path
import re
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from looped_delta_ngram.memory.v4 import TokenNormalizer
from v7_runtime import state_fingerprint
from v7_slot_retention_trace import (SlotRetentionCapture, audit_question, audit_slot_retention,
    source_layout, structural_question_audit, structural_trace, summarize_trace, writes_after_support_bucket)
from test_v7_runtime import make_runner, set_constant_writer


class WordTokenizer:
    """Small vocabulary with explicit offsets and Qwen-like space pieces."""
    eos_token_id = 2

    def __init__(self):
        self.pieces = {}
        self.reverse = {}

    def __call__(self, text, **kwargs):
        ids, offsets = [], []
        for match in re.finditer(r"\w+|[^\w\s]", text):
            start = match.start()
            if start and text[start - 1] == " ":
                start -= 1
            piece = text[start:match.end()]
            if piece not in self.pieces:
                index = len(self.pieces) + 3
                self.pieces[piece], self.reverse[index] = index, piece
            ids.append(self.pieces[piece])
            offsets.append((match.start(), match.end()))
        return {"input_ids": ids, "offset_mapping": offsets}

    def encode(self, text, **kwargs):
        return self(text)["input_ids"]

    def convert_ids_to_tokens(self, token):
        return self.reverse[token]

    def decode(self, ids, **kwargs):
        return "".join(self.reverse.get(int(token), "") for token in ids)

    def apply_chat_template(self, messages, **kwargs):
        return "User: " + messages[0]["content"] + "\nAssistant: "


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def runner():
    value = make_runner()
    value.pilot.tokenizer = WordTokenizer()
    value.memory.normalizer = TokenNormalizer(value.pilot.tokenizer)
    value.memory.budget = 10000.
    set_constant_writer(value, alpha=.7, beta=.2)
    yield value
    value.close()


def world(blocks):
    return {"id": "w", "blocks": blocks, "metadata": {"long_form": False}}


def question(role="retain", support=0, entity="A"):
    return {"id": "q-" + role, "question": "Where does " + entity + " work?",
        "memory_role": role, "focal_entity": entity, "support_block_indices": [support]}


def capture_world(runner, sample):
    with SlotRetentionCapture(runner, sample) as capture:
        state = runner.write_blocks(runner.source_blocks(sample))
    return state, capture.finish(state)


def test_actual_roles_use_same_key_writes_not_intervening_decoy_blocks(runner):
    sample = world(["A works red.", "A home blue.", "B likes music.",
                    "A home green.", "C likes parks.", "A home gold."])
    original = copy.deepcopy(sample)
    state, trace = capture_world(runner, sample)
    retain = audit_question(runner, sample, question(), trace)
    assert retain["actual_memory_role"] == "retain" and retain["role_matches"]
    assert retain["focal_write_block_ids"] == [0, 1, 3, 5]
    assert retain["public_slot_block_ids"] == [3, 5]
    assert retain["eviction_block_id"] == 3 and retain["writes_after_eviction"] == 1
    assert retain["writes_after_support"] == 3 and retain["writes_after_support_bucket"] == "[2,4)"
    assert retain["only_mixed_evidence_claim"] == "not_asserted"
    assert retain["support_absent_from_focal_slots"]
    assert audit_question(runner, sample, question("slot", 3), trace)["actual_memory_role"] == "slot"
    assert audit_question(runner, sample, question("latest", 5), trace)["actual_slot_position"] == "latest"
    assert sample == original
    assert trace["budget_observed"] and state.commits["D1"] == 6
    json.dumps(trace, allow_nan=False)
    json.dumps(retain, allow_nan=False)


def test_repeated_name_in_one_block_counts_one_and_first_slot_is_pending(runner):
    sample = world(["A likes A and A."])
    _, trace = capture_world(runner, sample)
    audit = audit_question(runner, sample, question("latest"), trace)
    assert audit["focal_write_block_ids"] == [0]
    assert audit["pending_appearance_slot_block_id"] == 0 and audit["public_slot_block_ids"] == []
    assert audit["actual_slot_position"] == "latest"
    assert audit["actual_memory_role"] is None  # No independent relation graph in this low-level fixture.
    update = next(row for row in trace["blocks"][0]["updates"] if row["key"] == ["a"])
    assert update["event_count"] == 3
    sample["blocks"] += ["A home red.", "A home blue."]
    _, trace = capture_world(runner, sample)
    audit = audit_question(runner, sample, question(), trace)
    assert audit["actual_memory_role"] == "retain" and audit["writes_after_eviction"] == 0
    assert audit["writes_after_support"] == 2


def test_chunk_boundary_creates_multiple_actual_writes_and_rejects_split_support(runner):
    runner.max_block_tokens = 4
    sample = world(["A red blue green A gold black white", "A home red.", "A home blue."])
    layout = source_layout(runner, sample)
    assert layout["raw_blocks"][0]["block_ids"] == [0, 1]
    _, trace = capture_world(runner, sample)
    audit = audit_question(runner, sample, question(), trace)
    assert audit["focal_write_block_ids"] == [0, 1, 2, 3]
    assert audit["actual_memory_role"] is None
    assert audit["classification_reason"] == "support_spans_multiple_or_zero_actual_chunks"
    assert audit["writes_after_eviction"] is None


def test_structural_replay_is_explicitly_not_learned_budget_evidence(runner):
    sample = world(["A work red and A work red.", "A home blue.", "A home green."])
    _, runtime = capture_world(runner, sample)
    replay = structural_trace(runner, sample)
    actual = audit_question(runner, sample, question(), runtime)
    static = structural_question_audit(runner, sample, question())
    assert static["actual_memory_role"] == actual["actual_memory_role"] == "retain"
    assert static["writes_after_eviction"] == 0
    assert not replay["budget_observed"] and not static["budget_observed"]
    assert replay["evidence_kind"] == "tokenizer_event_replay_no_learned_budget"
    assert summarize_trace(runtime)["actual_row_updates"] < summarize_trace(runtime)["retained_key_events"]


def test_collision_dropped_support_is_not_mistaken_for_a_write(runner, monkeypatch):
    monkeypatch.setattr(runner.memory, "hash_key", lambda key: 0)
    sample = world(["A B", "A", "A"])
    _, trace = capture_world(runner, sample)
    audit = audit_question(runner, sample, question(), trace)
    assert audit["focal_write_block_ids"] == [1, 2]
    assert audit["support_write_block_ids"] == []
    assert audit["classification_reason"] == "support_focal_key_missing_or_lost_within_block_collision"
    assert trace["blocks"][0]["collision_dropped_events"] > 0


def test_collision_then_same_key_rebirth_cannot_resurrect_earlier_support(runner, monkeypatch):
    monkeypatch.setattr(runner.memory, "hash_key", lambda key: 0)
    sample = world(["A", "A", "B", "A", "A", "A"])
    _, trace = capture_world(runner, sample)
    audit = audit_question(runner, sample, question(), trace)
    assert audit["current_run_survives"] and audit["current_run_write_block_ids"] == [3, 4, 5]
    assert audit["classification_reason"] == "support_not_in_current_surviving_run"
    assert audit["writes_after_eviction"] is None and audit["current_run_writes_after_support"] is None
    assert audit["writes_after_support"] == 4 and audit["writes_after_support_bucket"] == "[4,8)"
    assert audit["structural_writes_after_eviction"] == 2
    assert audit["focal_lifetimes"][0]["end_reason"] == "collision_replacement"
    assert audit["focal_lifetimes"][1]["run_id"] == 3
    assert audit["public_slot_block_ids"] == [4, 5]


def test_actual_budget_deletion_and_rebirth_are_not_a_dataset_rejection(runner):
    runner.memory.budget = .5
    sample = world(["A", "B", "A", "A"])
    original = runner.memory.write_block
    index = 0

    def scored_write(*args, **kwargs):
        nonlocal index
        with torch.no_grad():
            runner.writer.gate_head[-1].bias[3] = -100. if index == 0 else 100.
        index += 1
        return original(*args, **kwargs)

    runner.memory.write_block = scored_write
    _, trace = capture_world(runner, sample)
    assert runner.memory.write_block is scored_write
    audit = audit_question(runner, sample, question(), trace)
    assert audit["current_run_survives"]
    assert audit["current_run_write_block_ids"] == [2, 3]
    assert audit["classification_reason"] == "support_not_in_current_surviving_run"
    assert audit["focal_lifetimes"][0]["end_reason"] == "budget_deletion"
    assert audit["focal_lifetimes"][0]["end_block_id"] == 1
    assert audit["writes_after_eviction"] is None
    assert audit["current_run_writes_after_support"] is None
    assert audit["writes_after_support"] == 2 and audit["writes_after_support_bucket"] == "[2,4)"
    assert audit["structural_writes_after_eviction"] == 0 and audit["support_write_valid"]
    assert summarize_trace(trace)["budget_deletions"] >= 1


def test_other_key_slots_and_pending_rows_are_exposed_as_possible_bypasses(runner):
    sample = world(["A works red.", "A home blue.", "B works red.", "A home green."])
    _, trace = capture_world(runner, sample)
    audit = audit_question(runner, sample, question(), trace)
    bypass = audit["bypass_diagnostics"]
    assert audit["actual_memory_role"] == "retain"
    assert any(row["key"] == ["works"] for row in bypass["other_key_public_slot_support_rows"])
    assert any(row["key"] == ["a", "works"] for row in bypass["other_key_pending_support_rows"])
    assert bypass["prompt"]["available"]
    assert audit["only_mixed_evidence_claim"] == "not_asserted"


def test_latest_relation_fact_is_distinct_from_latest_any_relation_key_write(runner):
    from v7_slot_retention_data import render_event
    events = [
        {"entity": "A", "relation": "home", "home": "red", "year": 2020,
         "event_id": "home", "source_block_index": 0},
        {"entity": "A", "relation": "workplace", "workplace": "blue", "year": 2021,
         "event_id": "work", "source_block_index": 1}]
    sample = world([render_event(event) for event in events])
    sample["metadata"]["source_events"] = events
    q = {**question("latest"), "query": {"entity": "A", "relation": "home", "time": "latest"},
         "answer": "red", "original_gold": "red", "support_event_ids": ["home"], "recall": [sample["blocks"][0]]}
    _, trace = capture_world(runner, sample)
    audit = audit_question(runner, sample, q, trace)
    assert audit["actual_slot_position"] == "slot"
    assert audit["actual_memory_role"] == "latest" and audit["role_matches"]
    assert audit["semantic_latest_validation"]["verified"]
    q["answer"] = "invented"
    rejected = audit_question(runner, sample, q, trace)
    assert rejected["actual_memory_role"] is None and not rejected["role_matches"]
    assert rejected["actual_slot_position"] == "slot"
    assert rejected["writes_after_support"] == 1


def test_observer_preserves_runtime_values_gradients_and_gate_old_detach(runner):
    sample = world(["A", "A"])
    chunks = runner.source_blocks(sample)
    gates = []
    hook = runner.writer.gate_head.register_forward_hook(lambda module, args, output: gates.append(output))
    try:
        with SlotRetentionCapture(runner, sample) as capture:
            state = runner.empty()
            first = None
            for tokens in chunks:
                hidden = torch.zeros(len(tokens), runner.memory.config.hidden_size)
                features = torch.zeros(len(tokens), 4 * runner.memory.config.hidden_size)
                state = runner.memory.write_block(state, tokens, hidden, hidden, feature_quadruples=features)
                if first is None:
                    first = state
        trace = capture.finish(state)
        row = (0, runner.memory.hash_key(("a",)))
        gate_gradient = torch.autograd.grad(gates[-1].sum(), first.delta[row], allow_unused=True, retain_graph=True)[0]
        assert gate_gradient is None
        gradient = torch.autograd.grad(state.delta[row].sum(), first.delta[row], retain_graph=True)[0]
        torch.testing.assert_close(gradient, torch.full_like(gradient, .7))
        assert state.delta[row].requires_grad and trace["budget_observed"]
        state.delta[row].sum().backward()
        assert runner.writer.gate_head[-1].bias.grad is not None
    finally:
        hook.remove()


def test_all_150_direct_recurrence_edges_remain_in_the_backward_graph(runner):
    set_constant_writer(runner, alpha=.9, beta=.05)
    sample = world(["A"] * 150)
    row = (0, runner.memory.hash_key(("a",)))
    with SlotRetentionCapture(runner, sample) as capture:
        state, first = runner.empty(), None
        for tokens in runner.source_blocks(sample):
            hidden = torch.zeros(len(tokens), runner.memory.config.hidden_size)
            features = torch.zeros(len(tokens), 4 * runner.memory.config.hidden_size)
            state = runner.memory.write_block(state, tokens, hidden, hidden, feature_quadruples=features)
            if first is None:
                first = state.delta[row]
    trace = capture.finish(state)
    gradient = torch.autograd.grad(state.delta[row].sum(), first)[0]
    torch.testing.assert_close(gradient, torch.full_like(gradient, .9 ** 149), atol=1e-12, rtol=1e-5)
    assert torch.count_nonzero(gradient) == gradient.numel()
    assert len(trace["blocks"]) == 150


def test_real_tiny_encoding_capture_has_identical_state_and_writer_gradients(runner):
    # Tiny backbone outputs are FP32; the production source cache stores BF16.
    # Disable that unrelated cross-run quantization when comparing observers.
    runner.cache_sources = 0
    runner.sources.clear()
    sample = world(["A work red.", "A home blue.", "A home green."])
    baseline = runner.write_blocks(runner.source_blocks(sample))
    base_hash = state_fingerprint(baseline)
    loss = sum(row.sum() for row in baseline.delta.values())
    parameters = [parameter for parameter in runner.writer.parameters() if parameter.requires_grad]
    left = torch.autograd.grad(loss, parameters, allow_unused=True)
    captured, _, trace = audit_slot_retention(runner, sample, question())
    assert state_fingerprint(captured) == base_hash
    right = torch.autograd.grad(sum(row.sum() for row in captured.delta.values()), parameters, allow_unused=True)
    for expected, actual in zip(left, right):
        if expected is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(trace["blocks"]) == 3


def test_runtime_tampered_slot_ids_are_detected_and_override_restored(runner):
    sample = world(["A", "A"])
    original = runner.memory.write_block
    from v6_rolling_gate_runtime import AppearanceSlot

    def corrupt(*args, **kwargs):
        result = original(*args, **kwargs)
        for row, slots in result.appearance_slots.items():
            result.appearance_slots[row] = (AppearanceSlot(99, slots[0].value, slots[0].code), *slots[1:])
        return result

    runner.memory.write_block = corrupt
    capture = SlotRetentionCapture(runner, sample)
    with pytest.raises(ValueError, match="appearance_slot_block_ids"):
        with capture:
            runner.write_blocks(runner.source_blocks(sample))
    assert runner.memory.write_block is corrupt
    assert not hasattr(runner.memory, "_slot_retention_capture")
    with pytest.raises(ValueError, match="did not finish"):
        capture.finish(runner.empty())


def test_nested_capture_and_wrong_chunk_order_fail_closed(runner):
    sample = world(["A", "B"])
    with SlotRetentionCapture(runner, sample):
        with pytest.raises(RuntimeError, match="nested"):
            with SlotRetentionCapture(runner, sample):
                pass
    with pytest.raises(ValueError, match="tokens/order"):
        with SlotRetentionCapture(runner, sample):
            runner.write_blocks(list(reversed(runner.source_blocks(sample))))
    assert "write_block" not in vars(runner.memory)


def test_raw_layout_and_invalid_question_contract_fail_closed(runner, monkeypatch):
    sample = world(["A", "A", "A"])
    with monkeypatch.context() as patch:
        patch.setattr(runner, "source_blocks", lambda world: [[99]])
        with pytest.raises(ValueError, match="source chunks differ"):
            source_layout(runner, sample)
    trace = structural_trace(runner, sample)
    other = world(["B", "A", "A"])
    with pytest.raises(ValueError, match="trace/source"):
        audit_question(runner, other, question(), trace)
    for support in ([], [False], [-1], [3], [0, 0]):
        q = question()
        q["support_block_indices"] = support
        with pytest.raises(ValueError, match="raw block indices"):
            audit_question(runner, sample, q, trace)


def test_full_entity_over_three_native_tokens_is_unavailable_unless_explicit_suffix(runner):
    sample = world(["A B C D", "A B C D", "A B C D"])
    q = question(entity="A B C D")
    trace = structural_trace(runner, sample)
    unavailable = audit_question(runner, sample, q, trace)
    assert unavailable["actual_memory_role"] is None
    assert unavailable["classification_reason"] == "full_entity_has_no_1_to_3_token_native_key"
    q["focal_key"] = ["c", "d"]
    explicit = audit_question(runner, sample, q, trace)
    assert explicit["actual_memory_role"] == "retain" and explicit["explicit_focal_suffix"]


def test_long_world_age_counts_same_key_writes_and_support_age_differs_from_eviction(runner):
    blocks = ["A work red."]
    for index in range(40):
        blocks.extend(["B likes music.", "A home blue."])
    sample = world(blocks)
    sample["metadata"]["long_form"] = True
    _, trace = capture_world(runner, sample)
    audit = audit_question(runner, sample, question(), trace)
    assert len(trace["blocks"]) == 81
    assert audit["long_form"]
    assert audit["writes_after_support"] == 40 and audit["writes_after_eviction"] == 38
    assert audit["writes_after_support_bucket"] == "[32,+inf)"
    assert audit["eviction_block_id"] == 4


@pytest.mark.parametrize("age,bucket", [(None, "unavailable"), (0, "[0,2)"), (1, "[0,2)"),
    (2, "[2,4)"), (3, "[2,4)"), (4, "[4,8)"), (7, "[4,8)"), (8, "[8,16)"),
    (15, "[8,16)"), (16, "[16,32)"), (31, "[16,32)"), (32, "[32,+inf)")])
def test_retention_age_bucket_edges(age, bucket):
    assert writes_after_support_bucket(age) == bucket
