from contextlib import contextmanager
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v85_first_place as evaluator


def record(blocks=(7, 19), support=(7,), *, source=(1, 7, 19), public=None):
    row, key = (2, 13), ("had", "home", "address")
    state = SimpleNamespace(row_keys={row:key}, counts={row:len(blocks)},
        appearance_slots={row:[SimpleNamespace(block_id=b) for b in
            (blocks[-2:] if len(blocks) >= 2 else [])]})
    index = {"final":{(row,key):{"run_write_block_ids":list(blocks)}},
        "writes":{(row,key):list(source)}}
    support_map = {"status":"verified", "by_key":{(row,key):set(support)}}
    trace = {"position":0, "row":row, "key":key}
    return evaluator.route_records(state, [trace], index, support_map)[0]


def result(route, p):
    return {"first_place_route":route, "probability":p,
        "logprob":math.log(p), "nll":-math.log(p), "probability_gt_half":p > .5}


def test_actual_current_lifetime_ordinal_not_global_source_or_slot():
    first = record((7,19), (7,), source=(1,3,7,19))
    assert first["support_write_ordinal"] == 1
    assert first["support_write_class"] == "first"
    assert first["target_slot"] == "old"
    older_after_many = record((1,3,7,19), (7,))
    assert older_after_many["target_slot"] == "old"
    assert older_after_many["support_write_class"] == "later"
    assert older_after_many["support_write_ordinal"] == 3


@pytest.mark.parametrize("blocks,support,status", [
    ((1,3,7),(1,),"support_evicted_from_slots"),
    ((3,7),(1,),"support_lost_before_current_lifetime"),
    ((3,7),(),"support_never_on_key"),
    ((7,),(7,),"single_write_support_mixed"),
    ((7,),(1,),"single_write_without_support"),
    ((3,7),(3,7),"ambiguous_support_public_slots")])
def test_unavailable_not_correct_slot(blocks, support, status):
    observed = record(blocks, support)
    assert observed["status"] == status
    assert not observed["support_available"]
    if len(blocks) == 1:
        assert observed["forced_index"] is None


def test_no_hit_does_not_leak_support():
    observed = evaluator.route_records(SimpleNamespace(), [{"position":0,"row":None}],
        {}, {"status":"verified","by_key":{}})[0]
    assert observed["status"] == "no_hit"
    assert not observed["support_available"]
    assert observed["forced_index"] is None


class OldGate:
    force_open = False
    force_mixed = False

    def route(self, codes, hidden, available):
        selected = torch.zeros(len(hidden), dtype=torch.long)
        return torch.nn.functional.one_hot(selected, 3).float(), selected, torch.zeros(len(hidden),3)


class NewGate(OldGate):
    def route(self, *args):
        raise AssertionError("V8 must never call legacy route")

    def read_forward(self, values, codes, hidden, hits, available, **kwargs):
        selected = torch.zeros(len(hidden), dtype=torch.long)
        return values[:,0], torch.tensor(7.), "retained-prefix", {"selected":selected,"other":"kept"}


@pytest.mark.parametrize("gate", [OldGate(), NewGate()])
def test_oracle_hooks_actual_candidate_and_restore_after_error(gate):
    values = torch.tensor([[[10.],[20.],[30.]], [[40.],[50.],[60.]]])
    available = torch.ones(2,3,dtype=torch.bool)
    rows = [{"forced_index":2},{"forced_index":None}]
    with torch.no_grad():
        with evaluator.force_oracle_route(gate, rows) as calls:
            if isinstance(gate, NewGate):
                injected, aux, prefix, diagnostic = gate.read_forward(values, None, torch.zeros(2,1),
                    torch.ones(2,dtype=torch.bool), available)
                assert injected.tolist() == [[30.],[40.]]
                assert aux == 7 and prefix == "retained-prefix"
                assert diagnostic["selected"].tolist() == [2,0]
            else:
                weights, selected, _ = gate.route(None, torch.zeros(2,1), available)
                assert selected.tolist() == [2,0]
                assert weights.tolist() == [[0.,0.,1.],[1.,0.,0.]]
            assert calls[0]["forced_positions"] == 1
            assert calls[0]["changed_positions"] == 1
        assert "route" not in vars(gate) and "read_forward" not in vars(gate)
        with pytest.raises(RuntimeError, match="abort"):
            with evaluator.force_oracle_route(gate, rows):
                raise RuntimeError("abort")
        assert "route" not in vars(gate) and "read_forward" not in vars(gate)


def test_oracle_rejects_unavailable_candidate():
    gate = OldGate()
    with torch.no_grad(), evaluator.force_oracle_route(gate, [{"forced_index":2}]):
        with pytest.raises(ValueError, match="unavailable"):
            gate.route(None, torch.zeros(1,1), torch.tensor([[True,False,False]]))


def test_pair_excludes_coverage_or_key_changes():
    good = record()
    changed_key = {**good, "key":["another"]}
    evicted = record((1,3,7), (1,))
    rows = [
        {"id":"a", "conditions":{"original":result(good,.2),"input_only":result(good,.7)}},
        {"id":"b", "conditions":{"original":result(good,.4),"input_only":result(changed_key,.8)}},
        {"id":"c", "conditions":{"original":result(evicted,.1),"input_only":result(good,.9)}}]
    summary = evaluator.summarize_paired(rows)
    assert summary["groups"]["all_120_descriptive"]["n"] == 3
    pair = summary["groups"]["same_correct_public_slot"]
    assert pair["n"] == 1
    assert pair["delta_mean_probability"] == pytest.approx(.5)
    assert pair["delta_mean_nll"] == pytest.approx(math.log(.2/.7))
    assert pair["probability_gt_half_gained"] == 1
    assert len(summary["excluded_pairs"]) == 2
    assert summary["groups"]["exact_two_writes/old"]["n"] == 1
    assert summary["groups"]["exact_two_writes/new"]["n"] == 0


def test_half_is_strict_and_empty_metrics_defined():
    summary = evaluator.metrics([result(record(),.5)])
    assert summary["probability_gt_half"]["numerator"] == 0
    assert evaluator.metrics([])["mean_nll"] is None


def test_pair_guard_rejects_outer_e_only_and_v8_reader(monkeypatch):
    class V7:
        pass
    class V8(V7):
        pass
    original = lambda: None
    runtime = SimpleNamespace(V7Runner=V7, event_successor_features=original)
    monkeypatch.setitem(sys.modules,"v7_runtime",runtime)
    monkeypatch.setitem(sys.modules,"v8_readout",SimpleNamespace(V8Runner=V8))
    monkeypatch.setitem(sys.modules,"looped_delta_ngram.memory.next_token",
        SimpleNamespace(event_successor_features=original))
    evaluator.validate_paired_runner(V7(),{"checkpoint_step":48322})
    with pytest.raises(ValueError,match="unmodified"):
        evaluator.validate_paired_runner(V8(),{"checkpoint_step":48322})
    runtime.event_successor_features = lambda: None
    with pytest.raises(ValueError,match="already patched"):
        evaluator.validate_paired_runner(V7(),{"checkpoint_step":48322})


def test_real_historical_120_token_boundaries(monkeypatch):
    """Validate location extraction against saved native tokenizer outputs."""
    archive = Path(__file__).resolve().parents[3] / "reports/v75_slot_oracle_20261114/outputs.jsonl"
    if not archive.is_file():
        pytest.skip("historical compact fixture is unavailable")
    rows = [json.loads(line) for line in archive.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["family"] == "controlled_relation_time" and r["reference"]["kind"] == "memory"]
    assert len(rows) == 120
    current = {}
    monkeypatch.setitem(sys.modules,"v7_text_contract",SimpleNamespace(
        render_question=lambda q,arm: {**q,"recall":[" " + s.lstrip(" ") for s in q["recall"]]},
        target_text=lambda q,arm: current["row"]["tf_plan"]["target_text"]))
    runner = SimpleNamespace(readout_arm="R", pilot=SimpleNamespace(eos=151645,
        tokenizer=SimpleNamespace(decode=lambda ids:str(ids[0]))),
        target_encoding=lambda q:current["row"]["tf_plan"]["encoded"])
    for row in rows:
        current["row"] = row
        plan = evaluator.first_place_plan(runner, row["reference"])
        old = row["tf_plan"]
        idx = plan["target_index"]
        assert plan["prefix_ids"] == old["prompt_ids"] + old["target_ids"][:idx]
        assert plan["gold_token_id"] == old["target_ids"][idx]
        assert plan["read_position"] == len(old["prompt_ids"]) + idx - 1
        assert plan["place_start_character"] < old["body_span"][1]


def test_first_place_no_gold_suffix_forward(monkeypatch):
    @contextmanager
    def scope(*args):
        yield
    monkeypatch.setitem(sys.modules,"eval_v8_selector",SimpleNamespace(suppress_legacy_trace=scope))
    monkeypatch.setitem(sys.modules,"v8_readout",SimpleNamespace(qa_scope=scope))
    gate = OldGate()
    seen = []
    row, key = (0,1), ("address",)
    state = SimpleNamespace(row_keys={row:key}, counts={row:2},
        appearance_slots={row:[SimpleNamespace(block_id=0),SimpleNamespace(block_id=2)]})
    def run_base(embeddings, residual):
        seen.append(embeddings.tolist())
        weights, _, _ = gate.route(None, embeddings, torch.ones(len(embeddings),3,dtype=torch.bool))
        return weights, None
    runner = SimpleNamespace(writer=SimpleNamespace(readout_gate=gate),
        native=lambda state,ids:None,
        memory=SimpleNamespace(read_trace=lambda state,ids,**kwargs:[{"position":i,"row":row,"key":key} for i in range(len(ids))]),
        pilot=SimpleNamespace(embeddings=lambda ids:torch.tensor(ids)[:,None].float(),
            run_base=run_base, logit=lambda hidden:hidden))
    plan = {"prefix_ids":[8,9],"gold_token_id":2}
    index = {"final":{(row,key):{"run_write_block_ids":[0,2]}},"writes":{(row,key):[0,2]}}
    support = {"status":"verified","by_key":{(row,key):{2}}}
    score = evaluator.score_first_place(runner,state,plan,index,support)
    assert seen == [[[8.],[9.]]]
    assert score["probability"] == pytest.approx(math.e/(math.e+2))
    assert score["first_place_route"]["forced_index"] == 2
    assert score["oracle_path"]["first_place_actual_index"] == 2
