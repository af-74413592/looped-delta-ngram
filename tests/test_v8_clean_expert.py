"""Exercise the inference switch against the real CPU tiny-Qwen clean runner."""
import numpy as np
import pytest
import torch

from test_v8_clean_runtime_8b import clean
from v8_clean_expert import attach_expert, ExpertCodes, Record, RowIndex


@pytest.fixture
def runner():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    value = clean()
    yield value
    value.close()
    torch.set_num_threads(threads)


WORLD = {"id":"world", "blocks":["ab", "ac"]}


@torch.no_grad()
def test_switch_off_matches_existing_generation(runner):
    state = runner.write_world(WORLD)
    expected = runner.generate_question(state, "A?", limit=3)
    with attach_expert(runner, None, enabled=False):
        got = runner.generate_question(runner.write_world(WORLD), "A?", limit=3)
    assert expected == got


class ConstantCodes:
    units = 100
    def __init__(self):
        self.source_calls = self.query_calls = 0

    def reset(self):
        pass

    def capture(self, ids, positions, *, query=False):
        self.source_calls += int(not query)
        self.query_calls += int(query)
        return np.broadcast_to(np.arange(32,dtype=np.uint16),(len(positions),36,32))


@torch.no_grad()
def test_source_is_exact_and_updates_latest_codes(runner):
    expected = runner.write_world(WORLD)
    provider = ConstantCodes()
    with attach_expert(runner, provider):
        state = runner.write_world(WORLD)
    assert provider.source_calls == 2 and provider.query_calls == 0
    assert set(state.expert_index.records) == set(expected.delta)
    for key in expected.delta:
        assert torch.equal(state.delta[key],expected.delta[key])
        assert torch.equal(state.masks[key],expected.masks[key])
    row = runner.trace(state,runner.pilot.ids("a"))[0]["row"]
    assert state.expert_index.records[row].block == 1
    assert state.expert_index.records[row].contributors == (0,1)


@torch.no_grad()
def test_only_exact_misses_can_borrow(runner):
    provider = ConstantCodes()
    with attach_expert(runner, provider):
        state = runner.write_world(WORLD).detach()
        ids = runner.pilot.ids("az")
        exact = runner.memory.read(state, ids)
        assert [r["row"] is None for r in runner.trace(state,ids)] == [False,True]
        got = runner.native(state,ids)
        assert torch.equal(got[0],exact[0])
        assert exact[1].count_nonzero() == 0
        order = state.expert_index.search[0]
        assert torch.equal(got[1],state.delta[order[0]]*state.masks[order[0]])
        assert got[1].count_nonzero() > 0 and provider.query_calls == 1


@torch.no_grad()
def test_clean_cache_top_codes_use_original_stable_tie_rule(runner):
    model = runner.pilot.base.model
    provider = ExpertCodes(model, torch.zeros(2,24), k=4)
    ids = runner.pilot.ids("abc")
    initial = provider.capture(ids[:2], [0,1],query=True)
    last = provider.capture(ids, [2],query=True)
    assert initial.shape == (2,2,4) and last.shape == (1,2,4)
    activations = []
    hooks=[layer.mlp.down_proj.register_forward_pre_hook(lambda _,args:activations.append(args[0][0].clone()))
           for layer in model.layers]
    try:
        model(input_ids=torch.tensor([ids]),use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    expected=np.stack([np.sort(np.argsort(-a.float().numpy(),axis=-1,kind="stable")[:,:4],axis=-1)
                       for a in activations],axis=1)
    np.testing.assert_array_equal(provider.capture(ids,[0,1,2]),expected)


def test_inverted_overlap_matches_original_layerwise_intersections_and_ties():
    rng = np.random.default_rng(17)
    def code():
        return np.stack([np.sort(rng.choice(64,32,replace=False)) for _ in range(36)]).astype(np.uint16)
    records = {(i%3,i):Record(tuple(range(i%3+1)),i%5,i%7,code(),()) for i in range(19)}
    records[(2,19)] = Record((0,1,2),10,7,records[(0,0)].code,())
    q = [records[(0,0)].code,code(),code()]
    index = RowIndex(records,64)
    expected = []
    for query in q:
        scores = {k:sum(len(np.intersect1d(x,y)) for x,y in zip(query,r.code)) for k,r in records.items()}
        row = min(records,key=lambda k:(-scores[k],-len(records[k].key),-records[k].block,-records[k].position,k))
        expected.append((row,scores[row]))
    assert index.best(q) == expected
