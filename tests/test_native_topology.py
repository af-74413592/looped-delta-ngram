"""Topology identity and native collective participation fail before dispatch."""
from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from looped_delta_ngram.qwen38.mean_slot import distributed
from looped_delta_ngram.qwen38.mean_slot.adjoint import DirectBackward
from looped_delta_ngram.qwen38.mean_slot.schedule import (
    QueryBlock, Trajectory, UpdatePlan, WriteBlock,
)


def plans():
    query = QueryBlock((1, 2), (-100, 2))
    write = WriteBlock((1,))
    # Both plans contain one query and one source per wave. Only the left
    # plan's second query has a prior source write and a writer autograd path.
    left = UpdatePlan('qa', (Trajectory('a', (write, query)), Trajectory('b', (query, write))))
    right = UpdatePlan('qa', (Trajectory('a', (query, query)), Trajectory('b', (write, write))))
    return left, right


def test_uninitialized_topology_contract_is_json_and_rank_specific(monkeypatch):
    monkeypatch.setattr(distributed.dist, 'is_initialized', lambda: False)
    contract = distributed.DistributedTopology().contract()
    assert json.loads(json.dumps(contract)) == contract
    assert contract['global_rank'] == 0 and contract['world_size'] == 1
    assert contract['expert_group_ranks'] == contract['owner_group_ranks'] == [0]
    with pytest.raises(ValueError, match='initialized'):
        distributed.DistributedTopology(expert_parallel_size=4).validate()
    with pytest.raises(ValueError, match='initialized'):
        distributed.DistributedTopology(owner_group=object()).validate()
    with pytest.raises(ValueError, match='one and four'):
        distributed.DistributedTopology(expert_parallel_size=True).validate()


def fake_world(monkeypatch, *, rank=2, world=4):
    monkeypatch.setattr(distributed.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(distributed.dist, 'get_rank', lambda group=None: rank)
    monkeypatch.setattr(distributed.dist, 'get_world_size', lambda group=None: world)


def test_owner_dp_and_expert_groups_have_distinct_contracts(monkeypatch):
    fake_world(monkeypatch)
    owner_dp = distributed.DistributedTopology().contract()
    expert = distributed.DistributedTopology(expert_parallel_size=4).contract()
    assert owner_dp['expert_group_ranks'] == [2]
    assert owner_dp['owner_group_ranks'] == [0, 1, 2, 3]
    assert expert['expert_group_ranks'] == [0, 1, 2, 3]
    assert expert['global_rank'] == owner_dp['global_rank'] == 2


def test_nonmember_owner_group_is_rejected(monkeypatch):
    fake_world(monkeypatch)
    owner = object()
    monkeypatch.setattr(distributed.dist, 'get_rank', lambda group=None: -1 if group is owner else 2)
    with pytest.raises(ValueError, match='owner group'):
        distributed.DistributedTopology(owner_group=owner).contract()


def test_explicit_group_contract_records_global_members(monkeypatch):
    fake_world(monkeypatch, rank=5, world=8)
    expert, owners = object(), object()
    monkeypatch.setattr(distributed.dist, 'get_rank', lambda group=None: 5 if group is None else 1)
    monkeypatch.setattr(distributed.dist, 'get_world_size', lambda group=None: 4 if group is expert else 8)
    monkeypatch.setattr(distributed.dist, 'get_process_group_ranks',
                        lambda group: [4, 5, 6, 7] if group is expert else list(range(8)))
    contract = distributed.DistributedTopology(4, owners, expert).contract()
    assert contract['expert_group_ranks'] == [4, 5, 6, 7]
    assert contract['owner_group_ranks'] == list(range(8))
    assert contract['global_rank'] == 5


def test_aligned_wave_counts_still_check_owner_history(monkeypatch):
    fake_world(monkeypatch)
    captured = []

    def capture(peers, local, group=None):
        captured.append(local)
        peers[:] = [local] * 4

    monkeypatch.setattr(distributed.dist, 'all_gather_object', capture)
    topology = distributed.DistributedTopology(expert_parallel_size=4)
    left, right = plans()
    topology.validate_plan(left, DirectBackward())
    topology.validate_plan(right, DirectBackward())
    assert captured[0] != captured[1]
    monkeypatch.setattr(distributed.dist, 'all_gather_object',
                        lambda peers, local, group=None: peers.__setitem__(slice(None), [captured[0], captured[1]] * 2))
    with pytest.raises(ValueError, match='align'):
        topology.validate_plan(left, DirectBackward())


def test_native_query_graph_disagreement_fails_before_forward(monkeypatch):
    fake_world(monkeypatch)
    monkeypatch.setattr(distributed.dist, 'all_gather_object',
                        lambda peers, local, group=None: peers.__setitem__(slice(None), [False, True, True, True]))
    with pytest.raises(ValueError, match='backward participation'):
        distributed.DistributedTopology(expert_parallel_size=4).validate_query_graph(True)
    with pytest.raises(TypeError, match='boolean'):
        distributed.DistributedTopology(expert_parallel_size=4).validate_query_graph(1)


def test_direct_update_rejects_a_different_backend_topology(monkeypatch):
    fake_world(monkeypatch)
    backend = SimpleNamespace(topology=distributed.DistributedTopology())
    with pytest.raises(ValueError, match='topologies differ'):
        distributed.run_distributed_update(plans()[0], backend, None,
            topology=distributed.DistributedTopology(expert_parallel_size=4), backward=DirectBackward())


def topology_worker(rank, rendezvous, destination):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=45))
    try:
        topology = distributed.DistributedTopology(expert_parallel_size=4)
        left, right = plans()
        try:
            topology.validate_plan(left if rank == 0 else right, DirectBackward())
        except ValueError as error:
            assert 'align' in str(error)
        else:
            raise AssertionError('unequal writer histories must fail collectively')
        topology.validate_plan(left, DirectBackward())
        try:
            topology.validate_query_graph(rank != 0)
        except ValueError as error:
            assert 'backward participation' in str(error)
        else:
            raise AssertionError('mixed reader graph participation must fail collectively')
        topology.validate_query_graph(True)
        topology.validate_query_graph(False)
        contract = topology.contract()
        assert contract['global_rank'] == rank
        assert contract['expert_group_ranks'] == contract['owner_group_ranks'] == [0, 1, 2, 3]
        (Path(destination) / f'topology-{rank}.json').write_text(json.dumps(contract))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='Gloo required')
def test_four_rank_rejection_is_collective_and_recoverable(tmp_path):
    mp.spawn(topology_worker, args=((tmp_path / 'rendezvous').as_uri(), str(tmp_path)),
             nprocs=4, join=True)
    assert len(list(tmp_path.glob('topology-*.json'))) == 4
