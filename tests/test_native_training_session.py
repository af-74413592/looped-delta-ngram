"""Public session coverage, including actual four-process owner collectives."""
from datetime import timedelta
import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from looped_delta_ngram.qwen38.mean_slot.data import (
    FrozenTokenizedData, StreamRecipe, TokenizedQA, TokenizedRaw, TokenizedUpdateStream)
from looped_delta_ngram.qwen38.mean_slot.distributed import DistributedTopology
from looped_delta_ngram.qwen38.mean_slot.runner import TrainingSession
from looped_delta_ngram.qwen38.mean_slot.schedule import QueryResult


class Writer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor([.4, .6]))
        self.unused = torch.nn.Parameter(torch.tensor([2.]))


class NativeCollectiveIdentity(torch.autograd.Function):
    """Exercise matching native forward/backward calls without a large model."""
    @staticmethod
    def forward(ctx, value):
        dist.all_reduce(value.new_zeros(()))
        return value.clone()

    @staticmethod
    def backward(ctx, gradient):
        dist.all_reduce(gradient.new_zeros(()))
        return gradient


class Backend:
    def __init__(self, writer, topology, scale=1., collectives=False):
        self.writer, self.topology, self.scale = writer, topology, scale
        self.execution_topology = 'single_process' if topology.expert_parallel_size == 1 else 'expert_parallel'
        self.collectives = collectives
        self.source_calls = self.query_calls = 0

    def create_state(self, owner_id):
        return self.writer.value.new_zeros(2)

    def source_batch(self, inputs):
        self.source_calls += len(inputs)
        return tuple(item.block.token_ids for item in inputs)

    def write_batch(self, inputs, encoded):
        return tuple(self.writer.value * self.scale for item in inputs)

    def query_batch(self, inputs):
        result = []
        for item in inputs:
            value = NativeCollectiveIdentity.apply(item.state) if self.collectives else item.state
            result.append(QueryResult(value.square().sum() * item.block.target_count, item.block.target_count))
            self.query_calls += 1
        return tuple(result)


def make_session(topology=None, *, targets=1, scale=1., source=True, collectives=False):
    topology = DistributedTopology() if topology is None else topology
    module = Writer()
    optimizer = torch.optim.AdamW(module.parameters(), lr=.01, weight_decay=.01)
    records = tuple(TokenizedQA(str(i), str(i), ((0,),) if source else (), (0, 1), (1,) * targets)
                    for i in range(4))
    data = FrozenTokenizedData(records, (TokenizedRaw('raw', (0, 1) * 257),))
    stream = TokenizedUpdateStream(data, StreamRecipe(seed=17, order='fixed', exhaustion='cycle', raw_prefix_tokens=1))
    backends = []

    def backend_factory(bridge):
        assert bridge is None
        backend = Backend(module, topology, scale, collectives)
        backends.append(backend)
        return backend

    session = TrainingSession(module, optimizer, stream, backend_factory=backend_factory,
        manifest={'fixture': 'public_session'}, backward_mode='direct', query_batch_size=1,
        clip_norm=100., include_cuda_rng=False, topology=topology)
    return session, backends


def test_session_binds_single_process_topology_and_restores(tmp_path):
    session, backends = make_session()
    assert session.manifest['local_training_session']['execution_topology'] == session.topology.contract()
    initial = session.save(tmp_path / 'initial.pt')
    result = session.step()
    assert result.completed_updates == 1 and result.target_count == 4
    assert result.optimizer_step_applied and backends[0].query_calls == 4
    assert session.module.unused.item() == 2.
    session.restore(initial)
    assert session.completed_updates == 0
    torch.testing.assert_close(session.module.value, torch.tensor([.4, .6]), rtol=0, atol=0)


def test_session_rejects_discarded_expert_topology_before_forward():
    session, _ = make_session()
    backend = Backend(session.module, session.topology)
    backend.execution_topology, backend.topology = 'expert_parallel', None
    session.backend_factory = lambda bridge: backend
    with pytest.raises(ValueError, match='retain.*DistributedTopology'):
        session.step()
    assert backend.source_calls == backend.query_calls == 0
    assert session.completed_updates == 0 and session.boundary.failed
    assert not session.optimizer.state


def test_ep4_backend_rejects_local_optimizer_helper():
    from looped_delta_ngram.qwen38.mean_slot.adjoint import DirectBackward
    from looped_delta_ngram.qwen38.mean_slot.schedule import run_optimizer_update
    session, _ = make_session()
    backend = Backend(session.module, DistributedTopology(expert_parallel_size=4))
    with pytest.raises(ValueError, match='run_distributed_update'):
        run_optimizer_update(session.stream.peek(), backend, session.optimizer, backward=DirectBackward())
    assert backend.source_calls == backend.query_calls == 0


def session_worker(rank, rendezvous, destination):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=90))
    try:
        topology = DistributedTopology(expert_parallel_size=4)
        session, backends = make_session(topology, targets=rank + 1, scale=rank + 1., collectives=True)
        contract = session.manifest['local_training_session']['execution_topology']
        assert contract == topology.contract()
        assert contract['expert_parallel_size'] == 4 and contract['global_rank'] == rank
        assert contract['owner_group_ranks'] == contract['expert_group_ranks'] == [0, 1, 2, 3]

        expected = Writer()
        expected_optimizer = torch.optim.AdamW(expected.parameters(), lr=.01, weight_decay=.01)
        # Every rank supplies four owners, with rank+1 targets each. Its loss
        # is (rank+1)^2 * ||p||^2, so the target-weighted global multiplier is 10.
        (10. * expected.value.square().sum()).backward()
        expected_norm = torch.nn.utils.clip_grad_norm_(expected.parameters(), 100.)
        expected_optimizer.step()
        result = session.step()
        assert result.completed_updates == 1 and result.optimizer_step_applied
        assert result.target_count == 4 * (rank + 1)
        assert result.gradient_norm == pytest.approx(float(expected_norm), rel=1e-6, abs=1e-7)
        assert backends[0].source_calls == backends[0].query_calls == 4
        for actual, correct in zip(session.module.parameters(), expected.parameters()):
            torch.testing.assert_close(actual, correct, atol=1e-7, rtol=0)
        for name in ('exp_avg', 'exp_avg_sq', 'step'):
            torch.testing.assert_close(session.optimizer.state[session.module.value][name],
                                       expected_optimizer.state[expected.value][name], atol=1e-7, rtol=1e-6)
        assert session.module.unused not in session.optimizer.state
        gathered = [torch.empty_like(session.module.value) for _ in range(4)]
        dist.all_gather(gathered, session.module.value.detach())
        assert all(torch.equal(gathered[0], value) for value in gathered)

        before_save = session.module.value.detach().clone()
        path = session.save(Path(destination) / f'checkpoint-{rank}.pt')
        saved = torch.load(path, weights_only=True)
        assert saved['manifest']['local_training_session']['execution_topology'] == contract
        with torch.no_grad():
            session.module.value.zero_()
        session.restore(path)
        torch.testing.assert_close(session.module.value, before_save, atol=0, rtol=0)
        assert session.completed_updates == 1

        changed, _ = make_session(DistributedTopology(expert_parallel_size=1), targets=rank + 1)
        before = changed.module.value.detach().clone()
        with pytest.raises(ValueError, match='manifest differs'):
            changed.restore(path)
        assert changed.completed_updates == 0 and torch.equal(changed.module.value, before)

        # A declared EP1 backend cannot silently bypass the EP4 session.
        mismatched, _ = make_session(topology)
        backend = Backend(mismatched.module, DistributedTopology())
        mismatched.backend_factory = lambda bridge: backend
        with pytest.raises(ValueError, match='topology differs'):
            mismatched.step()
        assert backend.source_calls == backend.query_calls == 0
        assert mismatched.completed_updates == 0

        # All ranks reject incompatible schedules before any native call.
        invalid, invalid_backends = make_session(topology, source=rank != 0, collectives=True)
        with pytest.raises(ValueError, match='align'):
            invalid.step()
        assert invalid.completed_updates == 0 and invalid.boundary.failed
        assert invalid_backends[0].source_calls == invalid_backends[0].query_calls == 0
        (Path(destination) / f'session-{rank}.json').write_text(json.dumps({
            'rank': rank, 'targets': result.target_count, 'gradient_norm': result.gradient_norm,
            'parameters': session.module.value.tolist(), 'topology': contract,
            'restore_verified': True, 'incompatible_topology_rejected': True,
            'incompatible_schedule_rejected': True}))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='Gloo is required')
def test_four_process_public_training_session(tmp_path):
    mp.spawn(session_worker, args=((tmp_path / 'rendezvous').as_uri(), str(tmp_path)), nprocs=4, join=True)
    assert len(list(tmp_path.glob('session-*.json'))) == 4
