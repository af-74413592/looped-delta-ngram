"""Public CLI continuation with real native model collectives and observations."""
from contextlib import contextmanager
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import signal
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from looped_delta_ngram.qwen38.mean_slot import cli, prepare, runtime, training
from looped_delta_ngram.qwen38.mean_slot.checkpoint import _content_sha256, _rng_state
from looped_delta_ngram.qwen38.mean_slot.distributed import DistributedTopology
from native_collective_fixture import CollectiveRuntime, validation_records, raw_records


def test_observation_restores_every_rng_mode_and_rejects_state_mutation():
    native = CollectiveRuntime()
    session = native.session()
    try:
        for mutation in ('none', 'parameter', 'optimizer', 'gradient'):
            before = _content_sha256(dict(module=session.module.state_dict(), optimizer=session.optimizer.state_dict(),
                                           rng=_rng_state(False)))
            def observe():
                with training.observation_guard(session):
                    random.random()
                    np.random.random()
                    torch.rand(4)
                    assert not session.module.training
                    parameter = next(session.module.parameters())
                    if mutation == 'parameter':
                        parameter.add_(1.)
                    elif mutation == 'optimizer':
                        session.optimizer.param_groups[0]['lr'] = 1.
                    elif mutation == 'gradient':
                        parameter.grad = torch.ones_like(parameter)
            if mutation == 'none':
                observe()
            else:
                with pytest.raises(RuntimeError, match='observation changed'):
                    observe()
            assert session.module.training
            assert before == _content_sha256(dict(module=session.module.state_dict(), optimizer=session.optimizer.state_dict(),
                                                  rng=_rng_state(False)))
    finally:
        native.close()


def test_signal_handlers_request_only_a_boundary_stop_and_restore_handlers():
    previous = signal.getsignal(signal.SIGTERM)
    with training._signals() as request:
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        assert request['stop'] is True
    assert signal.getsignal(signal.SIGTERM) == previous


def training_worker(rank, rendezvous, destination, mode):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=300))
    random.seed(170 + rank)
    np.random.seed(270 + rank)
    torch.manual_seed(370 + rank)
    target = Path(destination)
    native = CollectiveRuntime(topology=DistributedTopology(expert_parallel_size=4), collectives=True)
    native.identity = dict(model='native_collective_fixture', precision='float32')
    actual_backend = native.backend_factory
    def consuming_backend(*args, **kwargs):
        # Model setup and observers may consume RNG even without dropout.
        random.random()
        np.random.random()
        torch.rand(3)
        return actual_backend(*args, **kwargs)
    native.backend_factory = consuming_backend
    patch = pytest.MonkeyPatch()
    @contextmanager
    def build(config, **kwargs):
        yield native
    patch.setattr(runtime, 'build_runtime', build)
    patch.setattr(prepare, 'load_prepared', lambda *_: SimpleNamespace(
        prepared=dict(planned_endpoint_updates=5), stream=native.session().stream))
    patch.setattr(prepare, 'load_evaluation_records', lambda *_: validation_records())
    patch.setattr(prepare, 'load_raw_validation_records', lambda *_: raw_records())
    try:
        run = target / ('continuous' if mode == 'continuous' else 'segmented')
        args = ['train', '--out', str(run)]
        if mode == 'resume':
            args.extend(['--resume', str(run/'step_000003.pt')])
        else:
            args.extend(['--config', str(target/'config.json')])
        if mode == 'partial':
            args.extend(['--stop-after-step', '3'])
        summary = cli.main(args)
        assert summary['completed_updates'] == (3 if mode == 'partial' else 5)
        assert summary['evaluation_checkpoint'] == (None if mode == 'partial' else 'final.pt')
        assert native.model.statistics['backwards'] > 0
        assert native.model.statistics['source'] > 0 and native.model.statistics['query'] > 0
        assert native.model.statistics['logits'] > 0
        assert [row['step'] for row in summary['ledger']['observations']] == ([2] if mode == 'partial' else [2, 5])
        assert all(row['raw_target_tokens'] == 36864 for row in summary['ledger']['observations'])
        if mode == 'resume':
            # Final aliases are valid no-op resumes and must not overwrite an
            # existing immutable numbered checkpoint.
            again = cli.main(['train', '--out', str(run), '--resume', str(run/'final.pt')])
            assert again == summary
            state = _content_sha256(native.module.state_dict())
            original = (run/'train.jsonl').read_bytes()
            if rank == 0:
                (run/'train.jsonl').write_bytes(b'X' + original[1:])
            dist.barrier()
            with pytest.raises(RuntimeError, match='history hash differs'):
                cli.main(['train', '--out', str(run), '--resume', str(run/'final.pt')])
            assert _content_sha256(native.module.state_dict()) == state
            if rank == 0:
                (run/'train.jsonl').write_bytes(original)
            dist.barrier()
            with pytest.raises(ValueError, match='fixed-endpoint'):
                training.load_evaluation_checkpoint(native, run/'step_000003.pt', target/'prepared')
            assert _content_sha256(native.module.state_dict()) == state
            training.load_evaluation_checkpoint(native, run/'final.pt', target/'prepared')
            original_identity = native.identity
            if rank == 0:
                native.identity = dict(model='changed')
            with pytest.raises(ValueError, match='runtime'):
                training.load_evaluation_checkpoint(native, run/'final.pt', target/'prepared')
            native.identity = original_identity
            assert _content_sha256(native.module.state_dict()) == state
        (target/f'{mode}-rank-{rank}.json').write_text(json.dumps(dict(
            rank=rank, counters=native.model.statistics, parameters=sum(p.numel() for p in native.module.parameters()),
            rng_sha256=_content_sha256(_rng_state(False)))), encoding='utf8')
    finally:
        patch.undo()
        native.close()
        dist.destroy_process_group()


def _assert_exact(left, right):
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and left.shape == right.shape
        assert torch.equal(left, right)
        return
    assert type(left) is type(right)
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_exact(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            _assert_exact(first, second)
    else:
        assert left == right


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='Gloo is required')
def test_four_process_cli_resume_matches_continuous_training_exactly(tmp_path):
    prepared = tmp_path/'prepared'
    prepared.mkdir()
    (prepared/'prepared.json').write_text('{}\n', encoding='utf8')
    config = dict(planned_endpoint_updates=5, val_steps=[2], checkpoint_every=4,
                  prepared=str(prepared), calibration=str(prepared), backward_mode='direct')
    (tmp_path/'config.json').write_text(json.dumps(config), encoding='utf8')
    for mode in ('partial', 'resume', 'continuous'):
        mp.spawn(training_worker, args=((tmp_path/('rendezvous-'+mode)).as_uri(), str(tmp_path), mode),
                 nprocs=4, join=True)
        if mode == 'partial':
            partial = json.loads((tmp_path/'segmented/summary.json').read_bytes())
            assert partial['evaluation_checkpoint'] is None
            # A crash tail is outside the committed bytes and must be archived.
            with (tmp_path/'segmented/train.jsonl').open('ab') as stream:
                stream.write(b'{"uncommitted":true}\n')
    first, second = (tmp_path/'segmented', tmp_path/'continuous')
    assert (first/'train.jsonl').read_bytes() == (second/'train.jsonl').read_bytes()
    compared = 0
    for name in ('initial.pt', 'step_000002.pt', 'step_000004.pt', 'step_000005.pt', 'final.pt'):
        left, right = [torch.load(folder/name, map_location='cpu', weights_only=True) for folder in (first, second)]
        _assert_exact(left, right)
        compared += sum(value.numel() for payload in left['rank_payloads'] for value in payload['module'].values())
    for folder in (first, second):
        assert not (folder/'best.pt').exists() and not (folder/'selection.json').exists()
        summary = json.loads((folder/'summary.json').read_bytes())
        assert summary['evaluation_checkpoint'] == 'final.pt'
        assert summary['completed_updates'] == summary['planned_endpoint_updates'] == 5
    assert list((first/'recovery').rglob('uncommitted-train.jsonl'))
    for rank in range(4):
        continued, resumed = [json.loads((tmp_path/f'{mode}-rank-{rank}.json').read_bytes()) for mode in ('continuous', 'resume')]
        assert continued['rng_sha256'] == resumed['rng_sha256']
    (tmp_path/'resume-comparison.json').write_text(json.dumps(dict(max_abs_error=0., compared_parameter_elements=compared,
        compared_updates=5, compared_ranks=4, optimizer_exact=True, rng_exact=True, observations=[2, 5],
        qa_questions_per_observation=320, raw_target_tokens_per_observation=36864)), encoding='utf8')
