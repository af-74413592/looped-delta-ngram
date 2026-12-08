"""Public CLI continuation with real native model collectives and observations."""
from contextlib import contextmanager
import copy
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import signal
import shutil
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


def _evaluation_state(native):
    return _content_sha256(dict(module=native.module.state_dict(), rng=_rng_state(False),
        gradients={name: parameter.grad for name, parameter in native.module.named_parameters()},
        versions={name: parameter._version for name, parameter in native.module.named_parameters()},
        modes={name: child.training for name, child in native.module.named_modules()}))


def _standalone_validation_boundaries(native, target, run, rank):
    prepared = target/'prepared'
    step = run/'step_000003.pt'
    resume_rejections = []
    for field in ('budget', 'native_state_cap'):
        changed_config = target/('changed-resume-'+field+'.json')
        if rank == 0:
            config = json.loads((run/'config.json').read_bytes())
            config[field] *= 2
            changed_config.write_text(json.dumps(config), encoding='utf8')
        dist.barrier()
        before = _evaluation_state(native)
        with pytest.raises(RuntimeError, match='saved training configuration differs'):
            cli.main(['train', '--config', str(changed_config), '--out', str(run), '--resume', str(step)])
        assert _evaluation_state(native) == before
        resume_rejections.append(field)

    initial = training.load_evaluation_checkpoint(native, run/'initial.pt', prepared, split='val', run=run)
    assert initial['completed_updates'] == 0 and initial['is_planned_endpoint'] is False
    assert initial['selects_checkpoint'] is False
    initial_bundle = torch.load(run/'initial.pt', map_location='cpu', weights_only=True)
    _assert_exact(native.module.state_dict(), initial_bundle['rank_payloads'][rank]['module'])
    published = cli.main(['evaluate', '--run', str(run), '--checkpoint', str(step), '--split', 'val',
                          '--out', str(target/'standalone-val')])
    assert published['questions'] == 320 and published['completed_updates'] == 3
    assert published['is_planned_endpoint'] is False and published['selects_checkpoint'] is False
    assert published['planned_endpoint_updates'] == 5
    protocol = json.loads((target/'standalone-val/protocol.json').read_bytes())
    for key in ('completed_updates', 'planned_endpoint_updates', 'is_planned_endpoint', 'selects_checkpoint'):
        assert protocol[key] == published[key]
    assert protocol['checkpoint']['checkpoint_name'] == 'step_000003.pt'
    summary = json.loads((run/'summary.json').read_bytes())
    assert summary['evaluation_checkpoint'] is None
    assert [row['step'] for row in summary['ledger']['observations']] == [2]

    checks = []
    def rejected(label, callback, match='preflight'):
        before = _evaluation_state(native)
        with pytest.raises(ValueError, match=match):
            callback()
        assert _evaluation_state(native) == before
        checks.append(label)

    rejected('default_endpoint_only', lambda: training.load_evaluation_checkpoint(native, step, prepared), 'fixed-endpoint')
    rejected('partial_final_alias', lambda: training.load_evaluation_checkpoint(native, run/'final.pt', prepared, split='val'), 'fixed-endpoint')
    for command, extra in (('evaluate', ['--split', 'test']), ('evaluate-drift', [])):
        rejected(command+'_endpoint_only', lambda command=command, extra=extra: cli.main([
            command, '--run', str(run), '--checkpoint', str(step), '--out', str(target/(command+'-rejected')), *extra]), 'fixed-endpoint')
    rejected('different_run', lambda: training.load_evaluation_checkpoint(native, step, prepared, split='val', run=target/'other-run'))

    original_identity = native.identity
    for field in ('budget', 'native_state_cap'):
        if rank == 0:
            native.identity = copy.deepcopy(original_identity)
            native.identity['online_policy'][field] *= 2
            native.identity['online_policy_sha256'] = runtime.identity_sha(native.identity['online_policy'])
        rejected('changed_'+field, lambda: training.load_evaluation_checkpoint(native, step, prepared, split='val'))
        native.identity = original_identity

    prepared_bytes = (prepared/'prepared.json').read_bytes()
    if rank == 0:
        (prepared/'prepared.json').write_bytes(b'{"changed":true}\n')
    dist.barrier()
    rejected('changed_prepared', lambda: training.load_evaluation_checkpoint(native, step, prepared, split='val'))
    if rank == 0:
        (prepared/'prepared.json').write_bytes(prepared_bytes)
    dist.barrier()

    def corrupted_copy(label, mutate, filename='step_000003.pt'):
        copied = target/('invalid-checkpoint-'+label)
        if rank == 0:
            shutil.copytree(run, copied)
            mutate(copied)
        dist.barrier()
        rejected(label, lambda: training.load_evaluation_checkpoint(native, copied/filename, prepared, split='val', run=copied))
        dist.barrier()

    def change_bundle(folder, mode):
        path = folder/'step_000003.pt'
        bundle = torch.load(path, map_location='cpu', weights_only=True)
        payload = bundle['rank_payloads'][3]
        if mode == 'topology':
            payload['manifest']['local_training_session']['execution_topology']['global_rank'] = 0
        else:
            tensor = next(value for value in payload['module'].values() if value.is_floating_point())
            tensor.reshape(-1)[0] = float('nan') if mode == 'nonfinite' else tensor.reshape(-1)[0] + 1.
        if mode in ('topology', 'nonfinite'):
            payload['payload_sha256'] = _content_sha256({key: value for key, value in payload.items() if key != 'payload_sha256'})
        if mode != 'outer_digest':
            bundle['payload_sha256'] = _content_sha256({key: value for key, value in bundle.items() if key != 'payload_sha256'})
        torch.save(payload, folder/'ranks/rank_3/step_000003.pt')
        torch.save(bundle, path)

    for mode in ('outer_digest', 'inner_digest', 'nonfinite', 'topology'):
        corrupted_copy(mode, lambda folder, mode=mode: change_bundle(folder, mode))
    corrupted_copy('history', lambda folder: (folder/'train.jsonl').write_bytes(b'changed\n'))
    corrupted_copy('observation_file', lambda folder: (folder/'validation/step_000002/generations.jsonl').write_bytes(b'changed\n'))
    corrupted_copy('missing_owner_shard', lambda folder: (folder/'ranks/rank_3/step_000003.pt').unlink())
    corrupted_copy('uncommitted_step', lambda folder: (folder/'latest.json').write_text(
        json.dumps(dict(checkpoint='step_000002.pt', completed_updates=2)), encoding='utf8'))
    corrupted_copy('renamed_checkpoint', lambda folder: shutil.copyfile(folder/'step_000003.pt', folder/'renamed.pt'), 'renamed.pt')
    return dict(initial_checkpoint_allowed=True, partial_val_cli_complete=True,
                changed_online_policy_resume_rejected=resume_rejections,
                public_val_questions=published['questions'], rejected_before_mutation=checks)


def training_worker(rank, rendezvous, destination, mode):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=300))
    random.seed(170 + rank)
    np.random.seed(270 + rank)
    torch.manual_seed(370 + rank)
    target = Path(destination)
    native = CollectiveRuntime(topology=DistributedTopology(expert_parallel_size=4), collectives=True)
    online = dict(budget=.3, native_state_cap=.1, accumulation='float32')
    native.identity = dict(model='native_collective_fixture', precision='float32', online_policy=online,
                           online_policy_sha256=runtime.identity_sha(online))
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
        standalone = _standalone_validation_boundaries(native, target, run, rank) if mode == 'partial' else None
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
            endpoint = training.load_evaluation_checkpoint(native, run/'final.pt', target/'prepared')
            assert endpoint['is_planned_endpoint'] is True and endpoint['completed_updates'] == 5
            assert endpoint['selects_checkpoint'] is False
            original_identity = native.identity
            if rank == 0:
                native.identity = dict(model='changed')
            with pytest.raises(ValueError, match='runtime'):
                training.load_evaluation_checkpoint(native, run/'final.pt', target/'prepared')
            native.identity = original_identity
            assert _content_sha256(native.module.state_dict()) == state
        (target/f'{mode}-rank-{rank}.json').write_text(json.dumps(dict(
            rank=rank, counters=native.model.statistics, parameters=sum(p.numel() for p in native.module.parameters()),
            rng_sha256=_content_sha256(_rng_state(False)), standalone_validation=standalone)), encoding='utf8')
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
                  prepared=str(prepared), calibration=str(prepared), backward_mode='direct',
                  budget=.3, native_state_cap=.1, accumulation='float32')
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
    boundaries = [json.loads((tmp_path/f'partial-rank-{rank}.json').read_bytes())['standalone_validation']
                  for rank in range(4)]
    assert all(value == boundaries[0] for value in boundaries)
    assert boundaries[0]['changed_online_policy_resume_rejected'] == ['budget', 'native_state_cap']
    (tmp_path/'resume-comparison.json').write_text(json.dumps(dict(max_abs_error=0., compared_parameter_elements=compared,
        compared_updates=5, compared_ranks=4, optimizer_exact=True, rng_exact=True, observations=[2, 5],
        qa_questions_per_observation=320, raw_target_tokens_per_observation=36864,
        standalone_validation={**boundaries[0], 'validated_ranks': 4})), encoding='utf8')
