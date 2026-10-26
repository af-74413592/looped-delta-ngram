"""Checkpoint-compatible RNG and epoch-shuffle sampling.

``step`` is the number of completed updates in the current sampler stage. A
boundary shuffle belongs to the next update, never to checkpoint saving.
"""
from contextlib import contextmanager
import random

import torch


def reconstruct_sampler(seed, count, saved_step, saved_rng, saved_order=None):
    if count < 1 or not isinstance(saved_step, int) or saved_step < 0:
        raise ValueError('invalid sampler size or saved step')
    rng = random.Random(seed)
    order = list(range(count))
    rng.shuffle(order)
    for _ in range(count, saved_step, count):
        rng.shuffle(order)
    if rng.getstate() != saved_rng:
        raise ValueError('reconstructed sampler RNG differs from checkpoint')
    if saved_order is not None and list(saved_order) != order:
        raise ValueError('saved sampler order differs from reconstructed order')
    return rng, order


def sample_index(rng, order, global_step):
    if not order or global_step < 0:
        raise ValueError('nonempty sampler and nonnegative step required')
    if global_step and global_step % len(order) == 0:
        rng.shuffle(order)
    return order[global_step % len(order)]


def restore_sampler(payload, count):
    """Return ``rng, order, receipt`` without touching global Python/Torch RNG."""
    step = payload['step']
    local_step = payload.get('sampler_step', step)
    origin = payload.get('sampler_origin_global_step', 0)
    if local_step + origin != step:
        raise ValueError('sampler local step plus origin differs from global step')
    lineage = payload.get('lineage', {})
    staged = 'sampler_step' in payload or 'sampler_origin_global_step' in payload
    if staged and 'stage_seed' not in lineage and 'sampler_seed' not in payload:
        raise ValueError('stage sampler seed is missing')
    seed = payload.get('sampler_seed', lineage.get('stage_seed') if staged else payload['args']['seed'])
    rng, order = reconstruct_sampler(seed, count, local_step, payload['python_rng'],
                                     payload.get('sampler_order'))
    return rng, order, {'sampler_seed': seed, 'sampler_step': local_step,
                        'sampler_origin_global_step': origin,
                        'sampler_count': count, 'reconstruction_verified': True}


def capture_rng(rng):
    return {'python_rng': rng.getstate(), 'global_python_rng': random.getstate(),
            'torch_rng': torch.get_rng_state().clone(),
            'cuda_rng': [state.clone() for state in torch.cuda.get_rng_state_all()]
                        if torch.cuda.is_initialized() else []}


def restore_rng(state, rng):
    # Validate the CUDA topology before changing any RNG state.
    if state['cuda_rng'] and len(state['cuda_rng']) != torch.cuda.device_count():
        raise ValueError('visible CUDA device count differs from saved RNG list')
    rng.setstate(state['python_rng'])
    if 'global_python_rng' in state:
        random.setstate(state['global_python_rng'])
    torch.set_rng_state(state['torch_rng'].cpu())
    if state['cuda_rng']:
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda_rng']])


@contextmanager
def preserved_rng(rng):
    state = capture_rng(rng)
    try:
        yield
    finally:
        restore_rng(state, rng)
