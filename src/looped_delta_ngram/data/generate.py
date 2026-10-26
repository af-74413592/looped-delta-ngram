"""File-output adapter for the package CLI; generators themselves stay pure."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import hops, mixed, worlds

DATA_CONFIG_KEYS = {
    'dataset', 'generator', 'out', 'data', 'seed', 'counts', 'count', 'worlds',
    'train_worlds', 'eval_worlds', 'validation_worlds', 'test_worlds',
    'test_entities_worlds', 'test_templates_worlds', 'experiment_root',
}


def run_data(config: dict) -> dict:
    """Generate a new raw dataset from already-resolved flat configuration.

    dataset: controlled | random | curriculum | hops | mixed
    out: new JSON file. Curriculum uses data as its parent dataset path.
    Unspecified settings retain each legacy generator's own defaults.
    """
    unknown = set(config) - DATA_CONFIG_KEYS
    if unknown:
        raise ValueError(f'unknown data configuration keys: {sorted(unknown)}')
    kind = config.get('dataset', config.get('generator'))
    if kind not in ('controlled', 'random', 'curriculum', 'hops', 'mixed'):
        raise ValueError('dataset must be controlled, random, curriculum, hops, or mixed')
    if 'dataset' in config and 'generator' in config and config['dataset'] != config['generator']:
        raise ValueError('dataset and generator disagree')
    common = {'dataset', 'generator', 'out', 'seed', 'experiment_root'}
    specific = {
        'controlled': set(), 'random': {'counts'}, 'curriculum': {'data', 'worlds', 'count'},
        'hops': {'train_worlds', 'eval_worlds'},
        'mixed': {'counts', *(split + '_worlds' for split in mixed.SPLITS)},
    }
    if set(config) - common - specific[kind]:
        raise ValueError(f'configuration contains options not used by {kind}: {sorted(set(config)-common-specific[kind])}')
    if not config.get('out'):
        raise ValueError('data configuration requires out')
    output = Path(config['out']).resolve()
    if output.exists():
        raise FileExistsError('Refusing to overwrite an existing dataset')
    seed = {'seed': config['seed']} if 'seed' in config else {}
    parent_receipt = {}
    if kind == 'controlled':
        document = worlds.controlled_dataset(**seed)
    elif kind == 'random':
        kwargs = {**seed, **({'counts': tuple(config['counts'])} if 'counts' in config else {})}
        document = worlds.dataset(**kwargs)
    elif kind == 'curriculum':
        if not config.get('data'):
            raise ValueError('curriculum requires data pointing to the parent dataset')
        if 'worlds' in config and 'count' in config and config['worlds'] != config['count']:
            raise ValueError('worlds and count disagree')
        parent_path = Path(config['data']).resolve()
        raw = parent_path.read_bytes()
        parent = json.loads(raw.decode('utf-8'))
        kwargs = dict(seed)
        if 'worlds' in config or 'count' in config:
            kwargs['count'] = config.get('worlds', config.get('count'))
        document = worlds.expand(parent, **kwargs)
        parent_receipt = {'parent_data': str(parent_path), 'parent_sha256': hashlib.sha256(raw).hexdigest()}
    elif kind == 'hops':
        kwargs = {name: config[name] for name in ('seed', 'train_worlds', 'eval_worlds') if name in config}
        document = hops.build(**kwargs)
    else:
        flat = {split: config[split + '_worlds'] for split in mixed.SPLITS if split + '_worlds' in config}
        if 'counts' in config and flat:
            raise ValueError('Use either mixed counts or flat split_worlds settings, not both')
        overrides = config.get('counts', flat)
        if not isinstance(overrides, dict):
            raise ValueError('mixed counts must map split names to world counts')
        kwargs = dict(seed)
        if overrides:
            if set(overrides) - set(mixed.SPLITS):
                raise ValueError('Unknown mixed split in counts')
            kwargs['counts'] = {**mixed.DEFAULT_COUNTS, **overrides}
        document = mixed.build_dataset(**kwargs)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2)
    if 'examples' in document:
        summary = {'worlds': len(document['worlds']), 'qa_examples': len(document['examples']),
                   'episodes': len({example.get('episode_id', example['world_id']) for example in document['examples']})}
    else:
        summary = {'by_split': {split: {'episodes': len(samples),
                                        'worlds': len({worlds.world_key(sample) for sample in samples})}
                                for split, samples in document.items()}}
    return {'dataset': kind, 'out': str(output), 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
            **parent_receipt, **summary}
