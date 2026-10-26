"""Configuration entry points for the preserved frozen-backbone baselines.

The two feasibility implementations keep their original GenerationConfig calls.
In particular, model-config generation warnings are a known compatibility
behavior and are not fixed as part of this packaging-only change. The legacy
full-context baseline likewise retains its 18-token limit and pad=eos settings.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from ..data.schema import load_episodes
from .scoring import score

BASELINE_CONFIG_KEYS = {
    'baseline', 'model', 'data', 'out', 'root', 'experiment_root', 'splits',
    'conditions', 'device', 'batch_size', 'max_new_tokens', 'max_tokens', 'seed',
    'validate_only', 'no_system_prompt', 'max_per_split_hop', 'max_worlds_per_family',
    'eval_size', 'input_mode', 'writer_bundle', 'score_mode', 'temperature',
    'gate_policy', 'diagnostics',
}


def full_context_baseline(pilot, samples):
    """The original runner full-context generation and scoring, unchanged."""
    import torch

    with torch.no_grad():
        predictions = []
        for sample in samples:
            for qa in sample['questions']:
                content = '\n'.join(sample['facts'])+'\n'+qa['question']
                text = pilot.tokenizer.apply_chat_template([{'role':'user','content':content}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = torch.tensor([pilot.ids(text)], device=pilot.device)
                out = pilot.base.generate(ids, attention_mask=torch.ones_like(ids),max_new_tokens=18, do_sample=False,
                                          pad_token_id=pilot.eos, eos_token_id=pilot.eos)
                toks = out[0, ids.shape[1]:].tolist()
                predictions.append({'text': pilot.tokenizer.decode(toks, skip_special_tokens=True),
                                    'completed': pilot.eos in toks, 'target': qa['target'],
                                    'color': qa['color'], 'entity': qa['entity']})
        return {**score(predictions), 'predictions': predictions}


def _validate_common(config, supported):
    unknown = set(config) - supported
    if unknown:
        raise ValueError(f'unsupported baseline configuration keys: {sorted(unknown)}')
    if not config.get('data') or not config.get('out'):
        raise ValueError('baseline requires data and out')
    if not config.get('validate_only', False) and not config.get('model'):
        raise ValueError('baseline inference requires an explicit resolved model path')
    for key in ('validate_only', 'no_system_prompt', 'diagnostics'):
        if key in config and type(config[key]) is not bool:
            raise ValueError(f'{key} must be boolean')
    if 'seed' in config and type(config['seed']) is not int:
        raise ValueError('seed must be an integer')
    for key in ('splits', 'conditions'):
        if key in config and (not isinstance(config[key], list) or not config[key] or
                              not all(isinstance(value, str) for value in config[key])):
            raise ValueError(f'{key} must be a nonempty list of strings')


def _probe_options(config, kind):
    supported = {'baseline', 'model', 'data', 'out', 'root', 'experiment_root', 'splits',
                 'conditions', 'device', 'batch_size', 'max_new_tokens', 'max_tokens',
                 'seed', 'validate_only'}
    supported |= {'no_system_prompt', 'max_per_split_hop'} if kind == 'hops' else {'max_worlds_per_family'}
    _validate_common(config, supported)
    defaults = {'model': None, 'splits': ['validation', 'test_entities', 'test_templates'] if kind == 'hops' else ['validation'],
                'conditions': ['full_context', 'query_only'], 'device': 'cuda:0', 'batch_size': 8,
                'max_new_tokens': 32 if kind == 'hops' else 160, 'seed': 17, 'validate_only': False,
                'no_system_prompt': False, 'max_per_split_hop': None, 'max_worlds_per_family': 0}
    options = {**defaults, **config}
    if 'max_tokens' in config:
        if 'max_new_tokens' in config and config['max_tokens'] != config['max_new_tokens']:
            raise ValueError('max_tokens and max_new_tokens disagree')
        options['max_new_tokens'] = config['max_tokens']
    for key in ('batch_size', 'max_new_tokens'):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if set(options['conditions']) - {'full_context', 'query_only'}:
        raise ValueError('baseline conditions must be full_context and/or query_only')
    options['data'], options['out'] = Path(options['data']).resolve(), Path(options['out']).resolve()
    if options['model'] is not None:
        options['model'] = Path(options['model']).resolve()
    declared_root = config.get('experiment_root', config.get('root'))
    if declared_root is None:
        paths = [str(options['data'].parent), str(options['out'].parent)]
        if options['model'] is not None:
            paths.append(str(options['model'].parent))
        try:
            declared_root = os.path.commonpath(paths)
        except ValueError:
            declared_root = options['data'].parent
    # Package config already resolves each path. This common root is legacy
    # provenance metadata only, not a new containment restriction.
    options['root'] = Path(declared_root).resolve()
    return SimpleNamespace(**options)


def _run_legacy_full_context(config):
    supported = {'baseline', 'model', 'data', 'out', 'root', 'experiment_root', 'splits',
                 'device', 'seed', 'validate_only', 'eval_size', 'input_mode', 'writer_bundle',
                 'score_mode', 'temperature', 'gate_policy', 'diagnostics', 'max_tokens', 'max_new_tokens'}
    _validate_common(config, supported)
    if any(config[key] != 18 for key in ('max_tokens', 'max_new_tokens') if key in config):
        raise ValueError('legacy_full_context preserves the historical 18-token limit')
    data_path, output = Path(config['data']).resolve(), Path(config['out']).resolve()
    if output.exists():
        raise FileExistsError('Use a new baseline output directory')
    samples = load_episodes(data_path, config.get('splits', ['validation', 'test']))
    if any(sample['episode_format'] != 'legacy_color' for sample in samples):
        raise ValueError('legacy_full_context expects the legacy color episode format')
    grouped = defaultdict(list)
    for sample in samples:
        grouped[sample['split']].append(sample)
    limit = config.get('eval_size', 0)
    if type(limit) is not int or limit < 0:
        raise ValueError('eval_size must be a nonnegative integer')
    if limit:
        grouped = {split: selected[:limit] for split, selected in grouped.items()}
    manifest = {'baseline': 'legacy_full_context', 'data': str(data_path),
                'data_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
                'selected_episode_ids': [sample['id'] for selected in grouped.values() for sample in selected],
                'expected_generations': sum(len(sample['questions']) for selected in grouped.values() for sample in selected),
                'model': config.get('model'), 'max_new_tokens': 18, 'do_sample': False,
                'pad_policy': 'pad_token_id equals eos_token_id, as in the legacy runner',
                'generation_config_policy': 'unchanged legacy generate call; model-config warnings may remain',
                'system_prompt': None, 'thinking_enabled': False,
                'status': 'validated' if config.get('validate_only', False) else 'starting'}
    output.mkdir(parents=True)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    if config.get('validate_only', False):
        return {**manifest, 'model_loaded': False, 'out': str(output)}
    from ..model.pilot import Pilot
    pilot = Pilot(config['model'], config.get('device', 'cuda:0'), config.get('input_mode', 'recompose'),
                  config.get('seed', 17), config.get('writer_bundle'), config.get('score_mode', 'scaled_dot'),
                  config.get('temperature', 1.0), config.get('gate_policy', 'learned'), config.get('diagnostics', False))
    pilot.eval().requires_grad_(False)
    by_split = {split: full_context_baseline(pilot, selected) for split, selected in grouped.items()}
    result = {'status': 'complete', 'baseline': 'legacy_full_context', 'metrics_by_split': by_split}
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    manifest['status'] = 'complete'
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return result


def run_baseline(config: dict) -> dict:
    """Run legacy_full_context, hops, or mixed from resolved flat config.

    No argument parsing occurs here. validate_only performs dataset selection
    and artifact preparation without importing Torch or loading a model.
    """
    kind = config.get('baseline')
    if kind == 'legacy_full_context':
        return _run_legacy_full_context(config)
    if kind == 'hops':
        from . import _hop_baseline
        return _hop_baseline.run(_probe_options(config, kind))
    if kind == 'mixed':
        from . import _mixed_baseline
        return _mixed_baseline.run(_probe_options(config, kind))
    raise ValueError('baseline must be legacy_full_context, hops, or mixed')
