"""Flat YAML configuration; resume defaults are resolved by the checkpoint loader."""
import os
import math
import re
from pathlib import Path
import yaml

PATH_KEYS = {'model', 'writer_bundle', 'checkpoint', 'data', 'out', 'run', 'source', 'source_run', 'root', 'output',
             'parent', 'reference', 'initial', 'final', 'baseline_run', 'data_path'}
COMMON_KEYS = {'model', 'writer_bundle', 'checkpoint', 'data', 'out', 'root',
    'experiment_root', 'device', 'seed', 'num_threads', 'compatibility',
    'input_mode', 'score_mode', 'retrieval_space', 'temperature', 'gate_policy', 'diagnostics', 'max_tokens',
    'eval_size', 'conditions', 'baseline'}
COMMAND_KEYS = {
    'train': COMMON_KEYS | {'stage', 'initialization', 'steps', 'updates', 'stage_seed', 'dataset', 'retrieval', 'gate_warmup',
        'lr', 'writer_lr', 'eval_interval', 'eval_episodes_per_family', 'skip_evaluation',
        'smoke'},
    'eval': COMMON_KEYS | {'condition', 'no_d2', 'no_d3', 'splits',
                          'batch_size', 'max_new_tokens', 'validate_only', 'no_system_prompt',
                          'max_per_split_hop', 'max_worlds_per_family'},
    # Generator and diagnostic adapters validate their own named options.
    'data': None,
    'diagnose': None,
}


def load_config(path, command=None):
    path = Path(path).resolve()
    value = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ValueError('config must be a YAML mapping with string keys')
    if command in COMMAND_KEYS and COMMAND_KEYS[command] is not None:
        unknown = set(value)-COMMAND_KEYS[command]
        if unknown:
            raise ValueError(f'unknown {command} configuration keys: {sorted(unknown)}')
    root_value = os.environ.get('LDN_EXPERIMENT_ROOT', value.pop('experiment_root', None))
    value.pop('experiment_root', None)
    def expand(item):
        result = os.path.expandvars(str(item))
        if re.search(r'\$\{|\$[A-Za-z_]|%[A-Za-z_][A-Za-z0-9_]*%', result):
            raise ValueError(f'unresolved environment variable in path: {item}')
        return Path(result).expanduser()
    root = expand(root_value) if root_value is not None else path.parent
    if not root.is_absolute():
        root = path.parent/root
    root = root.resolve()
    for key in PATH_KEYS & value.keys():
        if value[key] is None:
            continue
        if not isinstance(value[key], str) or not value[key].strip():
            raise ValueError(f'{key} must be a nonempty path string')
        target = expand(value[key])
        value[key] = str((root/target).resolve() if not target.is_absolute() else target.resolve())
    for key in ('steps', 'updates', 'max_tokens', 'max_new_tokens', 'batch_size', 'num_threads', 'eval_episodes_per_family'):
        if key in value and (type(value[key]) is not int or value[key] < 1):
            raise ValueError(f'{key} must be a positive integer')
    for key in ('eval_size', 'eval_interval'):
        if key in value and (type(value[key]) is not int or value[key] < 0):
            raise ValueError(f'{key} must be a nonnegative integer')
    for key in ('conditions', 'splits'):
        if key in value and (not isinstance(value[key], list) or not value[key] or
                             not all(isinstance(x, str) for x in value[key])):
            raise ValueError(f'{key} must be a nonempty list of strings')
    for key in ('diagnostics', 'gate_warmup', 'skip_evaluation', 'smoke', 'no_d2', 'no_d3', 'validate_only', 'no_system_prompt'):
        if key in value and type(value[key]) is not bool:
            raise ValueError(f'{key} must be a YAML boolean (true or false)')
    choices = {'input_mode': ('recompose', 'hidden_feedback'),
               'score_mode': ('scaled_dot', 'cosine'),
               'retrieval_space': ('full_table', 'registered'),
               'gate_policy': ('learned', 'question_only', 'always_on'),
               'retrieval': ('hard', 'anneal'),
               'stage': ('fresh', 'continue', 'curriculum', 'mixed'),
               'initialization': ('m1', 'checkpoint'),
               'compatibility': ('auto', 'legacy_verified', 'package_strict')}
    for key, supported in choices.items():
        if key in value and value[key] not in supported:
            raise ValueError(f'{key} must be one of {supported}')
    for key in ('seed', 'stage_seed'):
        if key in value and type(value[key]) is not int:
            raise ValueError(f'{key} must be an integer')
    for key in ('temperature', 'lr', 'writer_lr'):
        if key in value:
            number = value[key]
            if type(number) not in (int, float) or not math.isfinite(number) or number < 0 or (key == 'temperature' and number == 0):
                raise ValueError(f'{key} must be finite and '+('positive' if key == 'temperature' else 'nonnegative'))
    if command == 'train':
        from .train.stages import initialization_policy
        initialization_policy(value)
        if 'baseline' in value and type(value['baseline']) is not bool:
            raise ValueError('training baseline must be a YAML boolean')
        stage = value.get('stage', 'fresh')
        forbidden = {'steps'} if stage in ('curriculum', 'mixed') else {'updates', 'stage_seed'}
        if forbidden & value.keys():
            raise ValueError(f'{stage} stage does not consume {sorted(forbidden & value.keys())}')
    if command in ('train', 'eval') and not (command == 'eval' and value.get('baseline')):
        from .eval.conditions import get_condition
        if 'condition' in value and not isinstance(value['condition'], str):
            raise ValueError('condition must be a string')
        for name in value.get('conditions', [value.get('condition', 'correct')]):
            get_condition(name)
    if not value.get('out'):
        raise ValueError('config requires out')
    return value
