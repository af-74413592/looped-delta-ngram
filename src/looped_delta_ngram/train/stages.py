"""Stage policies: initialization and counters, without a second training loop."""
from dataclasses import dataclass


@dataclass(frozen=True)
class StagePlan:
    settings: dict
    stage: str
    start: int
    end: int
    new_sampler: bool
    sampler_origin: int
    sampler_seed: int
    schedule_origin: int
    schedule_updates: int
    warmup_enabled: bool


DEFAULTS = {'stage': 'fresh', 'device': 'cuda:0', 'input_mode': 'recompose', 'seed': 17,
            'score_mode': 'scaled_dot', 'temperature': 1.0, 'gate_policy': 'learned',
            'retrieval_space': 'full_table',
            'dataset': 'random', 'diagnostics': False, 'steps': 80, 'retrieval': 'anneal',
            'lr': .001, 'writer_lr': .0003, 'eval_size': 0, 'skip_evaluation': False,
            'num_threads': 4, 'eval_episodes_per_family': 4}


def initialization_policy(config):
    """Resolve the source of initial weights without changing the stage protocol."""
    stage = config.get('stage', 'fresh')
    if stage not in ('fresh', 'continue', 'curriculum', 'mixed'):
        raise ValueError('unknown training stage: '+str(stage))
    initialization = config.get('initialization', 'm1' if stage == 'fresh' else 'checkpoint')
    if initialization not in ('m1', 'checkpoint'):
        raise ValueError('initialization must be m1 or checkpoint')
    if stage == 'fresh' and initialization != 'm1':
        raise ValueError('fresh stage requires m1 initialization, not a checkpoint')
    if stage in ('continue', 'curriculum') and initialization != 'checkpoint':
        raise ValueError(stage+' stage requires checkpoint initialization')
    if initialization == 'm1' and config.get('checkpoint'):
        raise ValueError('m1 initialization cannot also specify a parent checkpoint')
    return initialization


def make_stage_plan(config, payload=None, receipt=None):
    explicit = {key: value for key, value in config.items() if value is not None and not key.startswith('_')}
    stage = explicit.get('stage', 'fresh')
    initialization = initialization_policy(explicit)
    if initialization == 'checkpoint' and (payload is None or receipt is None):
        raise ValueError('checkpoint initialization requires a verified checkpoint payload and receipt')
    if initialization == 'm1' and (payload is not None or receipt is not None):
        raise ValueError('m1 initialization starts without parent checkpoint state')
    inherited = dict(receipt['effective_args'] if receipt else {})
    if receipt:
        # Historical checkpoints predate this field and used registered rows.
        inherited.setdefault('retrieval_space', 'registered')
    # Execution controls belong to the current invocation, not the previous CLI.
    for key in ('stage', 'initialization', 'checkpoint', 'data', 'out', 'updates', 'stage_seed', 'eval_interval',
                'skip_evaluation', 'conditions'):
        inherited.pop(key, None)
    stage_defaults = {'score_mode': 'cosine', 'temperature': .2} if stage == 'mixed' and initialization == 'm1' else {}
    settings = {**DEFAULTS, **stage_defaults, **inherited, **explicit,
                'stage': stage, 'initialization': initialization}
    for required in ('model', 'writer_bundle', 'out'):
        if not settings.get(required):
            raise ValueError('training requires '+required)
    for key in ('model', 'writer_bundle', 'out', 'checkpoint', 'data'):
        if settings.get(key) is not None:
            settings[key] = str(settings[key])
    start = payload['step'] if payload else 0
    if stage == 'fresh':
        end = settings['steps']
        origin, seed = 0, settings['seed']
        schedule_origin, schedule_updates = 0, end
        warmup = explicit.get('gate_warmup', True)
        settings.setdefault('eval_interval', 0)
    elif stage == 'continue':
        end = explicit.get('steps', 400)
        # A continuation retains model/data/optimization semantics. New tasks use
        # an explicit curriculum or mixed boundary instead.
        for key in ('input_mode', 'seed', 'gate_policy', 'score_mode', 'temperature',
                    'dataset', 'retrieval', 'retrieval_space', 'lr', 'writer_lr'):
            if key in explicit and explicit[key] != inherited.get(key, DEFAULTS.get(key)):
                raise ValueError('continue cannot change inherited protocol: '+key)
        origin = payload.get('sampler_origin_global_step', 0)
        seed = payload.get('sampler_seed', payload.get('lineage', {}).get('stage_seed', settings['seed']))
        schedule_origin = payload.get('schedule_origin_global_step', 0)
        schedule_updates = payload.get('schedule_total_updates', payload['args']['steps'])
        warmup = payload.get('gate_warmup_enabled', payload['args'].get('gate_warmup', origin == 0))
        if 'gate_warmup' in explicit and explicit['gate_warmup'] != warmup:
            raise ValueError('continue cannot change inherited protocol: gate_warmup')
        settings.setdefault('eval_interval', 128)
    else:
        updates = explicit.get('updates', 128 if stage == 'curriculum' else 160)
        if not isinstance(updates, int) or updates < 1:
            raise ValueError('stage updates must be a positive integer')
        end = start + updates
        settings['updates'] = updates
        origin = start
        seed = explicit.get('stage_seed', 17 if stage == 'curriculum' else 271828)
        settings['stage_seed'] = seed
        settings['retrieval'] = explicit.get('retrieval', 'anneal' if initialization == 'm1' else 'hard')
        schedule_origin, schedule_updates = start, updates
        warmup = explicit.get('gate_warmup', initialization == 'm1')
        settings.setdefault('eval_interval', 0 if stage == 'curriculum' else 80)
        if stage == 'mixed':
            settings['gate_policy'] = explicit.get('gate_policy', 'learned')
            settings['dataset'] = explicit.get('dataset', 'mixed_reasoning_v2')
            settings['max_tokens'] = explicit.get('max_tokens', 160)
            settings['diagnostics'] = explicit.get('diagnostics', True)
            if settings['input_mode'] not in ('recompose', 'hidden_feedback') or settings['gate_policy'] not in ('learned', 'question_only'):
                raise ValueError('mixed stage requires a supported input mode and gate policy')
        else:
            settings['dataset'] = explicit.get('dataset', 'expanded')
            if (settings['input_mode'], settings['score_mode'], settings['temperature'], settings['gate_policy']) != ('recompose', 'cosine', .2, 'question_only'):
                raise ValueError('curriculum stage retains the controlled recompose protocol')
    if not isinstance(end, int) or end <= start:
        raise ValueError('global endpoint must exceed the saved global step')
    if not isinstance(settings['eval_interval'], int) or settings['eval_interval'] < 0:
        raise ValueError('eval_interval must be a nonnegative integer')
    if not isinstance(settings['eval_size'], int) or settings['eval_size'] < 0:
        raise ValueError('eval_size must be a nonnegative integer')
    if settings.get('max_tokens') is not None and settings['max_tokens'] < 1:
        raise ValueError('max_tokens must be positive')
    if settings['retrieval'] not in ('anneal', 'hard'):
        raise ValueError('retrieval must be anneal or hard')
    if settings['retrieval_space'] not in ('full_table', 'registered'):
        raise ValueError('retrieval_space must be full_table or registered')
    if type(warmup) is not bool or ('gate_warmup' in explicit and type(explicit['gate_warmup']) is not bool):
        raise ValueError('gate_warmup must be boolean')
    settings['steps'] = end
    settings['gate_warmup'] = warmup
    return StagePlan(settings, stage, start, end, stage != 'continue', origin, seed,
                     schedule_origin, schedule_updates, warmup)


def validate_curriculum(old, new):
    """Original retained-world expansion boundary, independent of training code."""
    def world_key(sample):
        return tuple(sorted(tuple(pair) for pair in sample['world']))
    if any(old[key] != new[key] for key in ('validation', 'test')):
        raise ValueError('held-out data must remain identical')
    if new['train'][:len(old['train'])] != old['train']:
        raise ValueError('all original training examples must be retained')
    train = {world_key(sample) for sample in new['train']}
    heldout = {world_key(sample) for split in ('validation', 'test') for sample in new[split]}
    if train & heldout or len(train) <= len({world_key(sample) for sample in old['train']}):
        raise ValueError('invalid training expansion')
    ids = [sample['id'] for sample in new['train']]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate episode IDs')
    for sample in new['train']:
        mapping = dict(sample['world'])
        if len(mapping) != 4 or len(sample['facts']) != 4 or len(sample['questions']) != 2:
            raise ValueError('four-fact/two-question protocol changed')
        if set(sample['facts']) != {f'{name} has a {color} key.' for name, color in mapping.items()}:
            raise ValueError('fact and world mismatch')
        for qa in sample['questions']:
            if qa['color'] != mapping[qa['entity']] or qa['target'] != f"{qa['entity']} has a {qa['color']} key.":
                raise ValueError('question label and world mismatch')
    return len(train)
