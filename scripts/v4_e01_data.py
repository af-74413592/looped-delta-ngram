"""Level-one E0/E1 records, paired schedules, and label-only scoring."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

COLORS = ('red', 'blue', 'green', 'yellow', 'purple', 'orange', 'pink', 'brown', 'black', 'white')
COLOR_RE = re.compile(r'\b(' + '|'.join(COLORS) + r')\b', re.I)
RECALL_INSTRUCTION = (
    'Use the stored facts to answer the question. First write Recall: on its own line. '
    'On the next line reproduce the relevant stored fact exactly as one sentence. '
    'Then write Answer: followed by one color word on the final line. Do not add other text.\nQuestion: '
)
DIRECT_INSTRUCTION = (
    'Use the stored facts to answer the question. Write Answer: followed by one color word. '
    'Do not add other text.\nQuestion: '
)
# Preserve the original probe's wording as well as its supplied Recall prefix.
E0_INSTRUCTION = (
    'Use the stored facts to answer the question. Under Recall, reproduce '
    'the relevant fact as one sentence. Then write Answer: followed by '
    'one color word on the final line. Do not add other text.\nQuestion: '
)


def fact_text(record, slot):
    left, right = record['facts'][slot]['sentence_char_span']
    text = record['text'][left:right]
    if not text or record['facts'][slot]['name'] not in text:
        raise ValueError('invalid source sentence metadata')
    return text


def load_families(path, *, train_worlds=0, eval_worlds=16, holdout_worlds=16):
    """Reserve fresh combinations BEFORE choosing any training families.

    The source dataset is immutable. Single-fact diagnostic records do not enter
    training. All-equal worlds have no swap and are retained for E0 and evaluation.
    """
    path = Path(path)
    data = json.loads(path.read_text(encoding='utf-8'))
    grouped = defaultdict(dict)
    for record in data['records']:
        if record['variant'] in ('base', 'swap'):
            key = record['world_id']
            if record['variant'] in grouped[key]:
                raise ValueError('duplicate world variant')
            grouped[key][record['variant']] = record
    splits = defaultdict(list)
    for key in sorted(grouped):
        family = grouped[key]
        base = family['base']
        if len(base['facts']) != 4 or len({f['name'] for f in base['facts']}) != 4:
            raise ValueError('expected four different entities per world')
        if 'swap' in family:
            twin = family['swap']
            pair = base['swap_pair']
            if len(pair) != 2 or len(base['ids']) != len(twin['ids']):
                raise ValueError('invalid swap pair')
            changed = {i for i, (a, b) in enumerate(zip(base['ids'], twin['ids'])) if a != b}
            if changed != {base['facts'][i]['value_pos'] for i in pair}:
                raise ValueError('swap changed non-color input tokens')
            for a, b in zip(base['facts'], twin['facts']):
                if (a['name'], a['slot'], a['template_id']) != (b['name'], b['slot'], b['template_id']):
                    raise ValueError('swap changed entity or template')
            if any(base['facts'][i]['color'] == twin['facts'][i]['color'] for i in pair):
                raise ValueError('swap pair must change both answers')
        elif len({f['color'] for f in base['facts']}) != 1:
            raise ValueError('a nontrivial world is missing its twin')
        splits[base['split']].append(family)
    original_train = splits.pop('train')
    if holdout_worlds < 0 or holdout_worlds >= len(original_train):
        raise ValueError('holdout-worlds must leave training worlds')
    holdout = original_train[:holdout_worlds]
    train = original_train[holdout_worlds:]
    if train_worlds:
        train = train[:train_worlds]
    if not train:
        raise ValueError('no training worlds')
    evaluation = {'train_fit': train[:eval_worlds]}
    if holdout:
        evaluation['new_world'] = holdout[:eval_worlds]
    evaluation.update({name: rows[:eval_worlds] for name, rows in splits.items()})
    manifest = {
        'dataset_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'source_config': data.get('config', {}), 'train_world_ids': [f['base']['world_id'] for f in train],
        'evaluation_world_ids': {s: [f['base']['world_id'] for f in rows] for s, rows in evaluation.items()},
        'train_worlds_without_twin': sum('swap' not in f for f in train),
        'holdout_rule': 'first sorted training families reserved before training subsampling',
        'all_equal_policy': 'retain base for E0/evaluation; omit from E1 paired training and report count',
    }
    return train, evaluation, manifest


def make_schedule(train, updates, seed, *, paired):
    """E1 schedules identify whole families; each update uses both worlds/all facts."""
    deck = [(i, 'paired') for i, f in enumerate(train) if 'swap' in f] if paired else [
        (i, variant) for i, f in enumerate(train) for variant in ('base', 'swap') if variant in f]
    if not deck:
        raise ValueError('no eligible training families')
    rng = random.Random(seed + 101)
    remaining, result = [], []
    for _ in range(updates):
        if not remaining:
            remaining = deck.copy()
            rng.shuffle(remaining)
        i, variant = remaining.pop()
        result.append({'family_index': i, 'world_id': train[i]['base']['world_id'], 'variant': variant})
    return result


def score(text, completed, expected, fact, mode='recall'):
    """Strict Answer score plus exact arbitrary-template recall, no gold inputs."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    answers = [line for line in lines if line.startswith('Answer:')]
    valid = len(answers) == 1 and bool(lines) and lines[-1] == answers[0]
    answer = answers[0].split(':', 1)[1].strip() if len(answers) == 1 else ''
    recall = text.split('Recall:', 1)[1].split('Answer:', 1)[0].strip() if text.count('Recall:') == 1 else ''
    exact = bool(completed and valid and answer.lower() == expected)
    recall_format = (len(lines) == 3 and lines[0] == 'Recall:' and text.count('Recall:') == 1
                     and not lines[1].startswith(('Recall:', 'Answer:')))
    format_valid = valid and (recall_format if mode == 'recall' else len(lines) == 1)
    return {'completed': bool(completed), 'format_valid': bool(format_valid),
            'answer_exact': exact, 'answer_strict_format': bool(exact and format_valid),
            'fact_exact': bool(completed and mode == 'recall' and recall == fact),
            'answer_text': answer, 'recall_text': recall}


BOOL_METRICS = ('completed', 'format_valid', 'answer_exact', 'answer_strict_format', 'fact_exact')
