"""Hop task selection and historical prompts for the shared baseline runner."""
from collections import Counter
import re

from .baselines import (CONDITIONS, MODEL_ID, MODEL_SHA256, REVISION, aggregate_records,
                        extract_reply, file_sha256, normalize_examples, run_probe, write_json)
from .scoring import answer_words, normalized_answer, score_baseline_reply

SYSTEM_PROMPT = 'Use only the stated facts. Answer with one color word.'


def validate_dataset(document, *, examples=None):
    """Apply hop-task restrictions after the shared Episode schema validation."""
    examples = normalize_examples(document) if examples is None else examples
    world_facts, counts = {}, Counter()
    for example in examples:
        if type(example.get('hop')) is not int or example['hop'] not in (1, 2, 3):
            raise ValueError('hop must be integer 1, 2, or 3')
        facts = example['facts']
        if len(facts) != len(set(facts)):
            raise ValueError('Duplicate fact in ' + example['id'])
        choices = example['allowed_answers']
        if (len(choices) != 4 or not all(re.fullmatch(r'[a-z]+', choice) for choice in choices)
                or len(set(choices)) != 4):
            raise ValueError('allowed_answers must have four unique lowercase color words')
        if example['answer'] not in choices:
            raise ValueError('answer must be one of allowed_answers')
        if answer_words(example['question'], choices):
            raise ValueError('A candidate color occurs in the question: ' + example['id'])
        indices = example.get('required_fact_indices')
        if indices is not None and (not isinstance(indices, list) or len(indices) != example['hop']
                                    or len(set(indices)) != len(indices)
                                    or not all(type(index) is int and 0 <= index < len(facts) for index in indices)):
            raise ValueError('required_fact_indices must select exactly hop distinct valid facts')
        key = (example['split'], example['hop'], example['world_id'])
        signature = tuple(sorted(facts))
        if key in world_facts and world_facts[key] != signature:
            raise ValueError('The same world id has inconsistent facts')
        world_facts[key] = signature
        counts[(example['split'], example['hop'])] += 1
    return {'n_examples': len(examples), 'n_split_hop_worlds': len(world_facts),
            'split_hop_counts': [{'split': split, 'hop': hop, 'n': count}
                                 for (split, hop), count in sorted(counts.items())],
            'unique_ids': True, 'no_candidate_color_in_questions': True,
            'same_world_facts_consistent': True,
            'graph_semantics_and_split_disjointness': 'owned by the external dataset generator; not inferred from prose'}


def select_examples(examples, splits, max_per_split_hop=None):
    available = {example['split'] for example in examples}
    missing = set(splits) - available
    if missing:
        raise ValueError('Requested splits not found: ' + ', '.join(sorted(missing)))
    selected, counts = [], Counter()
    for example in sorted(examples, key=lambda item: (item['split'], item['hop'], item['id'])):
        key = (example['split'], example['hop'])
        if example['split'] not in splits:
            continue
        if max_per_split_hop is None or counts[key] < max_per_split_hop:
            selected.append(example)
            counts[key] += 1
    if not selected:
        raise ValueError('No selected examples')
    return selected


def build_messages(example, condition, include_system=True):
    if condition not in CONDITIONS:
        raise ValueError('Unknown baseline condition')
    content = example['question']
    if condition == 'full_context':
        content = 'Facts:\n' + '\n'.join(example['facts']) + '\n\n' + content
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}] if include_system else []
    return messages + [{'role': 'user', 'content': content}]


def score_reply(text, answer, allowed_answers, completed):
    """Compatibility signature; task correctness uses the shared whole reply contract."""
    return score_baseline_reply(text, {'answer': answer, 'target': answer,
                                      'allowed_answers': allowed_answers}, completed)


def aggregate(records):
    return aggregate_records(records, ('condition', 'split', 'hop'))


def run(args):
    return run_probe(args, 'hops')
