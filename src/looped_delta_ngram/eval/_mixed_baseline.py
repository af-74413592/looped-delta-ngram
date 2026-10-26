"""Mixed-task selection, historical prompts, and optional evidence-copy diagnostics."""
from collections import Counter, defaultdict

from .baselines import (CONDITIONS, MODEL_ID, MODEL_SHA256, REVISION, aggregate_records,
                        extract_reply, file_sha256, normalize_examples, run_probe, write_json)
from .scoring import (normalized_answer as normalize_value,
                      parse_final_answer as _parse_final_answer, score_baseline_reply)


def parse_final_answer(text, prefix='Answer:'):
    """Compatibility helper only; dataset scoring never supplies an implicit prefix."""
    return _parse_final_answer(text, prefix)


def evidence_diagnostics(text, example, parsed_answer):
    """Preserve the historical canonical-copy diagnostic, separate from correctness."""
    indices = example.get('supporting_fact_indices', example.get('required_fact_indices'))
    if example.get('output_style') != 'evidence_then_answer' or indices is None:
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    expected = [example['facts'][index] for index in indices]
    observed = lines[:-1] if parsed_answer is not None else lines
    observed = [line for line in observed if line.casefold() != 'evidence:']
    overlap = sum((Counter(observed) & Counter(expected)).values())
    return {
        'expected_canonical_sentences': len(expected), 'observed_lines': len(observed),
        'canonical_support_precision': overlap / len(observed) if observed else 0.0,
        'canonical_support_recall': overlap / len(expected) if expected else None,
        'all_observed_lines_are_verbatim_input_facts': bool(observed) and all(line in example['facts'] for line in observed),
        'canonical_support_exact_in_input_order': observed == expected,
        'scope': 'canonical copy/coverage only; alternative sufficient supports require the task oracle',
    }


def score_reply(text, example, completed):
    """Compatibility wrapper around canonical Episode scoring plus copy diagnostics."""
    result = score_baseline_reply(text, example, completed)
    result['evidence'] = evidence_diagnostics(text, example, result['parsed_final_answer'])
    return result


def validate_dataset(document, *, examples=None):
    """Apply mixed-task restrictions after the shared Episode schema validation."""
    examples = normalize_examples(document) if examples is None else examples
    for original in document['examples']:
        for key in ('family', 'output_style'):
            if not isinstance(original.get(key), str) or not original[key].strip():
                raise ValueError('Example requires a nonempty string: ' + key)
    worlds, counts = {}, Counter()
    for example in examples:
        facts = example['facts']
        if any('\n' in fact or '\r' in fact for fact in facts):
            raise ValueError('facts must be a nonempty ordered list of single-line sentences')
        indices = example.get('supporting_fact_indices', example.get('required_fact_indices'))
        if indices is not None and (not isinstance(indices, list) or len(set(indices)) != len(indices)
                                    or not all(type(index) is int and 0 <= index < len(facts) for index in indices)):
            raise ValueError('Invalid supporting fact indices')
        key = (example['split'], example['family'], example['world_id'])
        if key in worlds and worlds[key] != facts:
            raise ValueError('Paired examples in one world must have the same ordered fact input')
        worlds[key] = list(facts)
        counts[(example['split'], example['family'], example['output_style'])] += 1
    return {'n_examples': len(examples), 'n_split_family_worlds': len(worlds),
            'counts': [{'split': split, 'family': family, 'output_style': style, 'n': n}
                       for (split, family, style), n in sorted(counts.items())],
            'unique_ids': True, 'paired_world_fact_inputs_match': True,
            'graph_oracle_and_split_semantics': 'validated by the independent mixed-task generator, not inferred by this baseline'}


def select_examples(examples, splits, max_worlds_per_family=0):
    """Select whole worlds; never truncate their paired styles or QA examples."""
    if max_worlds_per_family < 0:
        raise ValueError('max-worlds-per-family must be nonnegative; zero means all')
    missing = set(splits) - {example['split'] for example in examples}
    if missing:
        raise ValueError('Requested splits not found: ' + ', '.join(sorted(missing)))
    groups = defaultdict(list)
    for example in examples:
        if example['split'] in splits:
            groups[(example['split'], example['family'], example['world_id'])].append(example)
    counts, selected = Counter(), []
    for (split, family, world_id), members in sorted(groups.items()):
        key = (split, family)
        if max_worlds_per_family and counts[key] >= max_worlds_per_family:
            continue
        counts[key] += 1
        selected.extend(sorted(members, key=lambda ex: (ex.get('episode_id', ''), ex.get('qa_index', 0), ex['id'])))
    if not selected:
        raise ValueError('No selected examples')
    return selected


def build_messages(example, condition, include_system=False):
    """The mixed task has no system role, including through the common runner."""
    if condition not in CONDITIONS:
        raise ValueError('Unknown baseline condition')
    content = example['question']
    if condition == 'full_context':
        content = 'Facts:\n' + '\n'.join(example['facts']) + '\n\n' + content
    return [{'role': 'user', 'content': content}]


def aggregate(records):
    return aggregate_records(records, ('condition', 'split', 'family', 'output_style'))


def run(args):
    return run_probe(args, 'mixed')
