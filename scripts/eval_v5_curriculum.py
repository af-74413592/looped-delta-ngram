"""Fixed question plans and free-generation scoring for the v5 format ablation.

No expected action is supplied to generation. A memory question can be strictly
correct with a direct Answer. Validation selects by an equal-weight macro of
stratum accuracies; official test questions are reported apart from derived
counterfactuals and never enter checkpoint selection.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import string
import time

import torch

from v5_curriculum_contract import target_text
from train_v4_e01 import tensor_hash, dump, append

PLAN_SCHEMA = 'v5_fixed_generation_plan_v1'
EVAL_SCHEMA = 'v5_free_generation_evaluation_v1'
VAL_COUNTS = {'memory_groups_per_family': 16, 'hotpot_questions': 32,
              'absent_worlds': 16, 'common_questions': 32}
TEST_COUNTS = {'synthetic_groups_per_family': 64, 'absent_worlds': 128,
               'common_questions': 128, 'official_questions_per_task': 1000, 'hotpot_questions': 1000}


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode('utf-8')).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized_field(value):
    return ' '.join(value.split()).casefold() if isinstance(value, str) else None


def normalized_terminal_period(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    return normalized_field(value[:-1] if value.endswith('.') else value)


def hotpot_answer_metrics(prediction, answer):
    """Official HotpotQA answer normalization and yes/no/noanswer F1 rule.

    Reference: hotpotqa/hotpot commit 3635853403a8735609ee997664e1528f4480762a,
    hotpot_evaluate_v1.py (official answer EM/F1 only).
    Missing final Answer fields score zero. Format and EOS are separate metrics.
    """
    if prediction is None:
        return {'em': 0., 'f1': 0.}
    def normalize(text):
        no_punctuation = ''.join(char for char in text.lower() if char not in string.punctuation)
        return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', no_punctuation).split())
    predicted, expected = normalize(prediction), normalize(answer)
    em = float(predicted == expected)
    if predicted != expected and ({predicted, expected} & {'yes', 'no', 'noanswer'}):
        return {'em': em, 'f1': 0.}
    predicted_tokens, expected_tokens = predicted.split(), expected.split()
    overlap = sum((Counter(predicted_tokens) & Counter(expected_tokens)).values())
    f1 = 2*overlap/(len(predicted_tokens)+len(expected_tokens)) if overlap else 0.
    return {'em': em, 'f1': f1}


def _ordered_support(body, supports):
    """Literal, non-overlapping coverage; extra Recall text is permitted."""
    if body is None:
        return False
    cursor = 0
    for sentence in supports:
        left = r'(?<!\w)' if sentence[0].isalnum() or sentence[0] == '_' else ''
        right = r'(?!\w)' if sentence[-1].isalnum() or sentence[-1] == '_' else ''
        match = re.compile(left+re.escape(sentence)+right).search(body, cursor)
        if match is None:
            return False
        cursor = match.end()
    return True


def score_output(text, completed, answer, *, kind, needs_recall, support=None, family=None):
    """Score the whole Answer field, not substrings or a gold action route."""
    text = text.replace('\r\n', '\n').replace('\r', '\n').strip()
    lines = text.split('\n') if text else []
    matches = [(i, re.fullmatch(r'Answer:[ \t]*(.*)', line)) for i, line in enumerate(lines)]
    matches = [(i, match) for i, match in matches if match is not None]
    unique_final = len(matches) == 1 and matches[0][0] == len(lines)-1
    field = matches[0][1].group(1).strip() if unique_final else None
    recall = bool(lines and lines[0].startswith('Recall:'))
    direct_format = len(lines) == 1 and unique_final
    recall_format = (bool(lines) and lines[0] == 'Recall:' and len(lines) >= 3 and unique_final
                     and any(line.strip() for line in lines[1:-1])
                     and all(line != 'Recall:' for line in lines[1:]))
    valid = bool(field and (direct_format or recall_format))
    field_correct = field is not None and normalized_field(field) == normalized_field(answer)
    period_correct = field is not None and normalized_terminal_period(field) == normalized_terminal_period(answer)
    absent = kind == 'absent'
    unknown = normalized_field(field) == 'unknown'
    body = None
    if recall and unique_final and matches[0][0] > 0 and all(not line.startswith('Recall:') for line in lines[1:-1]):
        body = '\n'.join([lines[0][len('Recall:'):]]+lines[1:-1]).strip()
    if support is not None and (not isinstance(support, list)
            or any(not isinstance(s, str) or not s.strip() for s in support)):
        raise ValueError('support annotations must be a list of nonempty strings')
    eligible = bool(support)
    target_body = '\n'.join(support).strip() if eligible else None
    hotpot = hotpot_answer_metrics(field, answer) if family == 'hotpotqa' else None
    return {'completed': bool(completed), 'format_valid': valid, 'unique_final_answer': unique_final,
        'hotpot_official_em': hotpot['em'] if hotpot else None,
        'hotpot_official_f1': hotpot['f1'] if hotpot else None,
        'answer_field': field, 'field_answer_correct': field_correct,
        'strict_answer_correct': bool(completed and valid and field_correct),
        'terminal_period_tolerant_answer_correct': bool(completed and unique_final and period_correct),
        'terminal_period_tolerant_strict_answer_correct': bool(completed and valid and period_correct),
        'explicit_recall': recall, 'route_label_match': recall == needs_recall,
        'recall_newline_prefix': text.startswith('Recall:\n'),
        'missing_unknown': absent and not unknown,
        'unsupported_nonunknown': absent and field is not None and not unknown,
        'recall_body': body, 'support_target_sentences': None if support is None else len(support),
        'recall_support_ordered_exact': _ordered_support(body, support) if eligible else None,
        'recall_support_ordered_normalized': (_ordered_support(normalized_field(body),
            [normalized_field(s) for s in support]) if eligible else None),
        'recall_body_exact': body == target_body if eligible else None,
        'recall_body_normalized_exact': (normalized_field(body) == normalized_field(target_body) if eligible else None)}


def _rank(seed, label, *ids):
    # Selection uses provenance IDs only, never answers, loss or model output.
    return canonical([seed, label, *ids])


def _question_pairs(worlds, *, kind, variant=None):
    return [(w, q) for w in worlds if variant is None or w['variant'] == variant
            for q in w['questions'] if q['kind'] == kind]


def _select_groups(pairs, count, seed, label):
    grouped = defaultdict(list)
    for world, question in pairs:
        grouped[world['group_id']].append((world, question))
    if len(grouped) < count:
        raise ValueError(f'{label} needs {count} independent source groups; found {len(grouped)}')
    chosen = []
    for group in sorted(grouped, key=lambda g: _rank(seed, label, g))[:count]:
        chosen.append(min(grouped[group], key=lambda pair: _rank(seed, label, pair[0]['id'], pair[1]['id'])))
    return chosen


def _select_hotpot(pairs, count, seed, label):
    """Choose official dev questions by source ID alone; no twins or labels."""
    ids = []
    for world, question in pairs:
        metadata = world['metadata']
        source_id = metadata.get('source_id')
        if (world['family'] != 'hotpotqa' or world['variant'] != 'base'
                or world['difficulty'] != 7 or question['kind'] != 'memory'
                or metadata.get('official_split') != 'dev'
                or not isinstance(source_id, str) or not source_id):
            raise ValueError('HotpotQA evaluation requires official dev provenance and unmodified memory questions')
        ids.append(source_id)
    if len(ids) != len(set(ids)):
        raise ValueError('HotpotQA evaluation has duplicate official source IDs')
    if len(pairs) < count:
        raise ValueError(f'HotpotQA needs {count} official questions; found {len(pairs)}')
    return sorted(pairs, key=lambda pair: (_rank(seed, label, pair[0]['metadata']['source_id']),
                                          pair[0]['metadata']['source_id']))[:count]


def _counterpart(worlds_index, world, question, variants):
    candidates = [(w, q) for w, q in worlds_index[(world['group_id'], question['id'])]
                  if w['variant'] in variants and q['kind'] == 'memory'
                  and q['question'] == question['question']]
    if len(candidates) > 1:
        raise ValueError('ambiguous same-question counterpart')
    return candidates[0] if candidates else None


def _index_questions(worlds):
    indexed = defaultdict(list)
    for world in worlds:
        for question in world['questions']:
            indexed[(world['group_id'], question['id'])].append((world, question))
    return indexed


def _item(world, question, *, stratum, role, pair_id=None, pair_kind=None):
    return {'id': world['id']+'::'+question['id'], 'world_id': world['id'],
        'question_id': question['id'], 'group_id': world['group_id'], 'family': world['family'],
        'difficulty': world['difficulty'], 'variant': world['variant'], 'stratum': stratum, 'role': role,
        'pair_id': pair_id, 'pair_kind': pair_kind,
        'world_sha256': canonical(world), 'question_sha256': canonical(question)}


def _add_memory_pair(items, indexed, world, question, *, base_stratum, cf_stratum=None):
    counterpart = _counterpart(indexed, world, question, {'counterfactual'})
    if (counterpart is None or counterpart[0]['blocks'] == world['blocks']
            or normalized_field(counterpart[1]['answer']) == normalized_field(question['answer'])):
        raise ValueError('memory validation requires a same-question counterfactual with a changed answer')
    pair_id = canonical(['memory', world['group_id'], question['id']])
    items.append(_item(world, question, stratum=base_stratum, role='base', pair_id=pair_id, pair_kind='memory'))
    items.append(_item(*counterpart, stratum=cf_stratum or base_stratum, role='counterfactual',
                       pair_id=pair_id, pair_kind='memory'))


def _add_controls(items, selected, indexed, *, seed, absent_count, common_count):
    absent = _select_groups(_question_pairs(selected, kind='absent'), absent_count, seed, 'absent')
    for world, question in absent:
        pair_id = canonical(['presence', world['group_id'], question['id']])
        present = _counterpart(indexed, world, question, {'base', 'present_control'})
        items.append(_item(world, question, stratum='absent', role='absent',
                           pair_id=pair_id if present else None, pair_kind='presence' if present else None))
        if present:
            items.append(_item(*present, stratum='absent', role='present', pair_id=pair_id, pair_kind='presence'))
    common = _question_pairs(selected, kind='common')
    if len(common) < common_count:
        raise ValueError(f'common validation needs {common_count} questions; found {len(common)}')
    chosen = sorted(common, key=lambda pair: _rank(seed, 'common', pair[0]['id'], pair[1]['id']))[:common_count]
    items.extend(_item(w, q, stratum='common', role='common') for w, q in chosen)


def _finish_plan(items, *, split, seed, dataset_sha256, counts):
    # A base question can also be the present counterpart of an absent probe.
    # Give those evaluations explicit occurrence IDs; they remain separate
    # strata with a disclosed, identical public input, not independent facts.
    for index, item in enumerate(items):
        item['id'] = f'{index:06d}:'+item['id']
    value = {'schema': PLAN_SCHEMA, 'split': split, 'seed': seed, 'dataset_sha256': dataset_sha256,
        'counts': counts, 'items': items, 'strata': sorted({item['stratum'] for item in items}),
        'sampling': 'hash of seed and IDs; one question per selected source group for memory and absence',
        'selection_uses_model_outputs': False,
        'absence_stratum': 'selected absent questions and their available same-question present counterparts',
        'route_labels_affect_answer_accuracy': False}
    return {**value, 'plan_sha256': canonical(value)}


def build_validation_plan(worlds, *, dataset_sha256, seed=17, counts=None):
    counts = copy.deepcopy(VAL_COUNTS if counts is None else counts)
    selected = [w for w in worlds if w['split'] == 'val']
    indexed = _index_questions(selected)
    base = _question_pairs(selected, kind='memory', variant='base')
    families = sorted({w['family'] for w, _ in base})
    if not families:
        raise ValueError('validation requires memory families')
    if counts.get('hotpot_questions', 0) and 'hotpotqa' not in families:
        raise ValueError('fixed validation requires the HotpotQA stratum')
    items = []
    for family in families:
        if family == 'hotpotqa':
            chosen = _select_hotpot([(w, q) for w, q in base if w['family'] == family],
                                    counts['hotpot_questions'], seed, 'val/hotpotqa')
            items.extend(_item(w, q, stratum='memory/hotpotqa', role='base') for w, q in chosen)
            continue
        chosen = _select_groups([(w, q) for w, q in base if w['family'] == family],
                                counts['memory_groups_per_family'], seed, 'memory/'+family)
        for world, question in chosen:
            _add_memory_pair(items, indexed, world, question, base_stratum='memory/'+family)
    _add_controls(items, selected, indexed, seed=seed, absent_count=counts['absent_worlds'],
                  common_count=counts['common_questions'])
    return _finish_plan(items, split='val', seed=seed, dataset_sha256=dataset_sha256, counts=counts)


def build_test_plan(worlds, *, dataset_sha256, seed=17, counts=None):
    counts = copy.deepcopy(TEST_COUNTS if counts is None else counts)
    selected = [w for w in worlds if w['split'] == 'test']
    indexed = _index_questions(selected)
    base = _question_pairs(selected, kind='memory', variant='base')
    if counts.get('hotpot_questions', 0) and not any(w['family'] == 'hotpotqa' for w, _ in base):
        raise ValueError('fixed test requires official HotpotQA questions')
    items = []
    for family in sorted({w['family'] for w, _ in base}):
        candidates = [(w, q) for w, q in base if w['family'] == family]
        if family == 'hotpotqa':
            chosen = _select_hotpot(candidates, counts['hotpot_questions'], seed, 'test/hotpotqa')
            items.extend(_item(w, q, stratum='official_base/hotpotqa', role='base') for w, q in chosen)
            continue
        official = [(w, q) for w, q in candidates if w['metadata'].get('original_official_question') is True
                    and w['metadata'].get('official_split') == 'test'
                    and w['metadata'].get('source') == 'official_babi_v1.2_en10k']
        if family in ('babi_qa1', 'babi_qa2') and len(official) != len(candidates):
            raise ValueError('bAbI base test rows lost their official provenance')
        if official:
            if len(official) != counts['official_questions_per_task'] or len(official) != len(candidates):
                raise ValueError('official test task must retain exactly its complete official base questions')
            for world, question in sorted(official, key=lambda pair: (pair[0]['id'], pair[1]['id'])):
                _add_memory_pair(items, indexed, world, question, base_stratum='official_base/'+family,
                                 cf_stratum='derived_counterfactual/'+family)
        else:
            chosen = _select_groups(candidates, counts['synthetic_groups_per_family'], seed, 'test/'+family)
            for world, question in chosen:
                _add_memory_pair(items, indexed, world, question, base_stratum='synthetic/'+family)
    _add_controls(items, selected, indexed, seed=seed, absent_count=counts['absent_worlds'],
                  common_count=counts['common_questions'])
    return _finish_plan(items, split='test', seed=seed, dataset_sha256=dataset_sha256, counts=counts)


def verify_plan(plan, worlds, *, dataset_sha256, split):
    if (plan.get('schema') != PLAN_SCHEMA or plan.get('split') != split
            or plan.get('dataset_sha256') != dataset_sha256
            or plan.get('plan_sha256') != canonical({k: v for k, v in plan.items() if k != 'plan_sha256'})):
        raise ValueError('plan schema, split, data identity or digest differs')
    indexed = {w['id']: w for w in worlds}
    ids = set()
    for item in plan['items']:
        world = indexed.get(item['world_id'])
        if world is None or world['split'] != split or canonical(world) != item['world_sha256']:
            raise ValueError('plan world differs from the locked split')
        questions = [q for q in world['questions'] if q['id'] == item['question_id']]
        if len(questions) != 1 or canonical(questions[0]) != item['question_sha256']:
            raise ValueError('plan question differs')
        if item['id'] in ids:
            raise ValueError('duplicate evaluation occurrence')
        ids.add(item['id'])
    return indexed


def preflight_targets(runner, worlds, plan, *, max_new_tokens=256):
    if type(max_new_tokens) is not int or max_new_tokens < 2:
        raise ValueError('generation limit must leave room for content and EOS')
    indexed = {w['id']: w for w in worlds}
    lengths, first_tokens = [], defaultdict(Counter)
    for item in plan['items']:
        world = indexed[item['world_id']]
        question = next(q for q in world['questions'] if q['id'] == item['question_id'])
        count = len(runner.layout(question)[1])
        if hasattr(runner, 'target_encoding'):
            encoded = runner.target_encoding(question)
            first_tokens[question['kind']][(encoded['first_token_id'], encoded['first_token_text'])] += 1
        if count > max_new_tokens:
            raise ValueError(f'validation/test target exceeds {max_new_tokens-1} text tokens plus EOS: {item["id"]}')
        lengths.append(count)
    return {'questions': len(lengths), 'max_target_tokens_including_eos': max(lengths, default=0),
            'max_new_tokens': max_new_tokens, 'preflight_uses_targets_for_length_and_first_token_audit_only': True,
            'target_first_token_by_kind': {kind: [{'id': token_id, 'text': text, 'questions': count}
                for (token_id, text), count in sorted(counts.items())] for kind, counts in sorted(first_tokens.items())}}


def _first_token_distribution(rows):
    counts, missing = Counter(), 0
    for row in rows:
        generated = row['generation']
        token_id, text = generated.get('first_generated_token_id'), generated.get('first_generated_token_text')
        if token_id is None or text is None:
            missing += 1
        else:
            counts[(token_id, text)] += 1
    measured = len(rows)-missing
    return {'measured_questions': measured, 'missing_questions': missing,
        'tokens': [{'id': token_id, 'text': text, 'count': count, 'rate': count/measured}
                   for (token_id, text), count in sorted(counts.items())]}


def _metrics(rows):
    count = len(rows)
    result = {'questions': count, 'source_groups': len({row['group_id'] for row in rows})}
    result['first_token_distribution'] = _first_token_distribution(rows)
    for field in ('strict_answer_correct', 'field_answer_correct', 'format_valid', 'completed',
                  'explicit_recall', 'recall_newline_prefix', 'route_label_match', 'terminal_period_tolerant_answer_correct',
                  'terminal_period_tolerant_strict_answer_correct'):
        numerator = sum(row['score'][field] for row in rows)
        result[field] = {'correct': numerator, 'total': count, 'rate': numerator/count if count else None}
    for field in ('hotpot_official_em', 'hotpot_official_f1'):
        values = [row['score'][field] for row in rows if row['score'].get(field) is not None]
        result[field] = {'sum': sum(values), 'total': len(values), 'rate': sum(values)/len(values) if values else None}
    lengths = [row['generation']['generated_tokens'] for row in rows
               if row['generation'].get('generated_tokens') is not None]
    result['generated_tokens'] = {'measured_questions': len(lengths),
        'total': sum(lengths) if lengths else None, 'mean': sum(lengths)/len(lengths) if lengths else None,
        'min': min(lengths, default=None), 'max': max(lengths, default=None)}
    supports = [row for row in rows if row['score']['support_target_sentences']]
    result['recall_quality'] = {'questions_with_support_targets': len(supports),
        'questions_missing_support_annotations': sum(row['score']['support_target_sentences'] is None for row in rows)}
    for name in ('recall_support_ordered_exact', 'recall_support_ordered_normalized',
                 'recall_body_exact', 'recall_body_normalized_exact'):
        numerator = sum(row['score'][name] for row in supports)
        result['recall_quality'][name] = {'correct': numerator, 'total': len(supports),
                                         'rate': numerator/len(supports) if supports else None}
    absent = [row for row in rows if row['reference']['kind'] == 'absent']
    result['absence'] = {'questions': len(absent),
        'missing_unknown': sum(row['score']['missing_unknown'] for row in absent),
        'unsupported_nonunknown': sum(row['score']['unsupported_nonunknown'] for row in absent)}
    return result


def summarize_outputs(rows, *, plan, full_plan):
    if full_plan and (len(rows) != len(plan['items'])
            or {row['id'] for row in rows} != {item['id'] for item in plan['items']}):
        raise ValueError('full-plan evaluation omitted or duplicated an occurrence')
    strata = defaultdict(list)
    pairs = defaultdict(dict)
    for row in rows:
        # Recompute scores from saved output and reference, never trust an old
        # metric column or infer correctness from the requested action label.
        row['score'] = score_output(row['generation']['text'], row['generation']['completed'],
                                   row['reference']['answer'], kind=row['reference']['kind'],
                                   needs_recall=row['reference']['needs_recall'], support=row['reference'].get('recall'),
                                   family=row.get('family'))
        strata[row['stratum']].append(row)
        if row['pair_id']:
            pairs[(row['pair_kind'], row['pair_id'])][row['role']] = row['score']['strict_answer_correct']
    metrics = {name: _metrics(values) for name, values in sorted(strata.items())}
    selection_metrics = {name: ('hotpot_official_em' if {r.get('family') for r in values} == {'hotpotqa'}
                               else 'strict_answer_correct') for name, values in strata.items()}
    selection_rates = {name: metrics[name][metric]['rate'] for name, metric in selection_metrics.items()}
    if full_plan and set(metrics) != set(plan['strata']):
        raise ValueError('full-plan evaluation omitted a selection stratum')
    pair_metrics = {}
    for kind, roles in [('memory', ('base', 'counterfactual')), ('presence', ('present', 'absent'))]:
        complete = [p for (pair_kind, _), p in pairs.items() if pair_kind == kind and all(role in p for role in roles)]
        pair_metrics[kind] = {'both_correct': sum(all(p[role] for role in roles) for p in complete),
                              'pairs': len(complete)}
    common = [row for row in rows if row['reference']['kind'] == 'common']
    paired_common = [row for row in common if row.get('historical_closed_book_baseline') is not None]
    baseline_rows = []
    for row in paired_common:
        baseline = row['historical_closed_book_baseline']
        scored = score_output(baseline['text'], baseline['completed'], row['reference']['answer'],
            kind='common', needs_recall=row['reference']['needs_recall'], support=row['reference'].get('recall'))
        baseline['score'] = scored
        baseline_rows.append({**row, 'generation': baseline, 'score': scored})
    return {'overall': _metrics(rows), 'strata': metrics,
        'first_token_distribution': {
            'by_kind': {kind: _first_token_distribution([r for r in rows if r['reference']['kind'] == kind])
                        for kind in sorted({r['reference']['kind'] for r in rows})},
            'by_family': {family: _first_token_distribution([r for r in rows if r.get('family') == family])
                          for family in sorted({r.get('family', 'unknown') for r in rows})},
            'by_kind_family': {kind+'/'+family: _first_token_distribution(
                [r for r in rows if r['reference']['kind'] == kind and r.get('family', 'unknown') == family])
                for kind, family in sorted({(r['reference']['kind'], r.get('family', 'unknown')) for r in rows})}},
        'absent_only': _metrics([row for row in rows if row['reference']['kind'] == 'absent']),
        'common_historical_baseline': {'paired_questions': len(paired_common),
            'questions_missing_baseline': len(common)-len(paired_common),
            'baseline': _metrics(baseline_rows), 'trained_same_questions': _metrics(paired_common),
            'scope': 'historical frozen-base closed-book text from dataset metadata; no new generation or claim of current-prompt parity'},
        'macro_strict_accuracy': sum(v['strict_answer_correct']['rate'] for v in metrics.values())/len(metrics) if metrics else None,
        'macro_selection_accuracy': sum(selection_rates.values())/len(selection_rates) if selection_rates else None,
        'selection_metric_by_stratum': selection_metrics,
        'macro_weighting': ('equal weight per memory family, absence and common stratum' if plan['split'] == 'val'
                            else 'equal weight per listed test stratum; descriptive only, never selects checkpoints'),
        'metric_definitions': {
            'strict_answer_correct': 'EOS completed; valid direct Answer or multiline Recall format; unique final Answer; exact whole field after casefold and whitespace folding',
            'field_answer_correct': 'unique final Answer; exact whole field after casefold and whitespace folding; ignores completion and other format errors',
            'terminal_period_tolerant_answer_correct': 'EOS completed and unique final Answer; strip at most one terminal ASCII period from prediction and gold independently, then casefold/whitespace fold; ignores other format errors',
            'terminal_period_tolerant_strict_answer_correct': 'same period rule plus all strict format/completion requirements',
            'explicit_recall': 'output starts with Recall:; same-line Recall counts here but fails strict multiline formatting',
            'recall_newline_prefix': 'output starts with Recall: immediately followed by a newline; direct phase-zero formatting diagnostic',
            'recall_support_ordered_exact': 'nonempty target support strings occur literally, non-overlapping and in target order within the initial Recall body; extra text allowed; not semantic entailment',
            'recall_body_exact': 'entire delimited Recall body equals newline-joined support strings after trimming outer whitespace; case and internal whitespace/punctuation retained',
            'recall_quality_normalized': 'same ordered-coverage or whole-body rule after casefold and whitespace folding only; punctuation remains significant',
            'recall_quality_scope': 'only questions with nonempty support targets; direct answers score false, empty/missing annotations are not vacuous successes; unique final Answer delimits the body; completion/strict format reported separately',
            'absence_errors': 'missing_unknown/unsupported_nonunknown compare the exact normalized final field to unknown; punctuation variants are visible separately in tolerant accuracy',
            'hotpot_official_em_f1': 'official HotpotQA normalization: lowercase, remove ASCII punctuation and articles, fold whitespace; token-overlap F1 with yes/no/noanswer exception; unique final Answer field, independent of EOS and Recall formatting',
            'hotpot_scorer_source': 'https://github.com/hotpotqa/hotpot/blob/3635853403a8735609ee997664e1528f4480762a/hotpot_evaluate_v1.py',
            'first_token_distribution': 'first generated token ID and decoded text, including immediate EOS; grouped by kind and family; no expected prefix supplied',
            'selection': 'equal-weight stratum macro; HotpotQA uses official EM and all other strata use strict_answer_correct; final full validation only'},
        'paired': pair_metrics,
        'official_base': {k.split('/', 1)[1]: v for k, v in metrics.items() if k.startswith('official_base/')},
        'derived_counterfactual': {k.split('/', 1)[1]: v for k, v in metrics.items() if k.startswith('derived_counterfactual/')},
        'full_plan': full_plan, 'selection_uses_route_label': False}


@torch.no_grad()
def evaluate_plan(runner, worlds, plan, output_dir, *, dataset_sha256,
                  max_new_tokens=256, max_difficulty=None, runtime=None):
    indexed = verify_plan(plan, worlds, dataset_sha256=dataset_sha256, split=plan['split'])
    preflight = preflight_targets(runner, worlds, plan, max_new_tokens=max_new_tokens)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError('refusing to replace existing validation/test evidence')
    output_dir.mkdir(parents=True)
    selected = [item for item in plan['items'] if max_difficulty is None or item['difficulty'] <= max_difficulty]
    if not selected:
        raise ValueError('the opened curriculum has no validation questions')
    writer_before = tensor_hash(runner.writer.state_dict().items())
    gradient_hash = lambda: tensor_hash((n, p.grad) for n, p in runner.writer.named_parameters() if p.grad is not None)
    gradients_before = gradient_hash()
    backbone = getattr(runner.pilot, 'base', None)
    versions = {n: p._version for n, p in backbone.named_parameters()} if backbone is not None else {}
    started, rows = time.monotonic(), []
    raw_path = output_dir/'outputs.jsonl'
    summary = {'schema': EVAL_SCHEMA, 'status': 'running', 'split': plan['split'],
        'plan_sha256': plan['plan_sha256'], 'dataset_sha256': dataset_sha256,
        'writer_sha256': writer_before, 'runtime': runtime or {}, 'preflight': preflight,
        'max_difficulty': max_difficulty, 'generation': 'unmasked full vocabulary; no supplied action prefix'}
    dump(output_dir/'summary.json', summary)
    try:
        for item in selected:
            world = indexed[item['world_id']]
            question = next(q for q in world['questions'] if q['id'] == item['question_id'])
            state = runner.write_world(world)
            generated = runner.generate_question(state, question['question'], limit=max_new_tokens)
            if (generated.get('provided_action_prefix') != '' or generated.get('vocabulary_mask') is not False
                    or generated.get('memory_readonly') is not True):
                raise RuntimeError('generation violated the unforced, full-vocabulary, read-only protocol')
            trace = generated.pop('read_trace', [])
            generated['read_hits'] = sum(row['order'] > 0 for row in trace)
            generated['read_positions'] = len(trace)
            row = {**item, 'question': question['question'],
                'reference': {**{key: question[key] for key in ('answer', 'needs_recall', 'kind')},
                              'recall': list(question['recall']), 'target_text': target_text(question)},
                'generation': generated}
            row['score'] = score_output(generated['text'], generated['completed'], question['answer'],
                kind=question['kind'], needs_recall=question['needs_recall'], support=question['recall'], family=world['family'])
            baseline = world['metadata'].get('base_text') if question['kind'] == 'common' else None
            if isinstance(baseline, str) and baseline.strip():
                row['historical_closed_book_baseline'] = {
                    'text': baseline, 'completed': True, 'generated_tokens': None,
                    'source': 'world.metadata.base_text',
                    'completion_evidence': 'filtered_correctness_v2 dataset audit; historical output, not regenerated',
                    'score': score_output(baseline, True, question['answer'], kind='common',
                        needs_recall=question['needs_recall'], support=question['recall'])}
            rows.append(row)
            append(raw_path, row)
        if writer_before != tensor_hash(runner.writer.state_dict().items()) or gradients_before != gradient_hash():
            raise RuntimeError('validation changed the writer or its gradient buffers')
        if backbone is not None and versions != {n: p._version for n, p in backbone.named_parameters()}:
            raise RuntimeError('validation changed a frozen backbone parameter')
        full_plan = len(selected) == len(plan['items'])
        summary.update(status='complete', **summarize_outputs(rows, plan=plan, full_plan=full_plan),
            elapsed_seconds=time.monotonic()-started, outputs_file=raw_path.name,
            outputs_sha256=file_sha(raw_path), parameters_unchanged=True, gradients_unchanged=True)
        dump(output_dir/'summary.json', summary)
        return summary
    except Exception as error:
        summary.update(status='failed', error=str(error), elapsed_seconds=time.monotonic()-started)
        dump(output_dir/'summary.json', summary)
        raise


def update_selection(state, result, *, step, eligible, relative_summary, summary_sha256):
    state = copy.deepcopy(state) if state is not None else {
        'best_score': None, 'best_step': None, 'best_writer_sha256': None, 'history': []}
    if state['history'] and step <= state['history'][-1]['step']:
        raise ValueError('validation steps must strictly increase')
    score = result.get('macro_selection_accuracy', result['macro_strict_accuracy'])
    if result.get('split') != 'val':
        raise ValueError('test outputs cannot enter validation selection history')
    if (state['history'] and state['history'][0]['plan_sha256'] != result['plan_sha256']):
        raise ValueError('validation plan changed during checkpoint selection')
    if result.get('status') != 'complete' or score is None or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('checkpoint selection requires a complete finite validation score')
    if eligible and (result['split'] != 'val' or not result['full_plan']):
        raise ValueError('only the full fixed validation plan may select a checkpoint')
    changed = eligible and (state['best_score'] is None or score > state['best_score'])
    if changed:
        state.update(best_score=score, best_step=step, best_writer_sha256=result['writer_sha256'])
    state['history'].append({'step': step, 'eligible': eligible,
        'macro_strict_accuracy': result['macro_strict_accuracy'], 'macro_selection_accuracy': score,
        'full_plan': result['full_plan'], 'best_updated': changed,
        'plan_sha256': result['plan_sha256'], 'summary_file': relative_summary,
        'summary_sha256': summary_sha256, 'writer_sha256': result['writer_sha256']})
    return state, changed


def verify_dataset_receipt(receipt, dataset_sha256, contract):
    if receipt.get('schema') == 'v5_merged_curriculum_v1':
        valid = (receipt['dataset_sha256'] == dataset_sha256 == contract['dataset_sha256']
                 == contract['validation']['dataset_sha256'])
    else:
        valid = (receipt['files']['test']['sha256'] == dataset_sha256
                 and receipt['files']['train']['sha256'] == contract['dataset_sha256']
                 and receipt['files']['val']['sha256'] == contract['validation']['dataset_sha256'])
    if not valid:
        raise ValueError('final evaluation dataset receipt differs from train/validation identities')


def reconstruct_selected(run, dataset, data_manifest, device='cuda:0'):
    """Verify completed-run inputs and return (frozen runner, worlds, runtime).

    Verification precedes model construction. The caller owns runner.close().
    No generation plan, generation limit or new checkpoint selection is made.
    """
    from train_v5_curriculum import ROOT, load_worlds, build_runner, verify_selection_resume
    run, dataset, data_manifest = Path(run), Path(dataset), Path(data_manifest)
    config = json.loads((run/'config.json').read_text(encoding='utf-8'))
    contract = json.loads((run/'method_contract.json').read_text(encoding='utf-8'))
    if file_sha(run/'config.json') != contract['config_sha256']:
        raise ValueError('training config bytes differ from the checkpoint contract')
    for name, digest in contract['sources'].items():
        if file_sha(ROOT/name) != digest:
            raise ValueError('evaluation is not using the frozen training source: '+name)
    if file_sha(config['frequencies']) != contract['frequencies_sha256']:
        raise ValueError('current key frequencies differ from the training contract')
    if file_sha(config['pool_calibration']) != contract['pooling']['calibration_file_sha256']:
        raise ValueError('current pool calibration differs from the training contract')
    dataset_digest = file_sha(dataset)
    receipt = json.loads(data_manifest.read_text(encoding='utf-8'))
    verify_dataset_receipt(receipt, dataset_digest, contract)
    run_summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
    if run_summary['status'] != 'complete' or run_summary['evaluation_checkpoint'] != 'best.pt':
        raise ValueError('final evaluation requires a completed curriculum and selected best checkpoint')
    schedule = json.loads((run/'schedule.json').read_text(encoding='utf-8'))
    if (canonical(schedule) != contract['schedule_sha256']
            or schedule['updates'] != len(schedule['entries'])
            or [entry['step'] for entry in schedule['entries']] != list(range(1, schedule['updates']+1))):
        raise ValueError('saved schedule differs from the locked training budget')
    saved = torch.load(run/'best.pt', map_location='cpu', weights_only=False)
    final = torch.load(run/'final.pt', map_location='cpu', weights_only=False)
    if (final['step'] != schedule['updates'] or final['curriculum_cursor'] != schedule['updates']
            or final['ledger']['attempted_updates'] != schedule['updates']
            or run_summary['ledger'] != final['ledger']):
        raise ValueError('summary/final ledger did not complete the locked schedule budget')
    selection = final['ledger']['selection']
    if selection is None or run_summary['validation_selection'] != selection:
        raise ValueError('summary and final validation selections differ')
    verify_selection_resume(run, selection, contract)
    chosen = [entry for entry in selection['history'] if entry['step'] == selection['best_step']]
    if (len(chosen) != 1 or not chosen[0]['eligible'] or not chosen[0]['full_plan']
            or chosen[0].get('macro_selection_accuracy', chosen[0]['macro_strict_accuracy']) != selection['best_score']
            or chosen[0]['writer_sha256'] != selection['best_writer_sha256']):
        raise ValueError('best checkpoint has no matching eligible full-plan selection record')
    if (saved['method_contract'] != contract or final['method_contract'] != contract
            or saved['step'] != selection['best_step']
            or saved['curriculum_cursor'] != saved['step']
            or saved['ledger']['attempted_updates'] != saved['step']
            or not 0 < saved['step'] <= schedule['updates']
            or tensor_hash(saved['writer'].items()) != selection['best_writer_sha256']):
        raise ValueError('best checkpoint differs from the saved final validation selection')
    worlds, _ = load_worlds(dataset, require_train=False)
    config['device'] = device
    runner, pool_contract = build_runner(config)
    try:
        if tensor_hash(runner.writer.state_dict().items()) != contract['initial_writer_sha256']:
            raise ValueError('evaluation M1/pool initialization differs')
        runner.writer.load_state_dict(saved['writer'], strict=True)
        runner.writer.eval().requires_grad_(False)
        from train_v4_e01 import pool_state_receipt
        pool_state_receipt(runner.writer, pool_contract)
        selected_writer = tensor_hash(runner.writer.state_dict().items())
        if selected_writer != selection['best_writer_sha256']:
            raise ValueError('reconstructed selected writer differs after loading')
        runtime = {'run': str(run.resolve()), 'checkpoint': 'best.pt',
            'checkpoint_sha256': file_sha(run/'best.pt'), 'checkpoint_step': saved['step'],
            'final_checkpoint_sha256': file_sha(run/'final.pt'), 'completed_updates': schedule['updates'],
            'config_sha256': contract['config_sha256'], 'contract_sha256': file_sha(run/'method_contract.json'),
            'dataset_sha256': dataset_digest, 'data_manifest_sha256': file_sha(data_manifest),
            'selected_writer_sha256': selected_writer, 'frequencies_sha256': contract['frequencies_sha256'],
            'pool_calibration_sha256': contract['pooling']['calibration_file_sha256'],
            'validation_plan_sha256': contract['validation']['plan_sha256'],
            'training_seed': config['seed'], 'selection_uses_test': False}
        return runner, worlds, runtime
    except Exception:
        runner.close()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--data-manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    args = parser.parse_args()
    contract = json.loads((args.run/'method_contract.json').read_text(encoding='utf-8'))
    if args.max_new_tokens != contract['validation']['max_new_tokens']:
        raise ValueError('test generation limit must match the predeclared validation limit')
    runner, worlds, runtime = reconstruct_selected(args.run, args.dataset, args.data_manifest, device=args.device)
    try:
        plan = build_test_plan(worlds, dataset_sha256=runtime['dataset_sha256'], seed=runtime['training_seed'])
        result = evaluate_plan(runner, worlds, plan, args.out, dataset_sha256=runtime['dataset_sha256'],
                               max_new_tokens=args.max_new_tokens, runtime=runtime)
        dump(args.out/'test_plan.json', plan)
        print(json.dumps({'status': result['status'], 'official_base': result['official_base'],
                          'checkpoint_step': runtime['checkpoint_step']}), flush=True)
    finally:
        runner.close()


if __name__ == '__main__':
    main()
