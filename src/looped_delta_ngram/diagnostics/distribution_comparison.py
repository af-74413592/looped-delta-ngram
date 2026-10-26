"""Read stored diagnostic JSON only; no torch, model load, or GPU calls."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

COLORS = ('red', 'blue', 'green', 'yellow')
METRICS = ('forward_kl_q_teacher_p_student', 'reverse_kl_p_student_q_teacher',
           'jsd', 'teacher_top64_mass', 'student_mass_on_teacher_top64')
PARITY = ('reply_token_ids_bit_exact', 'reply_completion_bit_exact', 'ce_bit_exact',
          'memory_metadata_equal', 'memory_values_bit_exact')


def read(path):
    return json.loads(path.read_text())


def mean(values):
    return sum(values) / len(values) if values else None


def kl(q, p):
    result = 0.0
    for qi, pi in zip(q, p):
        if qi > 0:
            if pi <= 0:
                return None  # Explicit undefined/infinite support; never silently smooth.
            result += qi * math.log(qi / pi)
    return max(0.0, result)


def audit_trajectory(payload, summary, samples):
    trajectory = payload['trajectory']
    contexts = {(c['episode'], c['qa_index']): c for c in payload['contexts']}
    rows_by_context = defaultdict(list)
    for row in payload['records']:
        assert row['response_prefix_ids'] == row['teacher_response_prefix_ids']
        assert all(math.isfinite(row[name]) and row[name] >= 0 for name in METRICS)
        rows_by_context[(row['episode'], row['qa_index'])].append(row)
    predictions_by_episode = defaultdict(list)
    for pred in payload['predictions']:
        predictions_by_episode[pred['episode']].append(pred)
    causal_checks, eos_checks = 0, 0
    for key, context in contexts.items():
        episode, qa_index = key
        sample = samples[episode]
        predictions = predictions_by_episode[episode]
        turns = [{'question': fact} for fact in sample['facts']] + sample['questions']
        target_index = len(sample['facts']) + qa_index
        expected_messages = []
        for index in range(target_index):
            expected_messages.extend([{'role': 'user', 'content': turns[index]['question']},
                                      {'role': 'assistant', 'content': predictions[index]['text']}])
        expected_messages.append({'role': 'user', 'content': turns[target_index]['question']})
        assert context['teacher_history_messages'] == expected_messages
        causal_checks += 1
        rows = sorted(rows_by_context[key], key=lambda row: row['step'])
        actual = context['actual_reply_ids']
        assert len(rows) == len(actual) + int(context['completed'])
        for step, row in enumerate(rows):
            assert row['step'] == step and row['response_prefix_ids'] == actual[:step]
            if step < len(actual):
                assert row['chosen_next_id'] == actual[step]
            else:
                assert context['completed'] and row['chosen_next_id'] == 151645
                eos_checks += 1
        aligned = [r for r in rows if r['color_metrics'] is not None]
        if trajectory == 'gold':
            assert len(aligned) == 1
            assert aligned[0]['chosen_next_id'] == aligned[0]['color_metrics']['gold_token_id']
        for row in aligned:
            probe = row['color_metrics']
            assert row['gold_color_position_aligned']
            assert len(set(probe['alternative_token_ids'].values())) == 4
            assert probe['gold_color'] == sample['questions'][qa_index]['color']
            assert probe['gold_token_id'] == probe['alternative_token_ids'][probe['gold_color']]
            for model in ('teacher', 'student'):
                distribution = probe[model + '_four_color_conditional']
                assert abs(sum(distribution.values()) - 1) < 1e-6
                assert all(0 <= probability <= 1 for probability in distribution.values())
    reported = summary['trajectories'][trajectory]['distribution_metrics']
    for group in ('all', 'color', 'other'):
        rows = payload['records'] if group == 'all' else [r for r in payload['records'] if r['token_group'] == group]
        assert reported[group]['n'] == len(rows)
        for metric in METRICS:
            assert mean([r[metric] for r in rows]) == reported[group][metric]

    aligned = [r for r in payload['records'] if r['color_metrics'] is not None]
    derived = []
    for row in aligned:
        cm = row['color_metrics']
        q = [cm['teacher_four_color_conditional'][color] for color in COLORS]
        p = [cm['student_four_color_conditional'][color] for color in COLORS]
        derived.append({
            'episode': row['episode'], 'qa_index': row['qa_index'], 'step': row['step'],
            'gold_color': cm['gold_color'],
            'forward_kl_4color': kl(q, p), 'reverse_kl_4color': kl(p, q),
            'full_vocab_forward_kl_at_color_prefix': row[METRICS[0]],
            'full_vocab_reverse_kl_at_color_prefix': row[METRICS[1]],
            'teacher_four_color_mass': cm['teacher_four_color_mass'],
            'student_four_color_mass': cm['student_four_color_mass'],
            'teacher_correct_color_probability': cm['teacher_correct_color_probability'],
            'student_correct_color_probability': cm['student_correct_color_probability'],
            'teacher_conditional_correct_color_probability': q[COLORS.index(cm['gold_color'])],
            'student_conditional_correct_color_probability': p[COLORS.index(cm['gold_color'])],
            'teacher_top1_text': row['teacher_top1_text'],
            'teacher_top1_is_gold_color_token': cm['teacher_top1_is_gold_color_token'],
            'teacher_top1_is_any_of_four_color_tokens': row['teacher_top1_id'] in cm['alternative_token_ids'].values(),
            'teacher_conditional_top1_is_gold': cm['teacher_conditional_top1_color'] == cm['gold_color'],
            'student_top1_is_gold_color_token': cm['student_top1_is_gold_color_token'],
            'student_conditional_top1_is_gold': cm['student_conditional_top1_color'] == cm['gold_color'],
        })
    fields = ('forward_kl_4color', 'reverse_kl_4color',
              'full_vocab_forward_kl_at_color_prefix', 'full_vocab_reverse_kl_at_color_prefix',
              'teacher_four_color_mass', 'student_four_color_mass',
              'teacher_correct_color_probability', 'student_correct_color_probability',
              'teacher_conditional_correct_color_probability', 'student_conditional_correct_color_probability')
    stats = {field + '_mean': mean([row[field] for row in derived if row[field] is not None])
             for field in fields}
    stats['four_color_KL_infinite_support_rows'] = sum(row['forward_kl_4color'] is None or
                                                      row['reverse_kl_4color'] is None for row in derived)
    stats['teacher_full_vocab_top1_wrong'] = sum(not r['teacher_top1_is_gold_color_token'] for r in derived)
    stats['teacher_top1_wrong_color_token'] = sum(r['teacher_top1_is_any_of_four_color_tokens'] and
                                                 not r['teacher_top1_is_gold_color_token'] for r in derived)
    stats['teacher_top1_noncolor_token'] = sum(not r['teacher_top1_is_any_of_four_color_tokens'] for r in derived)
    stats['teacher_noncolor_top1_token_counts'] = dict(Counter(r['teacher_top1_text'] for r in derived
                                                             if not r['teacher_top1_is_any_of_four_color_tokens']))
    stats['teacher_conditional_color_wrong'] = sum(not r['teacher_conditional_top1_is_gold'] for r in derived)
    stats['student_full_vocab_top1_wrong'] = sum(not r['student_top1_is_gold_color_token'] for r in derived)
    stats['student_conditional_color_wrong'] = sum(not r['student_conditional_top1_is_gold'] for r in derived)
    qas = [pred for pred in payload['predictions'] if pred['turn_type'] == 'question']
    correct = 0
    for pred in qas:
        found = re.findall(r'\b(red|blue|green|yellow)\b', pred['text'].lower())
        correct += int(len(set(found)) == 1 and found[0] == pred['color'])
    independent_score = {'n_questions': len(qas), 'color_correct': correct,
                         'exact_reply': sum(p['text'].strip() == p['target'] for p in qas),
                         'eos_complete': sum(p['completed'] for p in qas)}
    assert correct / len(qas) == summary['trajectories'][trajectory]['reply_metrics']['color_accuracy']
    assert independent_score['exact_reply'] / len(qas) == summary['trajectories'][trajectory]['reply_metrics']['full_reply_exact_match']
    assert independent_score['eos_complete'] / len(qas) == summary['trajectories'][trajectory]['reply_metrics']['eos_completion']
    return {'trajectory': trajectory,
            'audits': {'actual_response_prefix_ids_and_chosen_tokens': True,
                       'teacher_context_exactly_prior_observed_turns_plus_current_user': True,
                       'causal_contexts_verified': causal_checks, 'completed_eos_verified': eos_checks,
                       'summary_aggregates_exactly_recomputed': True,
                       'independent_reply_score_matches': True},
            'coverage': {'qa_count': len(contexts), 'all_qa_tokens': len(payload['records']),
                         'actual_generated_color_tokens': sum(r['token_group'] == 'color' for r in payload['records']),
                         'exact_gold_color_prefixes': len(derived),
                         'qa_with_exact_gold_color_prefix': len({(r['episode'], r['qa_index']) for r in aligned}),
                         'free_roundtrip_warning_contexts': sum(bool(c['free_color_alignment_warning']) for c in contexts.values())},
            'aligned_gold_color_prefix_stats': stats,
            'full_vocab_by_token_group': reported,
            'reply_metrics': independent_score,
            'reply_metrics_are_free_accuracy': trajectory == 'free',
            'aligned_rows': derived}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    options = parser.parse_args(argv)
    root = options.root.resolve()
    result = {'protocol': 'stored_distribution_comparison_v1',
              'generated_at_utc': datetime.now(timezone.utc).isoformat(),
              'source_files_read_only': True, 'new_model_forwards': 0,
              'notes': ['All KL uses natural logarithms (nats).',
                        'Full-vocabulary KL at a color position still contains noncolor/format probability.',
                        'Four-color KL conditions on four validated color-token IDs; its mass must be read alongside it.',
                        'Gold histories and replies are teacher-forced diagnostics, not free accuracy.',
                        'Free aligned-color metrics cover only exact gold-color prefixes, with coverage stated.',
                        'Free full-history teacher includes the student actual prior replies, which can be wrong.',
                        'N=1 bit-exact parity is checked under diagnostic deterministic algorithms; this is not a claim that historical training was deterministic.'],
              'runs': {}, 'gold_teacher_pairwise_checks': []}
    gold_reference = None
    for directory in sorted((root / 'results').glob('distribution*')):
        if not directory.is_dir() or not (directory / 'summary.json').exists():
            continue
        summary = read(directory / 'summary.json')
        if summary.get('protocol') != 'read_only_distribution_gap_v1' or summary.get('status') != 'complete':
            continue
        key = summary['input_mode'] + '_step' + str(summary['checkpoint_step'])
        assert key not in result['runs'], 'Ambiguous duplicate completed diagnostic: ' + key
        assert summary['KD_training'] is False and summary['backward_called'] is False
        assert summary['runtime']['deterministic_algorithms'] is True
        assert summary['runtime']['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
        for records in summary['validation'].values():
            for parity in records.values():
                assert all(parity[field] for field in PARITY)
                assert parity['memory_max_abs_difference'] == 0.0
                assert parity['reference_memory_sha256'] == parity['comparison_memory_sha256']
        for name, expected in summary['source_sha256'].items():
            assert hashlib.sha256((Path(summary['source_snapshot']) / name).read_bytes()).hexdigest() == expected
        data = read(Path(summary['source_run']) / 'data.json')
        samples = {sample['id']: sample for sample in data['train']}
        run = {'directory': str(directory), 'checkpoint_step': summary['checkpoint_step'],
               'input_mode': summary['input_mode'], 'checkpoint_sha256': summary['checkpoint_sha256'],
               'strict_parity_passed': True, 'source_identity_verified': True,
               'episode_ids': summary['episode_ids'], 'trajectories': {}}
        for trajectory in summary['trajectories']:
            payload = read(directory / (trajectory + '.json'))
            run['trajectories'][trajectory] = audit_trajectory(payload, summary, samples)
            if trajectory == 'gold':
                teacher_identity = {
                    'contexts': [(c['episode'], c['qa_index'], c['teacher_history_messages'], c['teacher_prompt_ids']) for c in payload['contexts']],
                    'rows': [(r['episode'], r['qa_index'], r['step'], r['response_prefix_ids'], r['teacher_top5'],
                              None if r['color_metrics'] is None else {name: value for name, value in r['color_metrics'].items() if name.startswith('teacher_')})
                             for r in payload['records']]}
                if gold_reference is None:
                    gold_reference = (key, teacher_identity)
                else:
                    result['gold_teacher_pairwise_checks'].append({
                        'reference': gold_reference[0], 'comparison': key,
                        'same_gold_context_prompt_prefix_and_saved_teacher_distributions': teacher_identity == gold_reference[1]})
        result['runs'][key] = run
    expected = {'recompose_step80', 'recompose_step400', 'hidden_feedback_step80', 'hidden_feedback_step400'}
    result['status'] = 'complete' if expected <= result['runs'].keys() else 'partial_waiting_for_remaining_runs'
    result['missing_runs'] = sorted(expected - result['runs'].keys())
    output = options.out or root / 'results/distribution_comparison_v1.json'
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    brief = {key: {trajectory: {'coverage': value['coverage'],
                               'color': value['aligned_gold_color_prefix_stats'],
                               'replies': value['reply_metrics']}
                   for trajectory, value in run['trajectories'].items()} for key, run in result['runs'].items()}
    print(json.dumps({'status': result['status'], 'missing_runs': result['missing_runs'],
                      'gold_teacher_pairwise_checks': result['gold_teacher_pairwise_checks'], 'runs': brief}, indent=2))


if __name__ == '__main__':
    main()
