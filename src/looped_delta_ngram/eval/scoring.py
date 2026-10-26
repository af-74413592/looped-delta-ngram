"""Pure scoring and aggregation; parsing and arithmetic preserve legacy behavior."""
from collections import defaultdict
import re

from ..data.worlds import COLORS


def aggregate_token_metrics(predictions):
    result = {}
    for kind in ('fact','question'):
        turns = [p.get('token_metrics',{}) for p in predictions if p.get('turn_type')==kind]
        result[kind] = {}
        for metric in ('color_ce','other_ce','color_rank','color_top1'):
            values = [t[metric] for t in turns if metric in t]
            if values:
                result[kind][metric] = sum(values)/len(values)
    return result


def aggregate_retrieval(predictions):
    reads = [p['retrieval'] for p in predictions if p.get('turn_type')=='question' and 'retrieval' in p]
    result = {'executed_question_reads':len(reads)}
    for key in ('max_weight','entropy_nats','effective_rows','candidate_count','score_std','top1_top2_gap'):
        values = [r[key] for r in reads if r.get(key) is not None]
        if values:
            result[key+'_mean'] = sum(values)/len(values)
    if reads:
        provenance = [r['provenance'] for r in reads if 'provenance' in r]
        for key in ('hit_at_k','random_hit_at_k','relevant_best_rank',
                    'exclusive_hit_at_k','random_exclusive_hit_at_k',
                    'relevant_weight_mass','shared_source_selected_fraction',
                    'question_touched_selected_fraction','question_new_selected_fraction'):
            values = [p[key] for p in provenance if p.get(key) is not None]
            if values:
                result[key+'_mean'] = sum(values)/len(values)
    return result


def score(predictions):
    correct, exact, completed = 0, 0, 0
    q_correct = [0, 0]
    for i,p in enumerate(predictions):
        found = re.findall(r'\b(red|blue|green|yellow)\b', p['text'].lower())
        valid = len(set(found)) == 1 and found[0] == p['color']
        correct += int(valid)
        q_correct[i % 2] += int(valid)
        exact += int(p['text'].strip() == p['target'])
        completed += int(p['completed'])
    n = len(predictions)
    return {'n_questions': n, 'color_accuracy': correct/max(n,1),
            'full_reply_exact_match': exact/max(n,1), 'eos_completion': completed/max(n,1),
            'first_question_accuracy': q_correct[0]/max(n//2,1),
            'second_question_accuracy': q_correct[1]/max(n//2,1)}


def normalized_answer(value):
    return ' '.join(value.casefold().split())


def parse_final_answer(text, prefix):
    """Require one answer label, on the final nonblank line, without multiline whitespace."""
    lines = [line for line in text.splitlines() if line.strip()]
    label = r'^[ \t]*' + re.escape(prefix)
    if not lines or sum(bool(re.match(label, line, re.IGNORECASE)) for line in lines) != 1:
        return None
    match = re.fullmatch(label[1:] + r'[ \t]*(.+?)[ \t]*',
                         lines[-1], re.IGNORECASE)
    return normalized_answer(match[1]) if match and match[1].strip() else None


def score_hop_questions(predictions):
    correct, whole_reply_unique, exact, normalized, completed = 0, 0, 0, 0, 0
    n_color_questions = 0
    positions = defaultdict(list)
    for pred in predictions:
        answer = pred.get('answer', pred.get('color'))
        expected = normalized_answer(answer)
        choices = {normalized_answer(c) for c in pred.get('allowed_answers', COLORS)}
        if expected not in choices:
            raise ValueError('prediction target answer is absent from allowed_answers')
        found = set(re.findall(r'\b(?:red|blue|green|yellow)\b', pred['text'].casefold()))
        is_color_question = expected in COLORS
        legacy_valid = is_color_question and found == {expected}
        n_color_questions += is_color_question
        prefix = pred.get('final_answer_prefix')
        if prefix is not None:
            # The final nonblank line excludes colors copied in evidence.
            parsed = parse_final_answer(pred['text'], prefix)
            valid = parsed in choices and parsed == expected
        else:
            if normalized_answer(pred['target']) != expected:
                raise ValueError('multi-part targets require final_answer_prefix')
            valid = normalized_answer(pred['text']) == expected
        correct += valid
        whole_reply_unique += legacy_valid
        exact += pred['text'].strip() == pred['target']
        normalized += normalized_answer(pred['text']) == normalized_answer(pred['target'])
        completed += bool(pred['completed'])
        positions[pred.get('question_index', 0)].append(valid)
    n = len(predictions)
    return {'n_questions': n, 'n_color_questions': n_color_questions,
            'color_accuracy': whole_reply_unique / n_color_questions if n_color_questions else None,
            'final_answer_accuracy': correct / max(n, 1),
            'whole_reply_unique_color_accuracy_legacy': whole_reply_unique / n_color_questions if n_color_questions else None,
            'answer_parsing': 'explicit_final_nonblank_line_when_supplied_else_normalized_full_reply; casefold_and_whitespace_only',
            'full_reply_exact_match': exact / max(n, 1),
            'strict_normalized_exact_match': normalized / max(n, 1),
            'eos_completion': completed / max(n, 1),
            'question_position_accuracy': {str(k): sum(v) / len(v) for k, v in positions.items()}}


def _mean(values):
    return sum(values) / len(values) if values else None


def _summarize(records, split=None, hop=None, output_style=None, family=None):
    def selected(p):
        return ((split is None or p['split'] == split) and (hop is None or p.get('hop') == hop)
                and (output_style is None or p.get('output_style') == output_style)
                and (family is None or p.get('family') == family))
    questions = [p for r in records for p in r['predictions'] if p['turn_type'] == 'question' and selected(p)]
    worlds = {p['episode'] for p in questions}
    chosen = [r for r in records if r['episode'] in worlds]
    facts = [p for r in chosen for p in r['predictions'] if p['turn_type'] == 'fact']
    tf = [p for r in chosen for p in r['teacher_forced_predictions']
          if p['turn_type'] == 'fact' or selected(p)]
    gates = {}
    for kind, turns in (('fact', facts), ('question', questions)):
        gates[kind] = {'n_turns': len(turns),
                       'mean_probability': _mean([p['gate_probability'] for p in turns]),
                       'trigger_rate': _mean([int(p['gate_hard']) for p in turns]),
                       'execution_rate': _mean([int(p['gate_executed']) for p in turns])}
    return {**score_hop_questions(questions), 'n_episodes': len(chosen),
            'teacher_forced_ce': _mean([p['teacher_forced_ce'] for p in tf]),
            'ce_aggregation': 'mean_of_turn_mean_token_CE_including_EOS',
            'teacher_forced_ce_by_turn_type': {
                kind: _mean([p['teacher_forced_ce'] for p in tf if p['turn_type'] == kind])
                for kind in ('fact', 'question')},
            'teacher_forced_token_metrics': aggregate_token_metrics(tf),
            'fact_reply_metrics': {'n_turns': len(facts),
                                   'full_reply_exact_match': _mean([p['text'].strip() == p['target'] for p in facts]),
                                   'eos_completion': _mean([p['completed'] for p in facts])},
            'gate_by_turn_type': gates, 'retrieval_metrics': aggregate_retrieval(questions),
            'mean_registered_rows': _mean([r['memory']['registered_rows'] for r in chosen])}


# Stable descriptive names; legacy names above remain importable.
score_legacy_color = score
score_questions = score_hop_questions
summarize_episodes = _summarize
