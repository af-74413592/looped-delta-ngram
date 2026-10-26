"""Pure scoring and aggregation with explicit profiles and unchanged legacy contracts."""
from collections import Counter, defaultdict
import re
import string

from ..data.worlds import COLORS


SCORING_VERSION = 'canonical_episode_answer_scoring_v1'
LEGACY_SCORING_VERSION = 'legacy_sentence_color_scoring_v1'
HOTPOT_SCORING_PROFILE = 'hotpot_answer_v1'
HOTPOT_SCORING_VERSION = 'hotpot_official_answer_full_reply_v1'


def normalize_hotpot_answer(value):
    """Official Hotpot answer normalization, deliberately distinct from generic."""
    value = ''.join(character for character in value.lower() if character not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', value).split())


def hotpot_answer_scores(prediction, answer):
    """Answer-only EM/F1 on the entire reply; no extraction or alias expansion.

    Matches hotpotqa/hotpot hotpot_evaluate_v1.py at
    3635853403a8735609ee997664e1528f4480762a, including special and empty answers.
    """
    predicted, expected = normalize_hotpot_answer(prediction), normalize_hotpot_answer(answer)
    exact = predicted == expected
    if not exact and ({predicted, expected} & {'yes', 'no', 'noanswer'}):
        return {'exact_match': exact, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
    predicted_tokens, expected_tokens = predicted.split(), expected.split()
    overlap = sum((Counter(predicted_tokens) & Counter(expected_tokens)).values())
    if not overlap:
        return {'exact_match': exact, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
    precision, recall = overlap / len(predicted_tokens), overlap / len(expected_tokens)
    return {'exact_match': exact, 'f1': 2 * precision * recall / (precision + recall),
            'precision': precision, 'recall': recall}


def question_scoring_profile(question):
    profile = question.get('scoring_profile')
    if profile not in (None, HOTPOT_SCORING_PROFILE):
        raise ValueError('unsupported question scoring_profile: ' + str(profile))
    if profile == HOTPOT_SCORING_PROFILE:
        answer = question.get('answer', question.get('color'))
        if (not isinstance(answer, str) or question.get('target', answer) != answer
                or question.get('final_answer_prefix') is not None or question.get('answer_aliases')):
            raise ValueError('hotpot_answer_v1 requires one bare answer target, no prefix or aliases')
    return profile


def scoring_metadata(questions):
    """Version each selected answer contract without changing legacy metadata."""
    profiles = {question_scoring_profile(question) for question in questions}
    if not profiles or profiles == {None}:
        return {'scoring_version': SCORING_VERSION}
    if profiles == {HOTPOT_SCORING_PROFILE}:
        return {'scoring_version': HOTPOT_SCORING_VERSION, 'scoring_profile': HOTPOT_SCORING_PROFILE}
    return {'scoring_version': 'profiled_episode_answer_scoring_v1', 'scoring_profile': 'mixed',
            'scoring_profiles': sorted(profile or SCORING_VERSION for profile in profiles)}


def answer_contract(question):
    if question_scoring_profile(question) == HOTPOT_SCORING_PROFILE:
        return 'hotpot_normalized_full_reply'
    return 'final_labeled_line' if question.get('final_answer_prefix') is not None else 'normalized_full_reply'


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
    answer_f1 = []
    for pred in predictions:
        profile = question_scoring_profile(pred)
        answer = pred.get('answer', pred.get('color'))
        expected = normalized_answer(answer)
        choices = {normalized_answer(c) for c in pred.get(
            'allowed_answers', [answer] if profile == HOTPOT_SCORING_PROFILE else COLORS)}
        if expected not in choices:
            raise ValueError('prediction target answer is absent from allowed_answers')
        found = set(re.findall(r'\b(?:red|blue|green|yellow)\b', pred['text'].casefold()))
        is_color_question = expected in COLORS
        legacy_valid = is_color_question and found == {expected}
        n_color_questions += is_color_question
        prefix = pred.get('final_answer_prefix')
        if profile == HOTPOT_SCORING_PROFILE:
            hotpot = hotpot_answer_scores(pred['text'], answer)
            valid = hotpot['exact_match']
            answer_f1.append(hotpot['f1'])
        elif prefix is not None:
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
    result = {'n_questions': n, 'n_color_questions': n_color_questions,
            'color_accuracy': whole_reply_unique / n_color_questions if n_color_questions else None,
            'final_answer_accuracy': correct / max(n, 1),
            'whole_reply_unique_color_accuracy_legacy': whole_reply_unique / n_color_questions if n_color_questions else None,
            'answer_parsing': 'explicit_final_nonblank_line_when_supplied_else_normalized_full_reply; casefold_and_whitespace_only',
            'full_reply_exact_match': exact / max(n, 1),
            'strict_normalized_exact_match': normalized / max(n, 1),
            'eos_completion': completed / max(n, 1),
            'question_position_accuracy': {str(k): sum(v) / len(v) for k, v in positions.items()}}
    if answer_f1:
        result.update(scoring_metadata(predictions), answer_f1=sum(answer_f1) / len(answer_f1),
                      n_answer_f1_questions=len(answer_f1),
                      answer_parsing='per_question_scoring_profile; hotpot_answer_v1_scores_complete_reply')
    return result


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
    result = {**score_hop_questions(questions), 'n_episodes': len(chosen),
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
    policies = {record.get('loss_aggregation', 'per_turn_mean') for record in chosen}
    if policies - {'per_turn_mean', 'balanced_turn_types'}:
        raise ValueError('unknown episode loss_aggregation')
    if 'balanced_turn_types' in policies:
        episode_losses = []
        for record in chosen:
            turns = [prediction for prediction in record['teacher_forced_predictions']
                     if prediction['turn_type'] == 'fact' or selected(prediction)]
            if record.get('loss_aggregation', 'per_turn_mean') == 'balanced_turn_types':
                means = [_mean([prediction['teacher_forced_ce'] for prediction in turns
                                if prediction['turn_type'] == kind]) for kind in ('fact', 'question')]
                episode_losses.append(_mean([value for value in means if value is not None]))
            else:
                episode_losses.append(_mean([prediction['teacher_forced_ce'] for prediction in turns]))
        result.update(teacher_forced_ce_unweighted_turn_mean=result['teacher_forced_ce'],
                      teacher_forced_ce=_mean([value for value in episode_losses if value is not None]),
                      ce_aggregation=('mean_of_episode_balanced_turn_type_CE_including_EOS'
                                      if policies == {'balanced_turn_types'}
                                      else 'mean_of_episode_objectives_including_EOS'),
                      loss_aggregations=sorted(policies))
    return result


# Stable descriptive names; legacy names above remain importable.
score_legacy_color = score
score_questions = score_hop_questions
summarize_episodes = _summarize


def answer_words(text, allowed_answers):
    """Historical whole-reply mention diagnostic, never final-answer scoring."""
    pattern = r'(?<!\w)(?:' + '|'.join(re.escape(word) for word in allowed_answers) + r')(?!\w)'
    return re.findall(pattern, text.casefold())


def score_baseline_reply(text, question, completed):
    """Adapt a baseline reply to exactly the generic episode scoring contract.

    Canonical Episode questions already contain these defaults. Keeping the
    same defaults here also supports the old pure helper call signatures:
    absent target means the bare answer; absent prefix never invents Answer:.
    The legacy mention and metric aliases remain diagnostics only.
    """
    answer = question.get('answer', question.get('color'))
    target = question.get('target', answer)
    prefix = question.get('final_answer_prefix')
    profile = question_scoring_profile(question)
    choices = question.get('allowed_answers', [answer] if profile == HOTPOT_SCORING_PROFILE else COLORS)
    prediction = {**question, 'text': text, 'answer': answer, 'target': target,
                  'allowed_answers': choices, 'final_answer_prefix': prefix,
                  'completed': bool(completed)}
    metrics = score_hop_questions([prediction])
    if profile == HOTPOT_SCORING_PROFILE:
        parsed = normalize_hotpot_answer(text) or None
    else:
        parsed = parse_final_answer(text, prefix) if prefix is not None else normalized_answer(text) or None
    mentions = answer_words(text, choices)
    unique = sorted(set(mentions))
    lines = [line for line in text.splitlines() if line.strip()]
    is_color = bool(metrics['n_color_questions'])
    normalized_exact = bool(metrics['strict_normalized_exact_match'])
    result = {
        **scoring_metadata([question]),
        'answer_contract': answer_contract(question),
        'parsed_final_answer': parsed,
        'final_answer_correct': bool(metrics['final_answer_accuracy']),
        'final_answer_format_valid': parsed is not None,
        'full_reply_exact_match': bool(metrics['full_reply_exact_match']),
        'strict_normalized_reply_match': normalized_exact,
        'strict_normalized_exact': normalized_exact,
        'eos_complete': bool(completed),
        'answer_only_one_line': (len(lines) == 1 and parsed is not None
                                if question.get('output_style') == 'answer_only' else None),
        'is_color_question': is_color,
        'whole_reply_unique_color_correct': is_color and bool(metrics['color_accuracy']),
        'unique_color_correct': len(unique) == 1 and unique[0] == answer,
        'mentioned_colors': unique,
        'color_mentions': mentions,
        'evidence': None,
    }
    if profile == HOTPOT_SCORING_PROFILE:
        result['answer_f1'] = metrics['answer_f1']
    return result
