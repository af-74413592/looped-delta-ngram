"""The single episode loop for color worlds, relational hops, and mixed tasks."""
import re
import torch
from looped_delta_ngram.data.schema import normalize_episode
from looped_delta_ngram.eval.conditions import get_condition
from looped_delta_ngram.eval.scoring import aggregate_token_metrics
from looped_delta_ngram.diagnostics.provenance import audit_retrieval


def model_turns(sample, facts=None):
    """Construct model inputs without exposing graph, provenance, or task labels."""
    facts = sample['facts'] if facts is None else facts
    legacy = sample['episode_format'] == 'legacy_color'
    fact_targets = sample.get('fact_targets')
    turns = []
    for index, fact in enumerate(facts):
        colors = set(re.findall(r'\b(red|blue|green|yellow)\b', fact.lower()))
        target = 'Noted. ' + fact if fact_targets is None else fact_targets[index]
        turn = {'question': fact, 'target': target,
                'color': next(iter(colors)) if len(colors) == 1 else None, 'turn_type': 'fact'}
        if legacy:
            turn.update(color=re.search(r'\b(red|blue|green|yellow)\b', fact)[0],
                        entity=fact.split(' ', 1)[0], recall_timing_label=0)
        turns.append(turn)
    for qa in sample['questions']:
        if legacy:
            turns.append({**qa, 'turn_type': 'question', 'recall_timing_label': 1})
        else:
            turns.append({'question': qa['question'], 'target': qa['target'],
                          'color': qa.get('color', qa['target']) if qa['target'] == qa.get('color', qa['target']) else None,
                          'turn_type': 'question'})
    return turns


def run_episode(pilot, sample, training, retrieval_mode, alpha, trace, condition, max_tokens):
    sample = normalize_episode(sample)
    legacy = sample['episode_format'] == 'legacy_color'
    aggregation = sample.get('loss_aggregation', 'per_turn_mean')
    pilot.last_loss_aggregation = aggregation
    max_tokens = (18 if legacy else 32) if max_tokens is None else max_tokens
    fact_only_balanced = aggregation == 'balanced_turn_types' and bool(sample['facts'])
    if max_tokens < 1 or (not legacy and not sample['questions'] and not fact_only_balanced):
        raise ValueError('positive max_tokens and at least one question required')
    intervention = get_condition(condition)
    facts = intervention.facts(sample['facts'])
    state = pilot.mem.empty(sample['id'])
    losses, predictions = [], []
    per_type = {'fact': [], 'question': []}
    row_sources, entity_sources = {}, {}
    pilot.last_trace, pilot.last_retrieval_diagnostics = [], []
    pilot.last_condition_audit = {'condition': intervention.name, 'historical_reset': None}
    with intervention.apply(pilot):
        try:
            for index, qa in enumerate(model_turns(sample, facts)):
                if index == len(facts):
                    state, audit = intervention.before_questions(state)
                    pilot.last_condition_audit['historical_reset'] = audit
                before_commits, before_events = dict(state.commits), dict(state.events)
                previous_traces = len(pilot.last_trace)
                state, loss, pred = pilot.answer(state, qa, training, retrieval_mode, alpha,
                                                 max_tokens=max_tokens, trace=trace)
                kind = qa['turn_type']
                if loss is not None:
                    losses.append(loss)
                    per_type[kind].append(loss)
                    pred['teacher_forced_ce'] = float(loss.detach())
                pred.update({'episode': sample['id'], 'world_id': sample.get('world_id', sample['id']),
                             'split': sample.get('split', 'unspecified'), 'turn_index': index,
                             'turn_type': kind, 'question': qa['question'], 'target': qa['target'],
                             'color': qa['color'], 'generated_token_ids': list(pilot.last_reply_ids),
                             'turn_commits': {k: state.commits[k]-before_commits[k] for k in state.commits},
                             'turn_events': {k: state.events[k]-before_events[k] for k in state.events}})
                if legacy:
                    pred.update(entity=qa['entity'], recall_timing_label=qa['recall_timing_label'])
                if 'loss_aggregation' in sample:
                    pred['episode_loss_aggregation'] = aggregation
                if kind == 'question':
                    q_index = index-len(facts)
                    original = sample['questions'][q_index]
                    pred.update({'example_id': original.get('id', f"{sample['id']}/q{q_index}"),
                                 'question_index': q_index, 'answer': original.get('answer', original.get('color')),
                                 'color': original.get('color'), 'hop': original.get('hop', 1),
                                 'allowed_answers': original['allowed_answers'],
                                 'output_style': original.get('output_style', 'no_copy'),
                                 'final_answer_prefix': original.get('final_answer_prefix'),
                                 'pair_id': original.get('pair_id'), 'family': original.get('family', 'unspecified'),
                                 'target_entity': original.get('target_entity'), 'audit': original.get('audit', {})})
                    if original.get('scoring_profile') is not None:
                        pred['scoring_profile'] = original['scoring_profile']
                else:
                    pred['fact_index'] = index
                if getattr(pilot, 'diagnostics', False):
                    if legacy and kind == 'fact':
                        source_id = f'fact-{index}'
                        entity_sources[qa['entity']] = source_id
                        written = set(pilot.last_user_rows)
                        if pred['completed'] and not pilot.no_d3:
                            written.update((h, r) for _, h, r in pilot.mem.events_for(pilot.last_reply_ids))
                        for row in written:
                            row_sources.setdefault(row, set()).add(source_id)
                    read = pilot.last_read_result
                    if read is not None:
                        diagnostic = {'turn_type': kind, **read.summary()}
                        if legacy and kind == 'question':
                            diagnostic['provenance'] = audit_retrieval(
                                read.candidates, read.scores.detach().cpu().tolist(), read.rows,
                                row_sources, entity_sources[qa['entity']],
                                all_weights=read.all_weights.detach().cpu().tolist(),
                                question_touched_rows=pilot.last_user_rows,
                                question_new_rows=pilot.last_new_user_rows)
                        pred['retrieval'] = diagnostic
                        pilot.last_retrieval_diagnostics.append(diagnostic)
                if trace and len(pilot.last_trace) > previous_traces:
                    current = pilot.last_trace[-1]
                    current['turn_type'] = kind
                    if legacy:
                        current['recall_timing_label'] = qa['recall_timing_label']
                    pred.update({k: current[k] for k in
                                 ('gate_probability', 'gate_hard', 'gate_executed', 'gate_reason')})
                predictions.append(pred)
        finally:
            pilot.last_read_result = None
    pilot.last_loss_breakdown = {k: float(torch.stack(v).mean().detach()) for k, v in per_type.items() if v}
    pilot.last_token_metrics = aggregate_token_metrics(predictions)
    if aggregation == 'balanced_turn_types':
        # Average differentiable turn means within each present type, then give
        # those types equal weight. No detached diagnostic enters the objective.
        type_means = [torch.stack(values).mean() for values in per_type.values() if values]
        return torch.stack(type_means).mean() if type_means else None, predictions, state
    return torch.stack(losses).mean() if losses else None, predictions, state
