"""Shared teacher-forced/free evaluation with historical scoring reducers."""
import json
import re
import time
from pathlib import Path
import torch
from .scoring import score, aggregate_token_metrics, aggregate_retrieval, _summarize
from .conditions import COLORS, get_condition
from looped_delta_ngram.data.schema import normalize_episode, load_episodes


@torch.no_grad()
def evaluate(pilot, samples, evidence_mode='correct', no_d3=False, no_d2=False,
             *, condition=None, max_tokens=None):
    samples = [normalize_episode(s) for s in samples]
    if not samples:
        raise ValueError('cannot evaluate empty samples')
    formats = {s['episode_format'] for s in samples}
    if len(formats) != 1:
        raise ValueError('evaluate one scoring format at a time')
    intervention = get_condition(condition or evidence_mode)
    previous = pilot.no_d2, pilot.no_d3
    pilot.no_d2, pilot.no_d3 = no_d2, no_d3
    records = []
    try:
        for sample in samples:
            loss, tf, tf_state = pilot.episode(sample, training=True,
                condition=intervention.name, max_tokens=max_tokens)
            tf_audit = pilot.last_condition_audit
            breakdown = dict(pilot.last_loss_breakdown)
            _, free, state = pilot.episode(sample, training=False,
                condition=intervention.name, trace=True, max_tokens=max_tokens)
            records.append({'episode': sample['id'], 'split': sample.get('split', 'unspecified'),
                            'teacher_forced_predictions': tf, 'predictions': free,
                            'teacher_forced_ce': float(loss), 'ce_by_turn_type': breakdown,
                            **({'loss_aggregation': sample['loss_aggregation']}
                               if 'loss_aggregation' in sample else {}),
                            'teacher_forced_memory': tf_state.metadata(), 'memory': state.metadata(),
                            'teacher_forced_condition_audit': tf_audit,
                            'condition_audit': pilot.last_condition_audit})
    finally:
        pilot.no_d2, pilot.no_d3 = previous
        pilot.last_trace = []
    from looped_delta_ngram.train.checkpoint import retrieval_protocol
    if 'legacy_color' in formats:
        result = _legacy_summary(pilot, records, intervention.name)
    else:
        result = _generic_summary(pilot, records, intervention.name,
                            no_d2 or intervention.name == 'no_d2',
                            no_d3 or intervention.name == 'no_d3')
    result.update(retrieval_protocol(pilot), memory_reset='each_episode; teacher_forced_and_free_states_independent')
    return result


def evaluate_hops(pilot, samples, condition='correct', *, no_d2=False, no_d3=False, max_tokens=32):
    """Compatibility call signature; execution uses evaluate and the same Pilot."""
    return evaluate(pilot, samples, condition=condition, no_d2=no_d2,
                    no_d3=no_d3, max_tokens=max_tokens)


def run_evaluation(config):
    from looped_delta_ngram.model import Pilot, REVISION
    from looped_delta_ngram.train.checkpoint import load_checkpoint, load_addons_strict, retrieval_protocol, sha256
    from looped_delta_ngram.utils.io import dump, resolve_saved_asset
    if config.get('baseline'):
        from .baselines import run_baseline
        return run_baseline(config)
    payload, receipt = load_checkpoint(config['checkpoint'], purpose='weights',
                                      compatibility=config.get('compatibility', 'auto'))
    settings = dict(receipt['effective_args'])
    for key in ('model', 'writer_bundle', 'device', 'input_mode', 'seed', 'score_mode',
                'temperature', 'gate_policy', 'diagnostics', 'retrieval_space'):
        if key in config:
            settings[key] = config[key]
    for key in ('model', 'writer_bundle'):
        if settings.get(key):
            settings[key] = str(resolve_saved_asset(settings[key], config['checkpoint'], config.get('root')))
    data_path = Path(config.get('data') or Path(config['checkpoint']).parent/'data.json')
    samples = load_episodes(data_path, splits=config.get('splits', ['test']))
    if config.get('eval_size'):
        samples = samples[:config['eval_size']]
    out = Path(config['out'])
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config.get('num_threads', 4))
    torch.backends.cuda.matmul.allow_tf32 = True
    pilot = Pilot(settings['model'], settings.get('device', 'cuda:0'), settings['input_mode'],
                  settings['seed'], settings.get('writer_bundle'), settings['score_mode'],
                  settings['temperature'], settings['gate_policy'], settings.get('diagnostics', True),
                  retrieval_space=settings['retrieval_space'])
    load_addons_strict(pilot, payload['addons'])
    pilot.requires_grad_(False).eval()
    pilot.gate_warmup = False
    manifest = {**config, 'model_revision': REVISION, 'checkpoint_receipt': receipt,
                **retrieval_protocol(pilot),
                'effective_model_settings': settings, 'data_sha256': sha256(data_path),
                'selected_episode_ids': [s['id'] for s in samples],
                'checkpoint_gate_policy': receipt['effective_args']['gate_policy'],
                'gate_policy_override': settings['gate_policy'] != receipt['effective_args']['gate_policy'],
                'checkpoint_retrieval_space': receipt['effective_args']['retrieval_space'],
                'retrieval_space_override': settings['retrieval_space'] != receipt['effective_args']['retrieval_space']}
    dump(out/'config.json', manifest)
    dump(out/'selected_episodes.json', samples)
    started = time.time()
    summary = {}
    for condition in config.get('conditions', [config.get('condition', 'correct')]):
        condition = get_condition(condition).name
        value = evaluate(pilot, samples, condition=condition, max_tokens=config.get('max_tokens'),
                         no_d2=config.get('no_d2', False), no_d3=config.get('no_d3', False))
        dump(out/(condition+'.json'), value)
        summary[condition] = {k: v for k, v in value.items() if k not in ('predictions', 'episodes')}
    result = {'elapsed_seconds': time.time()-started, 'evaluations': summary}
    dump(out/'summary.json', result)
    print(json.dumps({'event': 'complete', 'out': str(out), **result}), flush=True)
    return result



def _legacy_summary(pilot, records, evidence_mode):
    predictions = [p for r in records for p in r['predictions']]
    tf_predictions = [p for r in records for p in r['teacher_forced_predictions']]
    ce = [r['teacher_forced_ce'] for r in records]
    breakdown = [r['ce_by_turn_type'] for r in records]
    row_counts = [r['memory']['registered_rows'] for r in records]
    questions = [p for p in predictions if p['turn_type']=='question']
    facts = [p for p in predictions if p['turn_type']=='fact']
    gates = {}
    for kind in ('fact','question'):
        turns = [p for p in predictions if p['turn_type']==kind]
        gates[kind] = {'trigger_rate':sum(p['gate_hard'] for p in turns)/max(len(turns),1),
                       'mean_probability':sum(p['gate_probability'] for p in turns)/max(len(turns),1),
                       'timing_accuracy':sum(p['gate_hard']==bool(p['recall_timing_label']) for p in turns)/max(len(turns),1)}
    result = {**score(questions), 'teacher_forced_ce': sum(ce)/max(len(ce),1),
            'teacher_forced_ce_by_turn_type':{kind:sum(x[kind] for x in breakdown)/max(len(breakdown),1)
                                             for kind in ('fact','question')},
            'fact_reply_metrics':score(facts), 'gate_by_turn_type':gates,
            'teacher_forced_token_metrics':aggregate_token_metrics(tf_predictions),
            'retrieval_metrics':aggregate_retrieval(predictions),
            'mean_registered_rows': sum(row_counts)/max(len(row_counts),1),
            'predictions': predictions}
    if evidence_mode == 'mismatch':
        translation = dict(zip(COLORS,COLORS[1:]+COLORS[:1]))
        counterfactual = [{**p,'color':translation[p['color']],
                           'target':re.sub(r'\b(red|blue|green|yellow)\b',lambda m:translation[m[0]],p['target'])}
                          for p in questions]
        result['counterfactual_assignment_metrics'] = score(counterfactual)
    return result

def _generic_summary(pilot, records, condition, no_d2, no_d3):
    groups = sorted({(p['split'], p['hop']) for r in records for p in r['predictions']
                     if p['turn_type'] == 'question'})
    styles = sorted({p.get('output_style', 'no_copy') for r in records for p in r['predictions']
                     if p['turn_type'] == 'question'})
    family_styles = sorted({(p.get('family', 'unspecified'), p.get('output_style', 'no_copy'))
                            for r in records for p in r['predictions'] if p['turn_type'] == 'question'})
    families = sorted({family for family, _ in family_styles})
    return {**_summarize(records), 'condition': condition, 'no_d2': no_d2, 'no_d3': no_d3,
            'gate_policy': pilot.gate_policy, 'gate_warmup': pilot.gate_warmup,
            'by_split_and_hop': {f'{s}/h{h}': _summarize(records, s, h) for s, h in groups},
            'by_output_style': {style: _summarize(records, output_style=style) for style in styles},
            'by_family': {family: _summarize(records, family=family) for family in families},
            'by_family_and_output_style': {
                f'{family}/{style}': _summarize(records, output_style=style, family=family)
                for family, style in family_styles},
            'predictions': [p for r in records for p in r['predictions']], 'episodes': records}
