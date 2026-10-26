"""Read-only validation diagnostics for frozen completed P1 checkpoints.

Uses the original Pilot.answer/episode algorithms. Intercepts their scalar CE
calls for reporting only; no additional loss, backward pass or optimizer exists.
Closed-gate score probes never execute F2 and are explicitly labeled as probes.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import re
import time

import torch
from looped_delta_ngram.model import pilot as model_api
from looped_delta_ngram.model.pilot import Pilot
from looped_delta_ngram.data.worlds import dataset
from looped_delta_ngram.train.checkpoint import load_checkpoint, load_addons_strict
from looped_delta_ngram.diagnostics.common import resolve_saved_asset


def distribution(scores):
    scores = scores.detach().float()
    n = len(scores)
    if not n:
        return {'candidates': 0}
    selected = scores.sort(descending=True).values[:min(8, n)]
    top = selected.softmax(0)
    dense = scores.softmax(0)
    entropy = lambda p: float(-(p * p.clamp_min(1e-30).log()).sum())
    return {'candidates': n, 'top8_max_weight': float(top.max()),
            'top8_entropy_nats': entropy(top),
            'top8_effective_rows': math.exp(entropy(top)),
            'score_min': float(scores.min()), 'score_max': float(scores.max()),
            'score_std': float(scores.std(unbiased=False)),
            'top1_top2_score_gap': float(selected[0]-selected[1]) if n > 1 else None,
            'dense_max_weight': float(dense.max()), 'dense_entropy_nats': entropy(dense),
            'dense_effective_rows': math.exp(entropy(dense))}


class DiagnosticPilot(Pilot):
    def start_collection(self, trajectory, episode_id):
        self.instrument = True
        self.trajectory = trajectory
        self.episode_id = episode_id
        self.current_context = None

    def prepare(self, *args, **kwargs):
        if not getattr(self, 'instrument', False):
            return super().prepare(*args, **kwargs)
        kwargs['trace'] = True
        result = super().prepare(*args, **kwargs)
        trace = self.last_trace[-1]
        read = trace['read']
        probe = read is None
        if read is None:
            # H1 and the post-D1 snapshot already exist. This probe only scores
            # stored rows and never calls F2 or commits D2.
            read = self.mem.retrieve(trace['pre_d2'], trace['h1'][-1], mode='hard')
        self.read_records.append({
            'episode': self.episode_id, 'trajectory': self.trajectory,
            'turn_type': self.current_context['turn_type'],
            'input': self.current_context['question'],
            'gate_probability': trace['gate_probability'],
            'gate_hard': trace['gate_hard'], 'gate_executed': trace['gate_executed'],
            'diagnostic_only_closed_gate_probe': probe, **distribution(read.scores),
        })
        return result

    def answer(self, state, qa, training, *args, **kwargs):
        if not getattr(self, 'instrument', False):
            return super().answer(state, qa, training, *args, **kwargs)
        self.current_context = qa
        self.active_ce = []
        result = super().answer(state, qa, training, *args, **kwargs)
        if training:
            encoded = self.tokenizer(qa['target'], add_special_tokens=False,
                                     return_offsets_mapping=True)
            token_ids = encoded['input_ids'] + [self.eos]
            offsets = list(encoded['offset_mapping']) + [(0, 0)]
            color_matches = list(re.finditer(r'\b' + re.escape(qa['color']) + r'\b', qa['target']))
            spans = [(match.start(), match.end()) for match in color_matches]
            if not spans:
                raise AssertionError('target color span missing')
            losses = torch.stack([item[0] for item in self.active_ce]).cpu().tolist()
            observed_ids = torch.cat([item[1].reshape(-1) for item in self.active_ce]).cpu().tolist()
            if observed_ids != token_ids:
                raise AssertionError('diagnostic token alignment differs from original answer')
            row = {'episode': self.episode_id, 'turn_type': qa['turn_type'],
                   'target': qa['target'], 'reported_turn_mean_ce': float(result[1]),
                   'captured_turn_mean_ce': sum(losses)/len(losses), 'tokens': []}
            for token, offset, ce in zip(token_ids, offsets, losses):
                color_token = any(offset[0] < hi and offset[1] > lo for lo, hi in spans)
                row['tokens'].append({'id': token,
                                      'text': self.tokenizer.decode([token]),
                                      'color_token': color_token, 'ce': ce})
            self.ce_records.append(row)
        self.current_context = None
        self.active_ce = []
        return result


def aggregate(records, fields):
    return {field: {'mean': sum(row[field] for row in records)/len(records),
                    'min': min(row[field] for row in records),
                    'max': max(row[field] for row in records)}
            for field in fields} if records else {}


@torch.no_grad()
def diagnose(run_path, root, device, samples):
    checkpoint_path = run_path/'final_addons.pt'
    checkpoint, compatibility_receipt = load_checkpoint(checkpoint_path, purpose='weights')
    if compatibility_receipt['profile'] != 'p1_v1':
        raise ValueError('readout diagnostic requires the p1_v1 checkpoint profile')
    args = compatibility_receipt['effective_args']
    pilot = DiagnosticPilot(str(resolve_saved_asset(args['model'], checkpoint_path, root)),
                            device, args['input_mode'], args['seed'],
                            writer_bundle=str(resolve_saved_asset(args['writer_bundle'], checkpoint_path, root)),
                            retrieval_space=args['retrieval_space'])
    load_addons_strict(pilot, checkpoint['addons'])
    pilot.requires_grad_(False)
    pilot.eval()
    pilot.gate_policy = 'learned'
    pilot.gate_warmup = False
    pilot.read_records, pilot.ce_records = [], []
    pilot.instrument = False
    reference_loss, _, reference_state = pilot.episode(samples[0], training=True)
    reference_value = float(reference_loss)
    original_ce = model_api.F.cross_entropy

    def capture_ce(*ce_args, **ce_kwargs):
        loss = original_ce(*ce_args, **ce_kwargs)
        if getattr(pilot, 'instrument', False) and pilot.current_context is not None:
            pilot.active_ce.append((loss.detach(), ce_args[1].detach()))
        return loss

    parity = None
    model_api.F.cross_entropy = capture_ce
    try:
        for index, sample in enumerate(samples):
            pilot.start_collection('teacher_forced', sample['id'])
            loss, _, state = pilot.episode(sample, training=True, trace=True)
            if index == 0:
                exact_state = (state.counts == reference_state.counts
                               and set(state.delta) == set(reference_state.delta)
                               and all(torch.equal(state.delta[row], reference_state.delta[row])
                                       for row in state.delta))
                parity = {'original_mean_ce': reference_value, 'instrumented_mean_ce': float(loss),
                          'ce_exact': reference_value == float(loss), 'final_memory_exact': exact_state}
                if not parity['ce_exact'] or not exact_state:
                    raise AssertionError(f'diagnostic changed original episode: {parity}')
            pilot.start_collection('free_generation', sample['id'])
            pilot.episode(sample, training=False, trace=True)
    finally:
        model_api.F.cross_entropy = original_ce
    summaries = {}
    fields = ('top8_max_weight', 'top8_entropy_nats', 'score_std', 'top1_top2_score_gap',
              'dense_max_weight', 'dense_entropy_nats', 'candidates')
    for trajectory in ('teacher_forced', 'free_generation'):
        summaries[trajectory] = {}
        for kind in ('fact', 'question'):
            rows = [r for r in pilot.read_records if r['trajectory'] == trajectory and r['turn_type'] == kind]
            executed = [r for r in rows if r['gate_executed']]
            closed = [r for r in rows if r['diagnostic_only_closed_gate_probe']]
            summaries[trajectory][kind] = {'n': len(rows), 'executed': len(executed),
                                         'closed_gate_probes': len(closed),
                                         'executed_distribution': aggregate(executed, fields),
                                         'all_including_closed_probes': aggregate(rows, fields)}
    ce_summary = {}
    for kind in ('fact', 'question'):
        turns = [r for r in pilot.ce_records if r['turn_type'] == kind]
        ce_summary[kind] = {}
        for label, is_color in (('color_tokens', True), ('other_tokens_including_eos', False)):
            values = [t['ce'] for row in turns for t in row['tokens'] if t['color_token'] == is_color]
            ce_summary[kind][label] = {'tokens': len(values), 'mean_ce': sum(values)/len(values)}
        ce_summary[kind]['mean_turn_ce'] = sum(row['reported_turn_mean_ce'] for row in turns)/len(turns)
    result = {'run': run_path.name, 'checkpoint_step': checkpoint['step'],
              'checkpoint_compatibility': compatibility_receipt,
              'validation_episode_ids': [s['id'] for s in samples], 'parity': parity,
              'readout_summary': summaries, 'teacher_forced_ce_summary': ce_summary,
              'readout_records': pilot.read_records, 'ce_records': pilot.ce_records,
              'limitations': ['Four validation episodes only; no test access or parameter tuning.',
                              'Closed-gate probes score already-stored rows but are not executed predictions.',
                              'CE is diagnostic teacher forcing; previous target responses enter D3 exactly as in original TF evaluation.',
                              'Color token spans are used only to categorize already-computed losses.'],
              'no_training': True, 'all_parameters_frozen': all(not p.requires_grad for p in pilot.parameters())}
    del pilot, checkpoint, reference_state
    torch.cuda.empty_cache()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    # Only the first four validation episodes are evaluated.
    samples = dataset()['validation'][:4]
    start = time.time()
    results = []
    for name in ('recompose_anneal_seed17_v1', 'feedback_anneal_seed17_v1'):
        result = diagnose(args.root/'runs'/name, args.root, args.device, samples)
        results.append(result)
        print(json.dumps({'run': name, 'parity': result['parity'],
                          'ce': result['teacher_forced_ce_summary'],
                          'readout': result['readout_summary']}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump({'elapsed_seconds': time.time()-start, 'runs': results}, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'complete': True, 'out': str(args.out)}), flush=True)


if __name__ == '__main__':
    main()
