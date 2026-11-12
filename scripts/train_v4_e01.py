"""Bounded, reproducible E0 / E1 W1-only training and native-read evaluation.

E0 preserves the original probe's per-fact unpatched encoding and supplied
Recall prefix. E1 uses verified normalized longest-suffix memory, paired worlds,
and question-only generation. No semantic retrieval or question/output writes.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter, OrderedDict, defaultdict
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from torch.nn import functional as F

from looped_delta_ngram.model import Pilot
from tiny_native_binding_probe import tensor_hash
from v4_e01_data import (BOOL_METRICS, DIRECT_INSTRUCTION, E0_INSTRUCTION,
                         RECALL_INSTRUCTION, fact_text, load_families,
                         make_schedule, score)

SCHEMA = 'v4_e01_v1'
ENCODING_PREFIX = '<|im_start|>user\n'
SELECTION_SCHEMA = 'v4_validation_ce_selection_v1'
POOL_SCHEMA = 'v4_excess_attention_pool_v1'


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def append(path, value):
    with Path(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(value, ensure_ascii=False) + '\n')


def grad_norm(parameters):
    values = [p.grad.detach().float().square().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


def validate_method_contract(saved, current):
    previous = saved.get('method_contract')
    if previous is not None and previous.get('schema') == SCHEMA and 'qa_batch_size' not in previous:
        # Checkpoints preceding the optional batched path were always serial.
        previous = {**previous, 'qa_batch_size': 1}
    if previous != current:
        keys = sorted(set(previous or {}) | set(current))
        changed = [key for key in keys if (previous or {}).get(key) != current.get(key)]
        raise ValueError('checkpoint method contract differs: ' + ', '.join(changed))


def world_objective(loss_sums, token_counts, *, paired_total_tokens=None):
    """E0 keeps equal-question means; each E1 twin uses one shared denominator."""
    if len(loss_sums) != len(token_counts) or not loss_sums or min(token_counts) < 1:
        raise ValueError('loss sums and positive continuation lengths must align')
    if paired_total_tokens is None:
        return torch.stack([loss/count for loss, count in zip(loss_sums, token_counts)]).mean()
    if paired_total_tokens < sum(token_counts):
        raise ValueError('paired denominator is smaller than this world')
    return torch.stack(loss_sums).sum()/paired_total_tokens


def build_validation_contract(dataset, *, worlds=32, templates_per_bin=20, every=500,
                              patience=4, min_delta=1e-4, min_updates=2000, max_updates=5000):
    """Select only validation worlds and fail closed on the declared coverage.

    The fixed world/template lists are part of the checkpoint method contract.
    Test splits and their labels never enter model selection.
    """
    if min(worlds, templates_per_bin, every, patience, max_updates) < 1 or min_updates < 0:
        raise ValueError('validation sizes/interval/patience must be positive and minimum updates nonnegative')
    if not math.isfinite(min_delta) or min_delta < 0 or min_updates > max_updates:
        raise ValueError('invalid validation minimum improvement or update range')
    dataset = Path(dataset)
    raw = dataset.read_bytes()
    data = json.loads(raw)
    bins = ('near', 'mid', 'far', 'before')
    templates = {row['id']: row for row in data.get('templates', []) if row['pool'] == 'val'}
    counts = Counter(row['bin'] for row in templates.values())
    if counts != {name: templates_per_bin for name in bins}:
        raise ValueError('validation template pool does not have the predeclared templates per bin')
    grouped = defaultdict(dict)
    for record in data['records']:
        if record.get('split') == 'val' and record.get('variant') in ('base', 'swap'):
            if record['variant'] in grouped[record['world_id']]:
                raise ValueError('duplicate validation world variant')
            grouped[record['world_id']][record['variant']] = record
    families = [grouped[key] for key in sorted(grouped) if set(grouped[key]) == {'base', 'swap'}][:worlds]
    if len(families) != worlds:
        raise ValueError('too few complete paired validation worlds')
    seen_templates = set()
    for family in families:
        base, twin = family['base'], family['swap']
        if len(base['facts']) != 4 or len(twin['facts']) != 4 or len(base['swap_pair']) != 2:
            raise ValueError('validation requires four-query worlds with two changed targets')
        for original, swapped in zip(base['facts'], twin['facts']):
            if (original['name'], original['slot'], original['template_id']) != (
                    swapped['name'], swapped['slot'], swapped['template_id']):
                raise ValueError('validation swap changed a name, slot, or template')
            template = templates.get(original['template_id'])
            if template is None or template['bin'] != original['bin']:
                raise ValueError('validation world contains a non-validation template or wrong bin')
            seen_templates.add(original['template_id'])
        if any(base['facts'][slot]['color'] == twin['facts'][slot]['color'] for slot in base['swap_pair']):
            raise ValueError('validation twin does not change both selected colors')
    if seen_templates != set(templates):
        raise ValueError('selected validation worlds do not cover every declared validation template')
    world_ids = [family['base']['world_id'] for family in families]
    template_ids = sorted(seen_templates)
    fingerprint = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    contract = {
        'schema': SELECTION_SCHEMA, 'split': 'val', 'worlds': worlds,
        'world_ids': world_ids, 'world_ids_sha256': fingerprint(world_ids),
        'template_ids': template_ids, 'template_ids_sha256': fingerprint(template_ids),
        'templates_per_bin': templates_per_bin, 'template_counts_by_bin': dict(counts),
        'dataset_sha256': hashlib.sha256(raw).hexdigest(),
        'metric': 'teacher-forced recall CE; base and swap, all four queries, token-weighted',
        'direction': 'min', 'every': every, 'patience': patience,
        'min_delta': min_delta, 'min_updates': min_updates, 'max_updates': max_updates,
        'evaluation_steps': 'step zero, every interval, and final executed step',
        'checkpoint_rule': 'strict lowest observed CE; ties keep the earlier step',
        'min_delta_scope': 'patience reset only, relative to the last significant-improvement CE',
        'selection_uses_test': False,
    }
    return families, contract


def validation_from_config(config, dataset):
    """Reconstruct the optional selection contract; old configurations stay off."""
    if not config.get('validation_every', 0):
        return None, None
    if config['arm'] == 'e0' or config.get('qa_batch_size', 1) != 1:
        raise ValueError('validation selection requires paired E1 and serial QA')
    families, contract = build_validation_contract(dataset, worlds=config.get('validation_worlds', 32),
        templates_per_bin=config.get('validation_templates_per_bin', 20),
        every=config['validation_every'], patience=config.get('early_stop_patience', 4),
        min_delta=config.get('early_stop_min_delta', 1e-4),
        min_updates=config.get('early_stop_min_updates', 2000), max_updates=config['updates'])
    if len(families) < 4:
        raise ValueError('validation selection needs at least four worlds for the empty-memory sentinel')
    contract['empty_sentinel'] = {'worlds': 4, 'cell': '123/recall',
                                  'max_new_tokens': config['max_new_tokens']}
    return families, contract


@torch.no_grad()
def evaluate_validation_ce(runner, families, *, step, loss_tokens):
    """Labelled validation loss only, with no generation or parameter changes."""
    if not runner.e1 or not families:
        raise ValueError('paired E1 validation families required')
    started = time.monotonic()
    writer_hash = tensor_hash(runner.writer.state_dict().items())
    gradient_hash = lambda: tensor_hash((name, p.grad) for name, p in runner.writer.named_parameters()
                                       if p.grad is not None)
    gradients_before = gradient_hash()
    backbone = getattr(runner.pilot, 'base', None)
    versions = {name: value._version for name, value in backbone.named_parameters()} if backbone is not None else {}
    rows = []
    for family in families:
        if set(family) != {'base', 'swap'} or family['base'].get('split') != 'val':
            raise ValueError('only complete validation twins may select a checkpoint')
        continuations = []
        for variant in ('base', 'swap'):
            record = family[variant]
            state = runner.write(record)
            for slot in range(4):
                loss_sum, count = runner.loss(state, record, slot)
                value = float(loss_sum)
                if count < 1 or not math.isfinite(value):
                    raise RuntimeError('nonfinite or empty validation continuation loss')
                continuations.append({'variant': variant, 'slot': slot,
                    'token_loss_sum': value, 'target_tokens': count})
        rows.append({'world_id': family['base']['world_id'],
            'template_ids': [fact['template_id'] for fact in family['base']['facts']],
            'token_loss_sum': sum(row['token_loss_sum'] for row in continuations),
            'target_tokens': sum(row['target_tokens'] for row in continuations),
            'continuations': continuations})
    if writer_hash != tensor_hash(runner.writer.state_dict().items()) or gradient_hash() != gradients_before:
        raise RuntimeError('validation changed writer parameters or gradient buffers')
    if backbone is not None and versions != {name: value._version for name, value in backbone.named_parameters()}:
        raise RuntimeError('validation changed frozen backbone parameters')
    total, tokens = sum(row['token_loss_sum'] for row in rows), sum(row['target_tokens'] for row in rows)
    return {'schema': SELECTION_SCHEMA, 'step': step, 'training_loss_tokens': loss_tokens,
        'ce_nats_per_token': total/tokens, 'token_loss_sum': total, 'target_tokens': tokens,
        'worlds': len(rows), 'continuations': 8*len(rows), 'per_world': rows,
        'writer_sha256': writer_hash, 'parameters_unchanged': True,
        'gradient_buffers_unchanged': True, 'optimizer_steps': 0,
        'seconds': time.monotonic()-started}


def update_validation_selection(state, result, contract):
    """Pure selection state update; no test scores or training loss are read."""
    state = copy.deepcopy(state) if state is not None else {
        'best_ce': None, 'best_step': None, 'best_loss_tokens': None,
        'best_writer_sha256': None, 'patience_reference_ce': None,
        'non_improving_evaluations': 0, 'history': []}
    value, step = result['ce_nats_per_token'], result['step']
    if not math.isfinite(value) or step < 0 or (state['history'] and step <= state['history'][-1]['step']):
        raise ValueError('validation CE must be finite and evaluation steps strictly increasing')
    best_changed = state['best_ce'] is None or value < state['best_ce']
    significant = state['patience_reference_ce'] is None or value < state['patience_reference_ce']-contract['min_delta']
    if best_changed:
        state.update(best_ce=value, best_step=step, best_loss_tokens=result['training_loss_tokens'],
                     best_writer_sha256=result['writer_sha256'])
    if significant:
        state['patience_reference_ce'] = value
        state['non_improving_evaluations'] = 0
    else:
        state['non_improving_evaluations'] += 1
    should_stop = step >= contract['min_updates'] and state['non_improving_evaluations'] >= contract['patience']
    state['history'].append({key: value for key, value in result.items() if key != 'per_world'} | {
        'best_updated': best_changed, 'patience_improved': significant,
        'best_step': state['best_step'], 'best_ce': state['best_ce'],
        'non_improving_evaluations': state['non_improving_evaluations'],
        'patience_stop': should_stop})
    return state, best_changed, should_stop


@torch.no_grad()
def validation_empty_snapshot(runner, families, limit):
    """Sixteen fixed validation questions, not a claim about all test outputs."""
    chosen = families[:4]
    if len(chosen) != 4 or any(family['base'].get('split') != 'val' for family in chosen):
        raise ValueError('empty-memory sentinel requires four validation worlds')
    outputs = []
    for family in chosen:
        record = family['base']
        for slot, fact in enumerate(record['facts']):
            generated = runner.generate(runner.empty(), fact['name'], limit,
                                        mode='recall', orders=(1, 2, 3))
            outputs.append({'world_id': record['world_id'], 'slot': slot, 'name': fact['name'],
                            'tokens': generated['tokens'], 'completed': generated['completed']})
    return {'schema': SELECTION_SCHEMA, 'scope': 'first four validation worlds, all four names, 123/recall empty memory',
        'world_ids': [family['base']['world_id'] for family in chosen], 'questions': len(outputs),
        'cell': '123/recall', 'max_new_tokens': limit, 'outputs': outputs,
        'output_sha256': hashlib.sha256(json.dumps(outputs, sort_keys=True).encode()).hexdigest()}


def validate_selected_checkpoint(saved, selected, contract):
    """Bind a best checkpoint to the last training checkpoint's selection state."""
    state = saved.get('selection_state')
    if not state or not state.get('history'):
        raise ValueError('checkpoint has no validation selection history')
    validate_method_contract(selected, contract)
    if (selected.get('step') != state['best_step'] or selected.get('loss_tokens') != state['best_loss_tokens']
            or tensor_hash(selected['writer'].items()) != state['best_writer_sha256']):
        raise ValueError('best checkpoint differs from the saved validation selection')
    if ('validation_empty_initial_sha256' in saved and
            selected.get('validation_empty_initial_sha256') != saved['validation_empty_initial_sha256']):
        raise ValueError('selected checkpoint has a different empty-memory sentinel receipt')
    return state


def core_writer_hash(writer):
    """Original W1 tensors only, excluding the opt-in pool module and buffer."""
    return tensor_hash((name, value) for name, value in writer.state_dict().items()
                       if not name.startswith('excess_pool.'))


def configure_pooling(pilot, memory, *, kind='block', calibration=None, model_path=None):
    """Register a candidate pool only after binding its calibration to this runtime.

    Lazy calibration imports avoid a cycle with its ENCODING_PREFIX import and
    keep the default block path independent of all candidate code/artifacts.
    """
    if kind == 'block':
        if calibration is not None:
            raise ValueError('block pooling cannot consume a pool calibration')
        return None
    if kind not in ('excess-fixed', 'excess-learned') or memory is None or calibration is None:
        raise ValueError('excess pooling requires E1 and an explicit --pool-calibration')
    from calibrate_v4_excess_attention import load_calibration, runtime_identity, sha
    from looped_delta_ngram.memory.excess_attention import ExcessAttentionPool

    path = Path(calibration)
    payload = load_calibration(path)
    contract = payload['contract']
    identity = runtime_identity(pilot, model_path)
    for name, value in identity.items():
        if contract.get(name) != value:
            raise ValueError(f'pool calibration runtime identity differs: {name}')
    if (contract.get('prefix_text') != ENCODING_PREFIX or payload['prefix_ids'] != pilot.ids(ENCODING_PREFIX)
            or contract.get('absolute_position_start') != 0):
        raise ValueError('pool calibration prefix or absolute positions differ')
    if contract.get('initial_migrated_writer_sha256') != core_writer_hash(memory.W1):
        raise ValueError('pool calibration uses a different core M1 writer initialization')
    if contract.get('capture_source_sha256') != sha(ROOT/'src/looped_delta_ngram/memory/excess_attention.py'):
        raise ValueError('pool calibration capture implementation differs from the runtime')
    if hasattr(memory.W1, 'excess_pool'):
        raise ValueError('writer already has an excess pool')
    pool = ExcessAttentionPool(payload['baseline'], payload['kappa_init'],
                               learnable=kind == 'excess-learned').to(pilot.device)
    memory.W1.add_module('excess_pool', pool)
    memory.W1.pool_score.requires_grad_(False)
    return {'schema': POOL_SCHEMA, 'kind': kind, 'learnable_kappa': kind == 'excess-learned',
        'calibration_file_sha256': sha(path), 'calibration_contract_sha256': payload['contract_sha256'],
        'baseline_tensor_sha256': contract['baseline_tensor_sha256'],
        'initial_kappa': float(pool.kappa.detach()),
        'initial_pool_state_sha256': tensor_hash(pool.state_dict().items()),
        'capture': contract['capture'], 'max_body_tokens': payload['max_body_tokens'],
        'precision_contract': contract['precision_contract'],
        'feature_policy': 'replace only third slot; detached H_t and right-window mean unchanged; same head embeddings',
        'cache_policy': 'empty-memory detached H/emb/S only; recompute p from rho for every write; nonempty capture online',
        'pool_score_active': False}


def pool_state_receipt(writer, contract):
    if contract is None:
        return None
    pool = writer.excess_pool
    if tensor_hash([('baseline', pool.baseline)]) != contract['baseline_tensor_sha256']:
        raise ValueError('checkpoint or runtime changed the calibrated pool baseline')
    pool_hash = tensor_hash(pool.state_dict().items())
    if not contract['learnable_kappa'] and pool_hash != contract['initial_pool_state_sha256']:
        raise ValueError('fixed pool state changed from its calibrated initialization')
    return {'core_writer_sha256': core_writer_hash(writer),
        'pool_state_sha256': pool_hash,
        'kappa': float(pool.kappa.detach()), 'rho': float(pool.rho.detach())}


def pool_diagnostic_summary(rows):
    """Summarize per-token candidate pools without calling them one shared vector."""
    positions = sum(row['positions'] for row in rows)
    masses = [value for row in rows for value in row['weight_sum']]
    attenuations = [value for row in rows for value in row['attenuation']]
    norms = [value for row in rows for value in row['pool_norm']]
    return {'positions': positions,
        'mean_raw_excess_mass': sum(masses)/positions if positions else 0.,
        'max_raw_excess_mass': max(masses, default=0.),
        'zero_excess_positions': sum(value == 0 for value in masses),
        'mean_attenuation': sum(attenuations)/positions if positions else 0.,
        'mean_pool_norm': sum(norms)/positions if positions else 0.,
        'max_pool_norm': max(norms, default=0.)}


class Runner:
    def __init__(self, pilot, memory=None, *, cache_sources=256, encoder_memory=True,
                 pooling='block', attention_capture=None):
        self.pilot, self.memory = pilot, memory
        self.e1 = memory is not None
        self.cache_sources = cache_sources
        self.encoder_memory = encoder_memory
        self.sources = OrderedDict()
        self.encoder_calls = self.encoder_tokens = self.memory_encoder_calls = self.cache_hits = 0
        self.pool_features = []
        self.pooling = pooling
        self.pool_diagnostics = []
        self.last_attention = None
        self.attention_capture = attention_capture
        if pooling not in ('block', 'excess-fixed', 'excess-learned'):
            raise ValueError('unknown source pooling method')
        if pooling == 'block':
            if attention_capture is not None or hasattr(self.writer, 'excess_pool'):
                raise ValueError('block pooling cannot include an excess pool or capture')
        else:
            if not self.e1 or not hasattr(self.writer, 'excess_pool'):
                raise ValueError('excess pooling requires an initialized E1 writer pool')
            if attention_capture is None:
                from looped_delta_ngram.memory.excess_attention import AttentionSumCapture
                self.attention_capture = AttentionSumCapture(pilot.base)

    def close(self):
        if self.attention_capture is not None:
            self.attention_capture.close()

    @property
    def writer(self):
        return self.memory.W1 if self.e1 else self.pilot.mem.W1

    def empty(self):
        return (self.memory if self.e1 else self.pilot.mem).empty('content_only')

    def native(self, state, ids, start=0, orders=(1, 2, 3)):
        if self.e1:
            return self.memory.read(state, ids, start=start, allowed_orders=orders)
        return self.pilot.native(state, ids, start=start)

    def trace(self, state, ids, start=0, orders=(1, 2, 3)):
        if self.e1:
            return self.memory.read_trace(state, ids, start=start, allowed_orders=orders)
        return []

    def encode(self, body_ids, state):
        """Only empty-memory encodings may be reused across episodes/updates.

        An existing row, even if numerically zero, disables the cross-state
        cache. Memory-aware encoder features are detached, while the prior
        differentiable rows remain in the write update graph.
        """
        prefix = self.pilot.ids(ENCODING_PREFIX) if self.e1 else []
        ids = prefix + list(body_ids)
        has_memory = bool(state.delta) and self.e1 and self.encoder_memory
        key = tuple(ids)
        if not has_memory and key in self.sources:
            values = self.sources.pop(key)
            self.sources[key] = values
            hidden, emb = values[:2]
            self.last_attention = values[2].to(self.pilot.device).float() if self.pooling != 'block' else None
            self.cache_hits += 1
            return hidden.to(self.pilot.device).float(), emb.to(self.pilot.device).float()
        with torch.no_grad():
            emb = self.pilot.embeddings(ids)
            residual = None
            if has_memory:
                # The fixed sink prefix is encoding scaffolding, never an
                # address. Body position zero has no cross-prefix suffix.
                body_residual = self.native(state, body_ids)
                residual = torch.cat((body_residual.new_zeros(len(prefix), body_residual.shape[-1]),
                                      body_residual), dim=0)
            if self.pooling == 'block':
                hidden, _ = self.pilot.run_base(emb, residual=residual)
                self.last_attention = None
            else:
                with self.attention_capture:
                    hidden, _ = self.pilot.run_base(emb, residual=residual)
                self.last_attention = self.attention_capture.sum.detach()
            hidden = hidden[len(prefix):].detach()
            emb = emb[len(prefix):].detach()
        self.encoder_calls += 1
        self.encoder_tokens += len(ids)
        self.memory_encoder_calls += int(has_memory)
        if not has_memory and self.cache_sources > 0:
            # Qwen outputs/embeddings are BF16; the pilot's FP32 cast is exact.
            self.sources[key] = hidden.to(device='cpu', dtype=torch.bfloat16), emb.to(device='cpu', dtype=torch.bfloat16)
            if self.pooling != 'block':
                self.sources[key] += (self.last_attention.to(device='cpu', dtype=torch.float32),)
            while len(self.sources) > self.cache_sources:
                self.sources.popitem(last=False)
        return hidden, emb

    def write_blocks(self, blocks):
        state = self.empty()
        self.pool_features = []
        self.pool_diagnostics = []
        if self.pooling != 'block':
            pool = self.writer.excess_pool
            prefix_length = len(self.pilot.ids(ENCODING_PREFIX))
            for ids in blocks:
                hidden, emb = self.encode(ids, state)
                # H/S are frozen and cacheable; p depends on rho and is ALWAYS
                # recomputed outside encode's no_grad boundary, once per write.
                features = pool.feature_triples(hidden, self.last_attention,
                    prefix_length=prefix_length, right_window=self.writer.config.right_window,
                    dtype=self.writer.head_embedding.weight.dtype)
                if torch.is_grad_enabled() and features.requires_grad:
                    features.retain_grad()
                    self.pool_features.append(features)
                self.pool_diagnostics.append(copy.deepcopy(pool.last_stats))
                state = self.memory.write(state, 'D1', ids, hidden, emb, feature_triples=features)
            return state
        # Track the pool input gradient without modifying the writer definition.
        original = self.writer.block_features
        def tracked(hidden):
            features = original(hidden)
            if torch.is_grad_enabled() and features.requires_grad:
                features.retain_grad()
                self.pool_features.append(features)
            return features
        self.writer.block_features = tracked
        try:
            for ids in blocks:
                hidden, emb = self.encode(ids, state)
                if self.e1:
                    state = self.memory.write(state, 'D1', ids, hidden, emb)
                else:
                    state = self.pilot.mem.write(state, 'D1', ids, hidden, emb)
        finally:
            self.writer.block_features = original
        return state

    def write(self, record):
        if self.e1:
            # Future levels can supply actual consecutive body blocks. Each is
            # encoded with the state left by its predecessor, never its text.
            blocks = record.get('blocks', [record['ids']])
        else:
            blocks = [self.pilot.ids(fact_text(record, i)) for i in range(len(record['facts']))]
        return self.write_blocks(blocks)

    def prompt_text(self, name, *, mode='recall', supplied=None, full_text=None):
        instruction = DIRECT_INSTRUCTION if mode == 'direct' else RECALL_INSTRUCTION if self.e1 else E0_INSTRUCTION
        user = instruction + f"What color is {name}'s key?"
        if full_text is not None:
            user = 'Stored facts:\n' + full_text + '\n\n' + user
        if supplied is None:
            supplied = 'Recall:\n' if not self.e1 and mode == 'recall' else ''
        return self.pilot.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': user}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False) + supplied

    def target_ids(self, record, slot):
        fact = record['facts'][slot]
        prompt_text = self.prompt_text(fact['name'])
        target_text = ('Recall:\n' if self.e1 else '') + fact_text(record, slot) + '\nAnswer: ' + fact['color']
        prompt = self.pilot.ids(prompt_text)
        full = self.pilot.ids(prompt_text + target_text)
        if full[:len(prompt)] != prompt:
            raise RuntimeError('target changed the question/prefix tokenization')
        return prompt, full[len(prompt):] + [self.pilot.eos]

    def loss(self, state, record, slot):
        prompt, target = self.target_ids(record, slot)
        ids = prompt + target[:-1]
        residual = self.native(state, ids)
        hidden, _ = self.pilot.run_base(self.pilot.embeddings(ids), residual=residual)
        logits = self.pilot.logit(hidden[len(prompt)-1:])
        if len(logits) != len(target):
            raise RuntimeError('loss positions misaligned')
        losses = F.cross_entropy(logits, torch.tensor(target, device=self.pilot.device), reduction='none')
        return losses.sum(), len(target)

    def loss_world(self, state, record, slots):
        """Batch independent QA continuations sharing one immutable memory.

        Inputs are right-padded; padding is masked from attention and never
        enters the loss. Only continuation prediction states reach the LM head.
        This path is opt-in for E1; the historical E0 path stays serial.
        """
        if not self.e1:
            raise ValueError('batched QA is enabled only for E1')
        layouts = [self.target_ids(record, slot) for slot in slots]
        if not layouts:
            raise ValueError('at least one query is required')
        sequences = [prompt + target[:-1] for prompt, target in layouts]
        length = max(map(len, sequences))
        embeddings, residuals = [], []
        attention_mask = torch.zeros(len(sequences), length, dtype=torch.long, device=self.pilot.device)
        for row, ids in enumerate(sequences):
            padding = length-len(ids)
            embeddings.append(F.pad(self.pilot.embeddings(ids), (0, 0, 0, padding)))
            residuals.append(F.pad(self.native(state, ids), (0, 0, 0, padding)))
            attention_mask[row, :len(ids)] = 1
        inputs = torch.stack(embeddings)
        residual = torch.stack(residuals)
        model = self.pilot.base.model

        def inject(module, positional, keyword):
            current = positional[0] if positional else keyword['hidden_states']
            if current.shape != residual.shape:
                raise RuntimeError('batched residual shape differs from decoder input')
            chosen = current + residual.to(current.dtype)
            if positional:
                return (chosen,) + positional[1:], keyword
            return positional, {**keyword, 'hidden_states': chosen}

        handle = model.layers[1].register_forward_pre_hook(inject, with_kwargs=True)
        try:
            dtype = self.pilot.base.get_input_embeddings().weight.dtype
            output = model(inputs_embeds=inputs.to(dtype), attention_mask=attention_mask,
                           use_cache=False, return_dict=True)
        finally:
            handle.remove()
        selected = torch.cat([output.last_hidden_state[row, len(prompt)-1:len(ids)]
                              for row, ((prompt, _), ids) in enumerate(zip(layouts, sequences))])
        targets = [target for _, target in layouts]
        counts = [len(target) for target in targets]
        labels = torch.tensor([token for target in targets for token in target], device=self.pilot.device)
        losses = F.cross_entropy(self.pilot.logit(selected.float()), labels, reduction='none')
        return [chunk.sum() for chunk in losses.split(counts)], counts

    @torch.no_grad()
    def generate(self, state, name, limit, *, mode='recall', orders=(1, 2, 3), supplied=None, full_text=None):
        prompt = self.prompt_text(name, mode=mode, supplied=supplied, full_text=full_text)
        prefix = supplied if supplied is not None else 'Recall:\n' if not self.e1 and mode == 'recall' else ''
        ids = self.pilot.ids(prompt)
        prompt_length = len(ids)
        hidden, cache = self.pilot.run_base(self.pilot.embeddings(ids), residual=self.native(state, ids, orders=orders))
        output, completed = [], False
        for _ in range(limit):
            token = int(self.pilot.logit(hidden[-1]).argmax())
            if token == self.pilot.eos:
                completed = True
                break
            output.append(token)
            ids.append(token)
            hidden, cache = self.pilot.run_base(self.pilot.embeddings([token]), cache,
                residual=self.native(state, ids, start=len(ids)-1, orders=orders))
        return {'text': prefix + self.pilot.tokenizer.decode(output, skip_special_tokens=True),
                'completed': completed, 'tokens': output, 'prompt_tokens': prompt_length,
                'generated_tokens': len(output), 'read_trace': self.trace(state, ids, orders=orders)}


def pool_gradient_norm(features, width, *, shared=False):
    # The slot is repeated across token events. This norm describes the full
    # feature tensor gradient, not the gradient of the one shared pooled vector.
    gradients = [f.grad[:, 2*width:3*width].float() for f in features if f.grad is not None]
    values = [(g.sum(0) if shared else g).square().sum() for g in gradients]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


def path_audit(runner, family, out, label):
    """One labelled teacher-forced diagnostic; it does not affect training.

    Report each loss group's W1 gradient and its actual prediction-position
    reads. A miss at that position does not erase earlier memory paths.
    """
    record = family['base']
    slot = (record.get('swap_pair') or [0])[0]
    fact = record['facts'][slot]
    state = runner.write(record)
    prompt, target = runner.target_ids(record, slot)
    prompt_text = runner.prompt_text(fact['name'])
    header = 'Recall:\n' if runner.e1 else ''
    sentence = fact_text(record, slot)
    suffix = header + sentence + '\nAnswer: ' + fact['color']
    combined = prompt_text + suffix
    encoded = runner.pilot.tokenizer(combined, add_special_tokens=False, return_offsets_mapping=True)
    if list(encoded['input_ids']) != prompt + target[:-1]:
        raise RuntimeError('path audit tokenizer layout differs from training')
    relative = [(a-len(prompt_text), b-len(prompt_text)) for a, b in encoded['offset_mapping'][len(prompt):]]
    source_color = fact['color_char_span'][0] - fact['sentence_char_span'][0] + len(header)
    fact_end = len(header) + len(sentence)
    answer_start = fact_end + len('\nAnswer: ')
    spans = {'recall_header': (0, len(header)),
             'source_before_value': (len(header), source_color),
             'source_value': (source_color, source_color+len(fact['color'])),
             'source_after_value': (source_color+len(fact['color']), fact_end),
             'answer_delimiter': (fact_end, answer_start),
             'answer_value': (answer_start, len(suffix))}
    groups = {name: [i for i, (a, b) in enumerate(relative) if a < right and b > left]
              for name, (left, right) in spans.items() if right > left}
    groups['eos'] = [len(target)-1]
    ids = prompt + target[:-1]
    trace = runner.trace(state, ids)
    hidden, _ = runner.pilot.run_base(runner.pilot.embeddings(ids), residual=runner.native(state, ids))
    losses = F.cross_entropy(runner.pilot.logit(hidden[len(prompt)-1:]),
        torch.tensor(target, device=runner.pilot.device), reduction='none')
    parameters = [parameter for parameter in runner.writer.parameters() if parameter.requires_grad]
    output = {}
    for name, positions in groups.items():
        if not positions:
            continue
        value = losses[positions].mean()
        gradients = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
        pieces = [g.float().square().sum() for g in gradients if g is not None]
        norm = float(torch.stack(pieces).sum().sqrt()) if pieces else 0.0
        prediction_positions = [len(prompt)-1+i for i in positions]
        output[name] = {'tokens': len(positions), 'loss': float(value.detach()), 'W1_grad_norm': norm,
            'prediction_positions': prediction_positions,
            'direct_read_orders': [trace[i]['order'] for i in prediction_positions] if trace else None,
            'visible_prefix_has_read': [any(t['order'] > 0 for t in trace[:i+1]) for i in prediction_positions] if trace else None}
    name_start = prompt_text.rfind(fact['name'])
    question_name_positions = [i for i, (a, b) in enumerate(encoded['offset_mapping'][:len(prompt)])
                               if a < name_start+len(fact['name']) and b > name_start]
    result = {'world_id': record['world_id'], 'slot': slot, 'groups': output,
              'question_name_positions': question_name_positions,
              'question_name_read_orders': [trace[i]['order'] for i in question_name_positions] if trace else None,
              'read_trace': trace, 'scope': 'one teacher-forced query; group spans may overlap for boundary-merged tokens'}
    if runner.pooling != 'block':
        result['pooling'] = runner.pooling
        result['trainable_parameter_names'] = [name for name, value in runner.writer.named_parameters() if value.requires_grad]
        result['skipped_parameter_names'] = [name for name, value in runner.writer.named_parameters() if not value.requires_grad]
    dump(out / f'{label}_path_audit.json', result)
    return result


@torch.no_grad()
def evaluate(runner, evaluation, out, label, limit, *, diagnostic_worlds=1):
    groups, swap_groups = defaultdict(list), defaultdict(list)
    empty_outputs = {}
    cells = [('123', (1, 2, 3), 'recall'), ('23', (2, 3), 'recall'),
             ('123', (1, 2, 3), 'direct'), ('23', (2, 3), 'direct')] if runner.e1 else [('23', (2, 3), 'recall')]
    for split, families in evaluation.items():
        for index, family in enumerate(families):
            base, twin = family['base'], family.get('swap')
            states = {v: runner.write(record).detach() for v, record in family.items()}
            for order_name, orders, mode in cells:
                cell = f'{order_name}/{mode}'
                per_world = {}
                for slot, fact in enumerate(base['facts']):
                    for condition, state, reference in [('matched', states['base'], base),
                                                       ('empty', runner.empty(), base)] + (
                        [('mismatched', states['swap'], twin)] if twin is not None else []):
                        generated = runner.generate(state, fact['name'], limit, mode=mode, orders=orders)
                        original = score(generated['text'], generated['completed'], fact['color'], fact_text(base, slot), mode)
                        memory = score(generated['text'], generated['completed'], reference['facts'][slot]['color'], fact_text(reference, slot), mode)
                        record = {'checkpoint': label, 'split': split, 'world_id': base['world_id'], 'slot': slot,
                                  'cell': cell, 'condition': condition, 'name': fact['name'], 'bin': fact['bin'],
                                  'name_tokens': fact['name_tokens'], 'original_target': fact['color'],
                                  'memory_target': reference['facts'][slot]['color'],
                                  'changed_by_swap': slot in base.get('swap_pair', []),
                                  **generated, 'original_score': original, 'memory_score': memory}
                        append(out / f'{label}_outputs.jsonl', record)
                        groups[f'{split}/{cell}/{condition}'].append(record)
                        if record['changed_by_swap']:
                            groups[f'{split}/{cell}/{condition}/changed_targets'].append(record)
                        per_world[slot, condition] = memory
                        if condition == 'empty':
                            empty_outputs[f'{split}/{base["world_id"]}/{slot}/{cell}'] = (generated['tokens'], generated['completed'])
                    if index < diagnostic_worlds:
                        generated = runner.generate(runner.empty(), fact['name'], limit, mode=mode,
                                                    orders=orders, full_text=base['text'])
                        record = {'split': split, 'world_id': base['world_id'], 'slot': slot, 'cell': cell,
                                  'condition': 'full_text_oracle', **generated,
                                  'original_score': score(generated['text'], generated['completed'], fact['color'], fact_text(base, slot), mode)}
                        record['memory_score'] = record['original_score']
                        append(out / f'{label}_diagnostics.jsonl', record)
                        groups[f'{split}/{cell}/full_text_oracle'].append(record)
                        if mode == 'recall':
                            sentence_start = fact['sentence_char_span'][0]
                            prefix_end = fact['color_char_span'][0] - sentence_start
                            factual_prefix = 'Recall:\n' + fact_text(base, slot)[:prefix_end].rstrip()
                            diagnostics = [('given_prefix_matched', states['base'], base),
                                           ('given_prefix_empty', runner.empty(), base)]
                            if twin is not None:
                                diagnostics.append(('given_prefix_mismatched', states['swap'], twin))
                            for condition, diag_state, reference in diagnostics:
                                generated = runner.generate(diag_state, fact['name'], limit, mode=mode,
                                                            orders=orders, supplied=factual_prefix)
                                record = {'split': split, 'world_id': base['world_id'], 'slot': slot,
                                          'cell': cell, 'condition': condition, 'gold_prefix_diagnostic_only': True,
                                          **generated, 'original_score': score(generated['text'], generated['completed'],
                                              fact['color'], fact_text(base, slot), mode),
                                          'original_target': fact['color'], 'memory_target': reference['facts'][slot]['color']}
                                record['memory_score'] = score(generated['text'], generated['completed'],
                                    reference['facts'][slot]['color'], fact_text(reference, slot), mode)
                                append(out / f'{label}_diagnostics.jsonl', record)
                                groups[f'{split}/{cell}/{condition}'].append(record)
                if twin is not None:
                    pair = base['swap_pair']
                    result = {metric: all(per_world[slot, condition][metric] for slot in pair
                              for condition in ('matched', 'mismatched')) for metric in ('answer_exact', 'fact_exact')}
                    result['answer_pair_mean'] = sum(all(per_world[slot, condition]['answer_exact']
                        for condition in ('matched', 'mismatched')) for slot in pair)/len(pair)
                    result['both_long'] = all(base['facts'][slot]['d'] > 4 for slot in pair)
                    swap_groups[f'{split}/{cell}'].append(result)
            if index == 0 or (index + 1) % 8 == 0:
                print(json.dumps({'event': 'eval_progress', 'label': label, 'split': split,
                                  'worlds': index+1, 'total': len(families)}), flush=True)
    metrics = {}
    by_bin = {}
    for key, rows in groups.items():
        metrics[key] = {'n': len(rows), **{name: {metric: sum(r[field][metric] for r in rows)/len(rows)
            for metric in BOOL_METRICS} for name, field in [('original_target', 'original_score'), ('memory_target', 'memory_score')]}}
        for bin_name in ('near', 'mid', 'far', 'before'):
            subset = [r for r in rows if r.get('bin') == bin_name]
            if subset:
                by_bin[f'{key}/{bin_name}'] = {'n': len(subset), 'answer_exact': sum(r['original_score']['answer_exact'] for r in subset)/len(subset)}
    swaps = {}
    for key, rows in swap_groups.items():
        for group, subset in [('all', rows), ('long', [r for r in rows if r['both_long']])]:
            swaps[f'{key}/{group}'] = {'n': len(subset), **{m+'_four_correct': sum(r[m] for r in subset)/len(subset) if subset else None
                                                       for m in ('answer_exact', 'fact_exact')}}
            swaps[f'{key}/{group}']['query_pair_both_correct'] = sum(r['answer_pair_mean'] for r in subset)/len(subset) if subset else None
    result = {'metrics': metrics, 'by_distance_bin': by_bin, 'swap_four_correct': swaps,
              'empty_output_sha256': hashlib.sha256(json.dumps(empty_outputs, sort_keys=True).encode()).hexdigest(),
              'mismatch_policy': 'same names/templates/order; exactly two colors exchanged; unchanged targets reported separately in raw outputs',
              'direct_format': 'zero-shot format for E1; only recall trained'}
    dump(out / f'{label}_summary.json', result)
    return result


@torch.no_grad()
def drift_check(runner, families, out, label, count):
    """Small fixed diagnostic suite; no claim that this establishes a KL budget."""
    rows = []
    for family in families[:count]:
        record = family['base']
        name = record['facts'][0]['name']
        state = runner.write(record).detach()
        texts = {'no_entity': 'The weather is mild today. A short walk through the park feels pleasant.',
                 'entity_related': f"The question concerns {name}'s key. Its color is",
                 'entity_unrelated': f'{name} reads a book in the library. The story begins with',
                 'general': 'Water freezes when it becomes sufficiently cold. People use calendars to plan their week.'}
        for group, text in texts.items():
            ids = runner.pilot.ids(text)
            emb = runner.pilot.embeddings(ids)
            h0, _ = runner.pilot.run_base(emb)
            he, _ = runner.pilot.run_base(emb, residual=runner.native(runner.empty(), ids))
            if not torch.equal(h0, he):
                raise RuntimeError('empty-memory residual changed backbone hidden states')
            hm, _ = runner.pilot.run_base(emb, residual=runner.native(state, ids))
            prefix = runner.pilot.ids(record['text'] + '\n\n')
            hf, _ = runner.pilot.run_base(runner.pilot.embeddings(prefix + ids))
            base_log = F.log_softmax(runner.pilot.logit(h0), -1)
            memory_log = F.log_softmax(runner.pilot.logit(hm), -1)
            full_log = F.log_softmax(runner.pilot.logit(hf[len(prefix):]), -1)
            rows.append({'world_id': record['world_id'], 'group': group, 'tokens': len(ids),
                         'kl_base_to_memory': float((base_log.exp() * (base_log-memory_log)).sum(-1).mean()),
                         'kl_fullcontext_to_memory': float((full_log.exp() * (full_log-memory_log)).sum(-1).mean()),
                         'empty_hidden_exact': True, 'memory': state.metadata()})
    result = {'rows': rows, 'scope': 'four fixed diagnostic texts per world; not a general-text KL budget certificate'}
    dump(out / f'{label}_drift.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--writer-bundle', required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--arm', choices=('e0', 'e1-noidf', 'e1-idf'), required=True)
    p.add_argument('--pooling', choices=('block', 'excess-fixed', 'excess-learned'), default='block')
    p.add_argument('--pool-calibration', type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--updates', type=int, default=5000)
    p.add_argument('--train-worlds', type=int, default=0)
    p.add_argument('--holdout-worlds', type=int, default=64)
    p.add_argument('--eval-worlds', type=int, default=16)
    p.add_argument('--diagnostic-worlds', type=int, default=1)
    p.add_argument('--drift-worlds', type=int, default=2)
    p.add_argument('--max-new-tokens', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--cache-sources', type=int, default=256)
    p.add_argument('--qa-batch-size', type=int, choices=(1, 2, 4), default=1)
    p.add_argument('--validation-every', type=int, default=0,
                   help='optional validation-only CE interval; zero preserves the historical fixed budget')
    p.add_argument('--validation-worlds', type=int, default=32)
    p.add_argument('--validation-templates-per-bin', type=int, default=20)
    p.add_argument('--early-stop-patience', type=int, default=4)
    p.add_argument('--early-stop-min-delta', type=float, default=1e-4)
    p.add_argument('--early-stop-min-updates', type=int, default=2000)
    p.add_argument('--checkpoint-every', type=int, default=250)
    p.add_argument('--max-train-seconds', type=float, default=0)
    p.add_argument('--c-max', type=float)
    p.add_argument('--epsilon', type=float)
    p.add_argument('--frequencies', type=Path)
    p.add_argument('--skip-initial-eval', action='store_true')
    p.add_argument('--skip-final-eval', action='store_true')
    p.add_argument('--resume', type=Path)
    p.add_argument('--evaluate-only', action='store_true')
    p.add_argument('--checkpoint', type=Path)
    args = p.parse_args()
    if args.updates < 1 or args.eval_worlds < 1 or args.max_new_tokens < 1 or args.checkpoint_every < 1:
        p.error('positive update/evaluation/checkpoint sizes required')
    if min(args.train_worlds, args.holdout_worlds, args.diagnostic_worlds, args.drift_worlds, args.cache_sources) < 0:
        p.error('world/cache limits must be nonnegative')
    if args.arm != 'e0' and (args.c_max is None or args.epsilon is None):
        p.error('E1 requires predeclared --c-max and --epsilon; supply a saved calibration receipt')
    if args.arm == 'e1-idf' and args.frequencies is None:
        p.error('e1-idf requires --frequencies')
    if args.evaluate_only != (args.checkpoint is not None) or (args.resume and args.evaluate_only):
        p.error('--evaluate-only and --checkpoint must be supplied together, without --resume')
    if args.arm == 'e0' and args.qa_batch_size != 1:
        p.error('E0 preserves the historical serial QA path; use --qa-batch-size 1')
    if args.pooling != 'block' and (args.arm == 'e0' or args.qa_batch_size != 1 or args.pool_calibration is None):
        p.error('excess pooling requires paired E1, serial QA, and --pool-calibration')
    if args.pooling == 'block' and args.pool_calibration is not None:
        p.error('--pool-calibration is only valid for an excess pooling method')
    if args.validation_every < 0:
        p.error('--validation-every must be nonnegative')
    if args.validation_every and (args.arm == 'e0' or args.qa_batch_size != 1):
        p.error('validation selection requires paired E1 with --qa-batch-size 1')
    if args.validation_every and args.resume and args.out.resolve() != args.resume.parent.resolve():
        p.error('validation-selected resume must use the checkpoint existing run directory')
    args.out.mkdir(parents=True, exist_ok=args.resume is not None)
    started = time.monotonic()
    train, evaluation, manifest = load_families(args.dataset, train_worlds=args.train_worlds,
        eval_worlds=args.eval_worlds, holdout_worlds=args.holdout_worlds)
    schedule = make_schedule(train, args.updates, args.seed, paired=args.arm != 'e0')
    schedule_sha = hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest()
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(schema=SCHEMA, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  schedule_sha256=schedule_sha, trainable='W1 only',
                  loss=('mean of two question-level mean continuation CEs; supplied Recall excluded, Answer and EOS included'
                        if args.arm == 'e0' else
                        'all tokens of eight paired continuations weighted equally; supervised Recall, Answer and EOS included'),
                  source_cache='empty-memory frozen encodings only; no cross-state cache',
                  source_blocks='per fact' if args.arm == 'e0' else 'whole world',
                  source_prefix='' if args.arm == 'e0' else ENCODING_PREFIX,
                  source_prefix_written=False, e1_pairing='both worlds, all four queries, every update')
    if args.pooling != 'block':
        config['trainable'] = 'W1 except unused pool_score; ' + ('learned rho' if args.pooling == 'excess-learned' else 'fixed kappa')
        config['source_cache'] = 'empty-memory detached H/emb/S only; p recomputed for every write; nonempty capture online'
    validation_families, selection_contract = validation_from_config(config, args.dataset)
    if selection_contract is not None:
        config['selection_checkpoint'] = 'best.pt'
        config['training_time_scope'] = 'training wall time includes periodic validation; initial validation excluded'
    pilot = Pilot(args.model, args.device, 'recompose', args.seed, args.writer_bundle,
                  score_mode='cosine', temperature=.2, gate_policy='question_only')
    pilot.requires_grad_(False).eval()
    pilot.no_recall = pilot.no_d2 = pilot.no_d3 = True
    memory = None
    if args.arm != 'e0':
        from looped_delta_ngram.memory.v4 import V4Memory, KeyFrequency, TokenNormalizer, NORMALIZATION
        normalizer = TokenNormalizer(pilot.tokenizer)
        frequencies = KeyFrequency.load(args.frequencies, normalizer) if args.frequencies else None
        memory = V4Memory.from_m1(pilot.mem.W1, normalizer, c_max=args.c_max,
            epsilon=args.epsilon, frequencies=frequencies, idf_enabled=args.arm == 'e1-idf').to(pilot.device)
        memory.W1.requires_grad_(True)
    else:
        pilot.mem.W1.requires_grad_(True)
    initial_core_hash = core_writer_hash(memory.W1 if memory is not None else pilot.mem.W1)
    pool_contract = configure_pooling(pilot, memory, kind=args.pooling,
                                      calibration=args.pool_calibration, model_path=args.model)
    runner = Runner(pilot, memory, cache_sources=args.cache_sources, pooling=args.pooling)
    parameters = [parameter for parameter in runner.writer.parameters() if parameter.requires_grad]
    versions = {n: v._version for n, v in pilot.base.named_parameters()}
    active_parameter_ids = {id(v) for v in parameters}
    frozen = [(n, v) for n, v in pilot.named_parameters()
              if not n.startswith('base.') and id(v) not in active_parameter_ids]
    frozen_hash = tensor_hash(frozen)
    initial_hash = tensor_hash(runner.writer.state_dict().items())
    method_contract = {
        'schema': SCHEMA, 'arm': args.arm, 'dataset_sha256': manifest['dataset_sha256'],
        'training_world_ids_sha256': hashlib.sha256(json.dumps(manifest['train_world_ids']).encode()).hexdigest(),
        'model': pilot.writer_receipt['model'],
        'M1_writer_tensor_sha256': pilot.writer_receipt['writer_tensor_sha256'],
        'initial_migrated_writer_sha256': initial_core_hash,
        'source_blocks': config['source_blocks'], 'source_prefix': config['source_prefix'],
        'prefix_address_policy': 'encoding only; zero prefix reads, no cross-prefix key, no prefix writes',
        'encoder_policy': 'empty-memory cache; nonempty state online; frozen features detached' if runner.e1 else 'unpatched per-fact encoder; state-independent frozen cache',
        'reader': 'verified normalized longest suffix 3/2/1, direct single row' if runner.e1 else 'historical raw 2/3 summed divided by sqrt(2)',
        'target_cap': {'c_max': args.c_max, 'epsilon': args.epsilon, 'idf': args.arm == 'e1-idf',
                       'operator': 'smooth target cap before gate; mean update'} if runner.e1 else None,
        'normalization': NORMALIZATION if memory else None,
        'normalizer_vocabulary_sha256': memory.normalizer.vocabulary_fingerprint() if memory else None,
        'frequency_file_sha256': hashlib.sha256(args.frequencies.read_bytes()).hexdigest() if args.frequencies else None,
        'supervision': config['loss'], 'paired_all_queries': runner.e1,
        'qa_batch_size': args.qa_batch_size,
    }
    if selection_contract is not None:
        method_contract['selection'] = selection_contract
    if pool_contract is not None:
        method_contract['pooling'] = pool_contract
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.01)
    first_step, total_tokens = 1, 0
    selection_state = None
    validation_empty_initial = None
    validation_empty_initial_sha = None
    if args.resume:
        saved = torch.load(args.resume, map_location=pilot.device, weights_only=False)
        validate_method_contract(saved, method_contract)
        if saved['arm'] != args.arm or saved['schedule_sha256'] != schedule_sha:
            raise ValueError('resume arm or schedule differs')
        if saved['initial_writer_sha256'] != initial_hash:
            raise ValueError('resume writer initialization differs')
        runner.writer.load_state_dict(saved['writer'], strict=True)
        if pool_contract is not None and saved.get('pool_state') != pool_state_receipt(runner.writer, pool_contract):
            raise ValueError('resume pool state differs from its checkpoint receipt')
        optimizer.load_state_dict(saved['optimizer'])
        first_step, total_tokens = saved['step']+1, saved['loss_tokens']
        initial_hash = saved['initial_writer_sha256']
        if selection_contract is not None:
            selected = torch.load(args.out/'best.pt', map_location='cpu', weights_only=False)
            selection_state = copy.deepcopy(validate_selected_checkpoint(saved, selected, method_contract))
            empty_path = args.out/'validation_empty_initial.json'
            validation_empty_initial_sha = hashlib.sha256(empty_path.read_bytes()).hexdigest()
            if validation_empty_initial_sha != saved.get('validation_empty_initial_sha256'):
                raise ValueError('initial empty-memory sentinel changed on resume')
            validation_empty_initial = json.loads(empty_path.read_text(encoding='utf-8'))
            history_path = args.out/'validation_history.jsonl'
            history = [json.loads(line) for line in history_path.read_text(encoding='utf-8').splitlines()]
            if history != selection_state['history']:
                raise ValueError('validation history differs from the resumed checkpoint; unsafe rewind rejected')
            if json.loads((args.out/'validation_contract.json').read_text(encoding='utf-8')) != selection_contract:
                raise ValueError('validation selection contract changed on resume')
            for row in history:
                raw_path = args.out/row['raw_file']
                if hashlib.sha256(raw_path.read_bytes()).hexdigest() != row['raw_sha256']:
                    raise ValueError('raw validation losses changed on resume')
    evaluation_checkpoint = None
    if args.evaluate_only:
        evaluation_checkpoint = torch.load(args.checkpoint, map_location=pilot.device, weights_only=False)
        validate_method_contract(evaluation_checkpoint, method_contract)
        if evaluation_checkpoint['arm'] != args.arm:
            raise ValueError('evaluation checkpoint arm differs')
        runner.writer.load_state_dict(evaluation_checkpoint['writer'], strict=True)
        if pool_contract is not None and evaluation_checkpoint.get('pool_state') != pool_state_receipt(runner.writer, pool_contract):
            raise ValueError('evaluation pool state differs from its checkpoint receipt')
    if args.resume:
        dump(args.out/'resume_invocation.json', config)
    else:
        dump(args.out/'config.json', config)
        dump(args.out/'data_manifest.json', manifest)
        dump(args.out/'schedule.json', schedule)
        dump(args.out/'method_contract.json', method_contract)
        if selection_contract is not None:
            dump(args.out/'validation_contract.json', selection_contract)
    initialization = {'writer_bundle': pilot.writer_receipt,
         'initial_W1_sha256': initial_hash, 'frozen_addons_sha256': frozen_hash,
         'trainable_parameters': sum(v.numel() for v in parameters),
         'trainable_names': [name for name, value in runner.writer.named_parameters() if value.requires_grad],
         'migration': getattr(memory, 'initialization_receipt', None),
         'base_frozen': not any(v.requires_grad for v in pilot.base.parameters())}
    if pool_contract is not None:
        initialization.update(pooling=args.pooling, initial_core_W1_sha256=initial_core_hash,
            initial_pool_state_sha256=pool_contract['initial_pool_state_sha256'], initial_kappa=pool_contract['initial_kappa'],
            inactive_parameter_names=[name for name, value in runner.writer.named_parameters() if not value.requires_grad])
    dump(args.out/'initialization.json', initialization)
    if args.evaluate_only:
        evaluated = evaluate(runner, evaluation, args.out, 'evaluated', args.max_new_tokens,
                             diagnostic_worlds=args.diagnostic_worlds)
        drift_check(runner, evaluation['train_fit'], args.out, 'evaluated', args.drift_worlds)
        if args.diagnostic_worlds:
            path_audit(runner, evaluation['train_fit'][0], args.out, 'evaluated')
        evaluation_summary = {'schema': SCHEMA, 'status': 'evaluation_complete',
             'arm': args.arm, 'checkpoint': str(args.checkpoint), 'step': evaluation_checkpoint['step'],
             'writer_sha256': tensor_hash(runner.writer.state_dict().items()),
             'evaluated': evaluated, 'elapsed_seconds': time.monotonic()-started}
        if pool_contract is not None:
            evaluation_summary.update(pooling=args.pooling, pool_state=pool_state_receipt(runner.writer, pool_contract))
        dump(args.out/'summary.json', evaluation_summary)
        runner.close()
        return
    baseline = None if args.skip_initial_eval or args.resume else evaluate(
        runner, evaluation, args.out, 'initial', args.max_new_tokens, diagnostic_worlds=args.diagnostic_worlds)
    stop = {'requested': False}
    def stop_request(*_):
        stop['requested'] = True
    signal.signal(signal.SIGTERM, stop_request)
    signal.signal(signal.SIGINT, stop_request)
    def checkpoint(step, label):
        path = args.out / f'{label}.pt'
        value = {'schema': SCHEMA, 'arm': args.arm, 'step': step, 'writer': runner.writer.state_dict(),
                 'optimizer': optimizer.state_dict(), 'loss_tokens': total_tokens,
                 'schedule_sha256': schedule_sha, 'initial_writer_sha256': initial_hash,
                 'method_contract': method_contract}
        if selection_contract is not None:
            value['selection_state'] = copy.deepcopy(selection_state)
            value['validation_empty_initial_sha256'] = validation_empty_initial_sha
        if pool_contract is not None:
            value.update(pool_state=pool_state_receipt(runner.writer, pool_contract),
                initial_core_writer_sha256=initial_core_hash,
                initial_pool_state_sha256=pool_contract['initial_pool_state_sha256'])
        torch.save(value, path)
        dump(args.out/'latest.json', {'checkpoint': path.name, 'step': step, 'loss_tokens': total_tokens})
        return path

    def record_validation(step):
        nonlocal selection_state
        result = evaluate_validation_ce(runner, validation_families, step=step, loss_tokens=total_tokens)
        result['validation_contract_sha256'] = hashlib.sha256(
            json.dumps(selection_contract, sort_keys=True).encode()).hexdigest()
        directory = args.out/'validation'
        directory.mkdir(exist_ok=True)
        raw_path = directory/f'step_{step:06d}.json'
        if raw_path.exists():
            raise FileExistsError(f'refusing to replace existing validation evidence: {raw_path}')
        dump(raw_path, result)
        result['raw_file'] = raw_path.relative_to(args.out).as_posix()
        result['raw_sha256'] = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        selection_state, best_changed, should_stop = update_validation_selection(
            selection_state, result, selection_contract)
        append(args.out/'validation_history.jsonl', selection_state['history'][-1])
        dump(args.out/'selection.json', {'contract': selection_contract, **selection_state})
        if best_changed:
            checkpoint(step, 'best')
        print(json.dumps({'event': 'validation_ce', 'step': step,
            'ce_nats_per_token': result['ce_nats_per_token'], 'best_step': selection_state['best_step'],
            'best_ce': selection_state['best_ce'], 'non_improving_evaluations': selection_state['non_improving_evaluations'],
            'patience_stop': should_stop, 'seconds': result['seconds']}), flush=True)
        return should_stop

    if selection_contract is not None and args.resume is None:
        validation_empty_initial = validation_empty_snapshot(runner, validation_families, args.max_new_tokens)
        dump(args.out/'validation_empty_initial.json', validation_empty_initial)
        validation_empty_initial_sha = hashlib.sha256((args.out/'validation_empty_initial.json').read_bytes()).hexdigest()
        record_validation(0)
    selection_stopped = bool(selection_state and selection_state['history'][-1]['patience_stop'])
    train_started = time.monotonic()
    if pilot.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(pilot.device)
    step = first_step - 1
    for step in range(first_step, args.updates+1):
        if selection_stopped:
            step -= 1
            break
        tick = time.monotonic()
        entry = schedule[step-1]
        family = train[entry['family_index']]
        variants = ('base', 'swap') if args.arm != 'e0' else (entry['variant'],)
        optimizer.zero_grad(set_to_none=True)
        counts = sum(len(runner.target_ids(family[variant], slot)[1]) for variant in variants
                     for slot in (range(4) if args.arm != 'e0' else ((step-1) % 4, (step+1) % 4)))
        tracked, pool_rows, loss_value, observed_tokens = [], [], 0.0, 0
        for variant in variants:
            record = family[variant]
            state = runner.write(record)
            tracked.extend(runner.pool_features)
            pool_rows.extend(runner.pool_diagnostics)
            # E0 retains two queries/update; E1 covers all facts in both twins.
            slots = list(range(4)) if args.arm != 'e0' else [(step-1) % 4, (step+1) % 4]
            sums, world_counts = [], []
            if args.qa_batch_size == 1:
                for slot in slots:
                    loss_sum, tokens = runner.loss(state, record, slot)
                    sums.append(loss_sum)
                    world_counts.append(tokens)
            else:
                for start in range(0, len(slots), args.qa_batch_size):
                    chunk_sums, chunk_counts = runner.loss_world(state, record, slots[start:start+args.qa_batch_size])
                    sums.extend(chunk_sums)
                    world_counts.extend(chunk_counts)
            observed_tokens += sum(world_counts)
            loss = world_objective(sums, world_counts, paired_total_tokens=counts if runner.e1 else None)
            if not loss.requires_grad or not bool(torch.isfinite(loss)):
                raise RuntimeError('loss has no finite W1 gradient path')
            # Release each world's decoder graphs before constructing its twin.
            # Both gradients use the same unmodified writer parameters.
            loss.backward()
            loss_value += float(loss.detach())
            del sums, loss, state
        if observed_tokens != counts:
            raise RuntimeError('paired token denominator changed')
        if any(v.grad is not None for v in pilot.base.parameters()):
            raise RuntimeError('backbone unexpectedly received parameter gradients')
        scorer_before_clip = grad_norm(runner.writer.pool_score.parameters())
        core_gradient = grad_norm(parameter for name, parameter in runner.writer.named_parameters()
                                  if not name.startswith('excess_pool.'))
        pool = runner.writer.excess_pool if pool_contract is not None else None
        rho_gradient_before = float(pool.rho.grad.detach()) if pool is not None and pool.rho.grad is not None else None
        kappa_used = float(pool.kappa.detach()) if pool is not None else None
        if pool is not None and runner.writer.pool_score.weight.grad is not None:
            raise RuntimeError('unused candidate pool_score unexpectedly received gradients')
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
        if not bool(torch.isfinite(norm)):
            raise RuntimeError('writer gradient is nonfinite')
        pool_norm = pool_gradient_norm(tracked, pilot.base.config.hidden_size)
        shared_pool_norm = pool_gradient_norm(tracked, pilot.base.config.hidden_size, shared=True) if pool is None else None
        scorer_norm = grad_norm(runner.writer.pool_score.parameters())
        rho_gradient_after = float(pool.rho.grad.detach()) if pool is not None and pool.rho.grad is not None else None
        optimizer.step()
        total_tokens += counts
        row = {'step': step, 'world_id': entry['world_id'], 'variants': list(variants),
               'loss': loss_value, 'writer_grad_norm_before_clip': float(norm),
               'pool_slot_tensor_grad_norm': pool_norm, 'pool_score_grad_norm_after_clip': scorer_norm,
               'pool_shared_vector_grad_norm': shared_pool_norm,
               'pool_score_grad_norm_before_clip': scorer_before_clip,
               'batch_target_tokens': counts, 'loss_tokens': total_tokens,
               'seconds': time.monotonic()-tick, 'training_seconds': time.monotonic()-train_started}
        if pool is not None:
            row.pop('pool_shared_vector_grad_norm')
            row.pop('pool_score_grad_norm_before_clip')
            row.pop('pool_score_grad_norm_after_clip')
            row.update(pooling=args.pooling, pool_score_active=False,
                pool_slot_tensor_grad_norm=pool_norm if tracked else None,
                pool_input_gradient_scope='per-source-token third-slot tensor; null means not tracked for fixed pooling',
                core_writer_grad_norm_before_clip=core_gradient,
                pool_kappa_used=kappa_used, pool_kappa_after_step=float(pool.kappa.detach()),
                pool_rho_grad_before_clip=rho_gradient_before, pool_rho_grad_after_clip=rho_gradient_after,
                pool_rho_trainable=pool.rho.requires_grad, pool_diagnostics=pool_diagnostic_summary(pool_rows))
        append(args.out/'metrics.jsonl', row)
        if step == first_step or step % 25 == 0:
            print(json.dumps(row), flush=True)
        time_limited = args.max_train_seconds > 0 and row['training_seconds'] >= args.max_train_seconds
        if (selection_contract is not None and not stop['requested']
                and (step % selection_contract['every'] == 0 or step == args.updates or time_limited)):
            selection_stopped = record_validation(step)
        if step % args.checkpoint_every == 0:
            checkpoint(step, f'step_{step}')
        if stop['requested'] or time_limited or selection_stopped:
            break
    checkpoint(step, 'final')
    training_seconds = time.monotonic()-train_started
    training_peak_memory = torch.cuda.max_memory_allocated(pilot.device) if pilot.device.type == 'cuda' else None
    final_writer_hash = tensor_hash(runner.writer.state_dict().items())
    final_pool_state = pool_state_receipt(runner.writer, pool_contract)
    if versions != {n: v._version for n, v in pilot.base.named_parameters()} or tensor_hash(frozen) != frozen_hash:
        raise RuntimeError('frozen parameters changed')
    selected_step, selected_tokens, selected_writer_hash = step, total_tokens, final_writer_hash
    if selection_contract is not None:
        selected = torch.load(args.out/'best.pt', map_location=pilot.device, weights_only=False)
        validate_selected_checkpoint({'selection_state': selection_state,
            'validation_empty_initial_sha256': validation_empty_initial_sha}, selected, method_contract)
        runner.writer.load_state_dict(selected['writer'], strict=True)
        selected_step, selected_tokens = selected['step'], selected['loss_tokens']
        selected_writer_hash = tensor_hash(runner.writer.state_dict().items())
        if pool_contract is not None and selected.get('pool_state') != pool_state_receipt(runner.writer, pool_contract):
            raise ValueError('selected pool state differs from its checkpoint receipt')
    selected_pool_state = pool_state_receipt(runner.writer, pool_contract)
    validation_empty_check = None
    if selection_contract is not None and not stop['requested']:
        selected_empty = validation_empty_snapshot(runner, validation_families, args.max_new_tokens)
        unchanged = selected_empty == validation_empty_initial
        validation_empty_check = {'schema': SELECTION_SCHEMA, 'selected_step': selected_step,
            'initial_output_sha256': validation_empty_initial['output_sha256'],
            'selected_output_sha256': selected_empty['output_sha256'],
            'empty_generation_unchanged': unchanged, 'scope': selected_empty['scope'],
            'questions': selected_empty['questions'], 'initial_receipt_sha256': validation_empty_initial_sha,
            'selected': selected_empty}
        dump(args.out/'validation_empty_generation_check.json', validation_empty_check)
        if not unchanged:
            raise RuntimeError('selected checkpoint changed the validation empty-memory sentinel')
    trained = None if args.skip_final_eval or stop['requested'] else evaluate(
        runner, evaluation, args.out, 'trained', args.max_new_tokens, diagnostic_worlds=args.diagnostic_worlds)
    if baseline is not None and trained is not None and baseline['empty_output_sha256'] != trained['empty_output_sha256']:
        raise RuntimeError('training changed empty-memory generation')
    drift = drift_check(runner, evaluation['train_fit'], args.out, 'trained', args.drift_worlds) if not stop['requested'] else None
    if args.diagnostic_worlds and not stop['requested']:
        path_audit(runner, evaluation['train_fit'][0], args.out, 'trained')
    result = {'schema': SCHEMA, 'status': 'interrupted_saved' if stop['requested'] else 'complete' if selection_stopped else 'time_limited_saved' if step < args.updates else 'complete',
              'arm': args.arm, 'updates': step, 'loss_tokens': total_tokens,
              'training_seconds': training_seconds, 'elapsed_seconds': time.monotonic()-started,
              'initial_W1_sha256': initial_hash, 'final_W1_sha256': final_writer_hash,
              'base_frozen_unchanged': True, 'frozen_addons_unchanged': True,
              'empty_generation_unchanged': baseline is not None and trained is not None,
              'encoder_calls': runner.encoder_calls, 'encoder_tokens': runner.encoder_tokens,
              'training_peak_cuda_memory_bytes': training_peak_memory,
              'memory_aware_encoder_calls': runner.memory_encoder_calls, 'source_cache_hits': runner.cache_hits,
              'schedule_sha256': schedule_sha, 'initial': baseline, 'trained': trained,
              'drift_file': 'trained_drift.json' if drift is not None else None,
              'limitations': ['single seed', 'fixed question wording', 'direct answer is zero-shot format',
                              'finite generation limit', 'drift suite is diagnostic, no calibrated KL guarantee']}
    if selection_contract is not None:
        result.update(executed_updates=step, selected_step=selected_step, selected_loss_tokens=selected_tokens,
            selected_W1_sha256=selected_writer_hash, evaluation_checkpoint='best.pt',
            last_training_checkpoint='final.pt', validation_selection=selection_state,
            termination_reason='interrupted' if stop['requested'] else 'validation_patience' if selection_stopped else
                'max_updates' if step == args.updates else 'max_train_seconds')
        result['empty_generation_unchanged'] = bool(validation_empty_check and validation_empty_check['empty_generation_unchanged'])
        result['empty_generation_check_scope'] = '16 questions from the first four validation worlds, 123/recall empty memory'
        result['empty_generation_check_file'] = 'validation_empty_generation_check.json' if validation_empty_check else None
    if pool_contract is not None:
        result.update(pooling=args.pooling, initial_core_W1_sha256=initial_core_hash,
            final_core_W1_sha256=final_pool_state['core_writer_sha256'],
            selected_core_W1_sha256=selected_pool_state['core_writer_sha256'],
            initial_pool_state_sha256=pool_contract['initial_pool_state_sha256'],
            final_pool_state_sha256=final_pool_state['pool_state_sha256'],
            selected_pool_state_sha256=selected_pool_state['pool_state_sha256'],
            initial_kappa=pool_contract['initial_kappa'], final_kappa=final_pool_state['kappa'],
            selected_kappa=selected_pool_state['kappa'])
    dump(args.out/'summary.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('initial', 'trained')}), flush=True)
    runner.close()


if __name__ == '__main__':
    main()
