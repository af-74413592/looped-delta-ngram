"""Direct-format-supervision ablation, with no added routing component.

Only the migrated M1 writer and EBAP rho learn. Recall/Answer are ordinary
multi-token text, predicted with the frozen LM's full vocabulary. Dataset
labels choose training targets only; inference accepts a question string.
Both arms have identical targets and full-token denominators. no_action_loss
omits the first target token CE only; all later tokens remain supervised.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from torch.nn import functional as F

from train_v4_e01 import (Runner, Pilot, configure_pooling, core_writer_hash,
                          pool_state_receipt, tensor_hash, dump, append)
from v5_curriculum_contract import (ARMS, NEUTRAL_INSTRUCTION, question_prompt,
                                     target_text, encode_target)

SCHEMA = 'v5_curriculum_training_v1'
WORLD_SCHEMA = 'v5_curriculum_world_v1'
CURRICULUM_SCHEMA = 'v5_curriculum_schedule_v1'
KINDS = ('memory', 'common', 'absent')


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode('utf-8')).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    """Read physical JSONL lines, preserving Unicode separators inside text."""
    with Path(path).open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_worlds(path, *, require_train=True):
    """Validate world isolation and labels without adding them to model input."""
    worlds, ids, group_splits = [], set(), {}
    for world in read_jsonl(path):
        if world.get('schema') != WORLD_SCHEMA:
            raise ValueError('unsupported world schema')
        for field in ('id', 'group_id', 'split', 'family', 'variant'):
            if not isinstance(world.get(field), str) or not world[field].strip():
                raise ValueError('world requires a nonempty ' + field)
        if world['id'] in ids:
            raise ValueError('duplicate world id')
        ids.add(world['id'])
        group = world['group_id']
        if group in group_splits and group_splits[group] != world['split']:
            raise ValueError('group crosses dataset splits')
        group_splits[group] = world['split']
        if type(world.get('difficulty')) is not int or not 0 <= world['difficulty'] <= 7:
            raise ValueError('difficulty must be an integer in 0..7')
        if (not isinstance(world.get('blocks'), list)
                or any(not isinstance(block, str) for block in world['blocks'])):
            raise ValueError('blocks must be a list of public source strings')
        if not isinstance(world.get('metadata'), dict):
            raise ValueError('metadata must be an object')
        if not isinstance(world.get('questions'), list) or not world['questions']:
            raise ValueError('world requires questions')
        qids = set()
        for question in world['questions']:
            for field in ('id', 'question', 'answer'):
                if not isinstance(question.get(field), str) or not question[field].strip():
                    raise ValueError('question requires a nonempty ' + field)
            if question['id'] in qids:
                raise ValueError('duplicate question id within a world')
            qids.add(question['id'])
            if question.get('kind') not in KINDS or type(question.get('needs_recall')) is not bool:
                raise ValueError('invalid question kind or needs_recall label')
            if (not isinstance(question.get('recall'), list)
                    or any(not isinstance(text, str) or not text.strip() for text in question['recall'])):
                raise ValueError('recall must be a list of nonempty support strings')
            target_text(question)  # Fail malformed targets before any model load.
        worlds.append(world)
    if not worlds or (require_train and not any(world['split'] == 'train' for world in worlds)):
        raise ValueError('dataset requires training worlds')
    return worlds, {'schema': WORLD_SCHEMA, 'dataset_sha256': file_sha(path),
        'worlds': len(worlds), 'groups': len(group_splits),
        'worlds_by_split': dict(Counter(world['split'] for world in worlds)),
        'questions_by_kind': dict(Counter(q['kind'] for w in worlds for q in w['questions'])),
        'train_world_ids': sorted(w['id'] for w in worlds if w['split'] == 'train'),
        'group_split_isolation': True, 'isolation_scope': 'supplied JSONL; other files require the dataset manifest audit'}


def normalize_curriculum(config):
    if config.get('schema') != CURRICULUM_SCHEMA or not config.get('stages'):
        raise ValueError('a versioned curriculum with stages is required')
    stages, previous, mixed_started = [], -1, False
    for index, incoming in enumerate(config['stages']):
        stage = copy.deepcopy(incoming)
        stage.setdefault('name', f'stage_{index}')
        stage.setdefault('questions_per_update', config.get('questions_per_update', 1))
        stage.setdefault('replay_fraction', .25)
        stage.setdefault('kind_weights', {'memory': 1.})
        if type(stage.get('updates')) is not int or stage['updates'] < 1:
            raise ValueError('each stage needs positive integer updates')
        difficulty = stage.get('max_difficulty')
        if type(difficulty) is not int or not 0 <= difficulty <= 7 or not previous <= difficulty <= previous+1:
            raise ValueError('curriculum must open difficulties gradually from zero to seven')
        if type(stage.get('warmup')) is not bool or (mixed_started and stage['warmup']):
            raise ValueError('warmup must be explicit and cannot resume after mixed training')
        if index == 0 and not stage['warmup']:
            raise ValueError('the curriculum must start with an explicit warmup phase')
        mixed_started |= not stage['warmup']
        if type(stage['questions_per_update']) is not int or stage['questions_per_update'] < 1:
            raise ValueError('questions_per_update must be positive')
        if not math.isfinite(stage['replay_fraction']) or not 0 <= stage['replay_fraction'] < 1:
            raise ValueError('replay_fraction must be in [0,1)')
        weights = stage['kind_weights']
        if (not isinstance(weights, dict) or set(weights)-set(KINDS) or not weights
                or any(not math.isfinite(v) or v <= 0 for v in weights.values())):
            raise ValueError('kind_weights must give positive weights to known kinds')
        stages.append(stage)
        previous = difficulty
    if previous != 7 or stages[-1]['warmup'] or set(stages[-1]['kind_weights']) != set(KINDS):
        raise ValueError('final stage must mix every difficulty with memory/common/absent questions')
    return {'schema': CURRICULUM_SCHEMA, 'stages': stages}


def make_schedule(worlds, curriculum, seed):
    """Precompute one arm-independent question stream, sampling with replacement."""
    curriculum = normalize_curriculum(curriculum)
    rng, entries = random.Random(seed), []
    train = sorted((w for w in worlds if w['split'] == 'train'), key=lambda w: w['id'])
    for stage_index, stage in enumerate(curriculum['stages']):
        pools = {}
        for kind in sorted(stage['kind_weights']):
            by_difficulty = defaultdict(list)
            for world in train:
                if world['difficulty'] <= stage['max_difficulty']:
                    by_difficulty[world['difficulty']].extend(
                        (world, question) for question in sorted(world['questions'], key=lambda q: q['id'])
                        if question['kind'] == kind)
            by_difficulty = {difficulty: values for difficulty, values in by_difficulty.items() if values}
            if not by_difficulty:
                raise ValueError('stage has no eligible ' + kind + ' questions')
            levels = sorted(by_difficulty)
            pools[kind] = by_difficulty, levels[-1], levels[:-1]
        kinds = sorted(pools)
        kind_weights = [stage['kind_weights'][kind] for kind in kinds]
        for _ in range(stage['updates']):
            selected = []
            for _ in range(stage['questions_per_update']):
                kind = rng.choices(kinds, kind_weights, k=1)[0]
                by_difficulty, newest, lower_levels = pools[kind]
                difficulty = (rng.choice(lower_levels) if lower_levels and rng.random() < stage['replay_fraction']
                              else newest)
                world, question = rng.choice(by_difficulty[difficulty])
                selected.append({'world_id': world['id'], 'question_id': question['id']})
            entries.append({'step': len(entries)+1, 'stage_index': stage_index,
                'stage': stage['name'], 'warmup': stage['warmup'], 'questions': selected})
    return {'schema': CURRICULUM_SCHEMA, 'seed': seed, 'curriculum': curriculum,
        'sampling': 'seeded with replacement; choose kind, then newest difficulty or uniform lower difficulty by replay_fraction, then uniform question within that difficulty; pools precomputed per stage',
        'updates': len(entries), 'question_exposures': sum(len(e['questions']) for e in entries),
        'entries': entries}


@dataclass
class QuestionLoss:
    loss_sum: torch.Tensor
    full_loss_sum: torch.Tensor
    target_tokens: int
    action_loss_sum: torch.Tensor
    action_tokens: int
    action_supervised: bool
    prompt_tokens: int
    prompt_read_hits: int
    format_diagnostics: dict


def state_fingerprint(state):
    containers = {key: repr(value) for key, value in vars(state).items()
                  if key not in ('delta', 'beta_values', 'cap_observations')}
    tensors = [('row.'+repr(key), value) for key, value in state.delta.items()]
    tensors += [('beta.'+stage+'.'+str(i), value) for stage, values in state.beta_values.items()
                for i, value in enumerate(values)]
    tensors += [('cap.'+str(i)+'.'+str(j), value) for i, pair in enumerate(
                getattr(state, 'cap_observations', [])) for j, value in enumerate(pair)]
    return canonical(containers), tensor_hash(tensors)


class CurriculumRunner(Runner):
    """General questions over isolated, token-bounded, public-fact worlds."""
    def __init__(self, *args, max_block_tokens=128, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.e1 or not 1 <= max_block_tokens <= 128:
            raise ValueError('curriculum requires V4 memory and source blocks of at most 128 tokens')
        self.max_block_tokens = max_block_tokens

    def source_blocks(self, world):
        blocks = []
        for text in world['blocks']:
            ids = self.pilot.ids(text)
            blocks.extend(ids[start:start+self.max_block_tokens]
                          for start in range(0, len(ids), self.max_block_tokens))
        return blocks

    def write_world(self, world):
        # write_blocks starts from a fresh owner-local empty state every time.
        return self.write_blocks(self.source_blocks(world))

    def prompt_text(self, question):
        return question_prompt(self.pilot.tokenizer, question)

    def target_encoding(self, question):
        prompt_text = self.prompt_text(question['question'])
        return encode_target(self.pilot.tokenizer, prompt_text, target_text(question),
                             eos_token_id=self.pilot.eos)

    def layout(self, question):
        encoded = self.target_encoding(question)
        return encoded['prompt_ids'], encoded['target_ids'], encoded['action_indices']

    def question_loss(self, state, question, *, action_supervised=True):
        encoded = self.target_encoding(question)
        prompt, target, action = encoded['prompt_ids'], encoded['target_ids'], encoded['action_indices']
        ids = prompt+target[:-1]
        hidden, _ = self.pilot.run_base(self.pilot.embeddings(ids), residual=self.native(state, ids))
        logits = self.pilot.logit(hidden[len(prompt)-1:])
        if len(logits) != len(target):
            raise RuntimeError('continuation prediction positions are misaligned')
        losses = F.cross_entropy(logits, torch.tensor(target, device=self.pilot.device), reduction='none')
        weights = torch.ones_like(losses)
        if not action_supervised:
            weights[action] = 0
        hits = sum(row['order'] > 0 for row in self.trace(state, prompt))
        diagnostic_values = losses.detach().tolist()
        diagnostics = {'first_token_id': encoded['first_token_id'],
            'first_token_text': encoded['first_token_text'], 'groups': {}}
        for name, indices in (('first_token', action), ('format_suffix', encoded['format_suffix_indices']),
                              ('recall_newline', encoded['recall_newline_indices'])):
            diagnostics['groups'][name] = {'tokens': len(indices),
                'loss_sum': sum(diagnostic_values[i] for i in indices),
                'supervised_tokens': sum(action_supervised or i not in action for i in indices)}
        marker_indices = sorted(set(action + encoded['format_suffix_indices'] + encoded['recall_newline_indices']))
        diagnostics['prefix_tokens'] = [{'index': i, 'id': target[i],
            'text': self.pilot.tokenizer.decode([target[i]], skip_special_tokens=False),
            'span': encoded['target_offsets'][i], 'ce_nats': diagnostic_values[i],
            'supervised': action_supervised or i not in action} for i in marker_indices]
        return QuestionLoss((losses*weights).sum(), losses.sum(), len(target), losses[action].sum(),
                            len(action), action_supervised, len(prompt), hits, diagnostics)

    @torch.no_grad()
    def generate_question(self, state, question, limit=256):
        if type(limit) is not int or limit < 1:
            raise ValueError('generation limit must be a positive integer')
        before = state_fingerprint(state)
        ids = self.pilot.ids(self.prompt_text(question))
        prompt_tokens = len(ids)
        hidden, cache = self.pilot.run_base(self.pilot.embeddings(ids), residual=self.native(state, ids))
        output, completed, first_token = [], False, None
        for _ in range(limit):
            token = int(self.pilot.logit(hidden[-1]).argmax())
            if first_token is None:
                first_token = token
            if token == self.pilot.eos:
                completed = True
                break
            output.append(token)
            ids.append(token)
            hidden, cache = self.pilot.run_base(self.pilot.embeddings([token]), cache,
                residual=self.native(state, ids, start=len(ids)-1))
        if state_fingerprint(state) != before:
            raise RuntimeError('decoding changed the historical memory state')
        return {'text': self.pilot.tokenizer.decode(output, skip_special_tokens=True),
            'tokens': output, 'completed': completed, 'prompt_tokens': prompt_tokens,
            'first_generated_token_id': first_token,
            'first_generated_token_text': self.pilot.tokenizer.decode([first_token], skip_special_tokens=False),
            'generated_tokens': len(output), 'read_trace': self.trace(state, ids),
            'memory_readonly': True, 'provided_action_prefix': '', 'vocabulary_mask': False}


def gradient_values(loss, parameters, *, retain_graph=False):
    if not bool(torch.isfinite(loss)):
        raise RuntimeError('nonfinite training loss')
    if not loss.requires_grad:
        return [None]*len(parameters), 0.
    gradients = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    squared = [g.detach().float().square().sum() for g in gradients if g is not None]
    norm = float(torch.stack(squared).sum().sqrt()) if squared else 0.
    if not math.isfinite(norm):
        raise RuntimeError('nonfinite writer gradient')
    return gradients, norm


def train_update(runner, optimizer, samples, *, arm, clip_norm=1., audit_action_gradient=False):
    """Rebuild each question's state; release its graph before the next one.

    All content tokens share one batch denominator. An explicitly scheduled
    marker audit adds one backward traversal without populating .grad; ordinary
    steps do only the objective traversal. Unmeasured marker gradients are
    null. Empty/no-hit examples remain in CE observations and the denominator.
    """
    if arm not in ARMS:
        raise ValueError('only format_supervised/no_action_loss are formal training arms')
    parameters = [p for p in runner.writer.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    tokens = sum(len(runner.layout(q)[1]) for _, q in samples)
    if not tokens:
        raise ValueError('an update requires supervised questions')
    rows, nonzero = [], False
    for world, question in samples:
        state = runner.write_world(world)
        loss = runner.question_loss(state, question, action_supervised=arm == 'format_supervised')
        action_norm = None
        if audit_action_gradient:
            _, action_norm = gradient_values(loss.action_loss_sum, parameters, retain_graph=True)
        gradients, norm = gradient_values(loss.loss_sum, parameters)
        if norm > 0:
            nonzero = True
            for parameter, gradient in zip(parameters, gradients):
                if gradient is not None:
                    value = gradient.detach()/tokens
                    parameter.grad = value.clone() if parameter.grad is None else parameter.grad+value
        rows.append({'world_id': world['id'], 'question_id': question['id'],
            'kind': question['kind'], 'family': world['family'],
            'difficulty': world['difficulty'], 'target_recall': question['needs_recall'],
            'target_tokens': loss.target_tokens, 'optimization_loss_sum': float(loss.loss_sum.detach()),
            'full_token_loss_sum': float(loss.full_loss_sum.detach()),
            'action_tokens': loss.action_tokens, 'action_loss_sum': float(loss.action_loss_sum.detach()),
            'format_diagnostics': loss.format_diagnostics,
            'optimized_action_tokens': loss.action_tokens if loss.action_supervised else 0,
            'action_potential_writer_gradient_norm': action_norm, 'writer_gradient_norm': norm,
            'writer_gradient_nonzero': norm > 0,
            'action_gradient_audited': audit_action_gradient,
            'action_path_nonzero': None if action_norm is None else action_norm > 0,
            'optimized_action_gradient_nonzero': None if action_norm is None else loss.action_supervised and action_norm > 0,
            'loss_has_graph': loss.loss_sum.requires_grad, 'prompt_read_hits': loss.prompt_read_hits,
            'empty_memory': not bool(state.delta)})
        del gradients, loss, state
    backbone = getattr(runner.pilot, 'base', None)
    if backbone is not None and any(p.grad is not None for p in backbone.parameters()):
        raise RuntimeError('frozen backbone received gradients')
    if sum(row['target_tokens'] for row in rows) != tokens:
        raise RuntimeError('the common full-target denominator changed during the update')
    total_norm = float(torch.nn.utils.clip_grad_norm_(parameters, clip_norm)) if nonzero else 0.
    if not math.isfinite(total_norm):
        raise RuntimeError('nonfinite accumulated gradient')
    # Exact cancellation is also a no-op; do not apply AdamW decay/momentum.
    applied = nonzero and total_norm > 0
    if applied:
        optimizer.step()
    format_ce = {}
    for name in ('first_token', 'format_suffix', 'recall_newline'):
        groups = [r['format_diagnostics']['groups'][name] for r in rows]
        count, total = sum(g['tokens'] for g in groups), sum(g['loss_sum'] for g in groups)
        format_ce[name] = {'tokens': count, 'loss_sum': total,
            'ce_nats_per_token': total/count if count else None,
            'supervised_tokens': sum(g['supervised_tokens'] for g in groups)}
    return {'target_tokens': tokens, 'format_ce': format_ce,
        'optimization_loss_sum': sum(r['optimization_loss_sum'] for r in rows),
        'full_token_loss_sum': sum(r['full_token_loss_sum'] for r in rows),
        'optimization_nats_per_target_token': sum(r['optimization_loss_sum'] for r in rows)/tokens,
        'full_ce_nats_per_token': sum(r['full_token_loss_sum'] for r in rows)/tokens,
        'question_exposures': len(rows), 'optimizer_step_applied': applied,
        'skipped_no_gradient': not applied, 'writer_gradient_norm_before_clip': total_norm,
        'no_gradient_questions': sum(not r['writer_gradient_nonzero'] for r in rows),
        'action_gradient_questions': sum(r['optimized_action_gradient_nonzero'] is True for r in rows),
        'action_path_questions': sum(r['action_path_nonzero'] is True for r in rows),
        'action_gradient_audited_questions': sum(r['action_gradient_audited'] for r in rows), 'questions': rows}


def rng_state():
    return {'python': random.getstate(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def restore_rng(state):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA RNG device count differs on resume')
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


def save_checkpoint(path, runner, optimizer, *, contract, cursor, ledger):
    value = {'schema': SCHEMA, 'method_contract': copy.deepcopy(contract),
        'curriculum_cursor': cursor, 'step': cursor, 'ledger': copy.deepcopy(ledger),
        'writer': runner.writer.state_dict(), 'optimizer': optimizer.state_dict(),
        'rng': rng_state(), 'gate': None,
        'action_policy': 'ordinary full-vocabulary autoregressive format generation'}
    temporary = Path(path).with_suffix('.pt.tmp')
    torch.save(value, temporary)
    temporary.replace(path)
    return value


def restore_checkpoint(path, runner, optimizer, contract):
    saved = torch.load(path, map_location=runner.pilot.device, weights_only=False)
    if saved.get('schema') != SCHEMA or saved.get('method_contract') != contract or saved.get('gate') is not None:
        raise ValueError('resume architecture, inputs, curriculum or method contract differs')
    cursor = saved['curriculum_cursor']
    if cursor != saved['step'] or cursor != saved['ledger']['attempted_updates']:
        raise ValueError('resume cursor and update ledger differ')
    runner.writer.load_state_dict(saved['writer'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    restore_rng(saved['rng'])
    return cursor, copy.deepcopy(saved['ledger'])


def build_runner(config):
    """Shared reconstruction API for train/eval; returns runner and pool contract."""
    from looped_delta_ngram.memory.v4 import V4Memory, KeyFrequency, TokenNormalizer
    pilot = Pilot(config['model'], config['device'], 'recompose', config['seed'],
                  config['writer_bundle'], score_mode='cosine', temperature=.2, gate_policy='question_only')
    pilot.requires_grad_(False).eval()
    pilot.no_recall = pilot.no_d2 = pilot.no_d3 = True
    normalizer = TokenNormalizer(pilot.tokenizer)
    frequencies = KeyFrequency.load(config['frequencies'], normalizer)
    memory = V4Memory.from_m1(pilot.mem.W1, normalizer, c_max=config['c_max'],
        epsilon=config['epsilon'], frequencies=frequencies, idf_enabled=True).to(pilot.device)
    memory.W1.requires_grad_(True)
    pool_contract = configure_pooling(pilot, memory, kind='excess-learned',
        calibration=Path(config['pool_calibration']), model_path=config['model'])
    runner = CurriculumRunner(pilot, memory, cache_sources=config.get('cache_sources', 256),
                              pooling='excess-learned', max_block_tokens=128)
    return runner, pool_contract


def validation_event(schedule, cursor, every):
    """Stage-end observations; only full-plan final-stage intervals select."""
    if not 1 <= cursor <= len(schedule['entries']) or every < 1:
        raise ValueError('invalid validation cursor or interval')
    index = schedule['entries'][cursor-1]['stage_index']
    final = index == len(schedule['curriculum']['stages'])-1
    end = cursor == len(schedule['entries']) or schedule['entries'][cursor]['stage_index'] != index
    final_start = sum(stage['updates'] for stage in schedule['curriculum']['stages'][:-1])
    candidate = final and ((cursor-final_start) % every == 0 or end)
    return {'due': end or candidate, 'eligible': candidate,
            'max_difficulty': None if final else schedule['curriculum']['stages'][index]['max_difficulty']}


def verify_selection_resume(run, selection, contract):
    if selection is None:
        if (Path(run)/'best.pt').exists():
            raise ValueError('unexpected best checkpoint before any selection history')
        return
    for entry in selection['history']:
        path = Path(run)/entry['summary_file']
        result = json.loads(path.read_text(encoding='utf-8'))
        if (file_sha(path) != entry['summary_sha256']
                or result['plan_sha256'] != contract['validation']['plan_sha256']
                or file_sha(path.parent/result['outputs_file']) != result['outputs_sha256']):
            raise ValueError('saved validation evidence changed on resume')
    if selection['best_step'] is not None:
        selected = torch.load(Path(run)/'best.pt', map_location='cpu', weights_only=False)
        if (selected['method_contract'] != contract or selected['step'] != selection['best_step']
                or tensor_hash(selected['writer'].items()) != selection['best_writer_sha256']):
            raise ValueError('best checkpoint differs from the resumed validation selection')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--curriculum', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--model')
    parser.add_argument('--writer-bundle')
    parser.add_argument('--frequencies', type=Path)
    parser.add_argument('--pool-calibration', type=Path)
    parser.add_argument('--c-max', type=float)
    parser.add_argument('--epsilon', type=float)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--cache-sources', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=.01)
    parser.add_argument('--checkpoint-every', type=int, default=250)
    parser.add_argument('--validation-dataset', type=Path)
    parser.add_argument('--validation-plan', type=Path)
    parser.add_argument('--val-every', type=int, default=1024)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--stop-after-updates', type=int,
                        help='operational stop at this absolute cursor; does not change the saved method or schedule')
    args = parser.parse_args()
    if args.checkpoint_every < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('checkpoint interval and learning rate must be positive')
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error('weight decay must be finite and nonnegative')
    if args.val_every < 1 or args.max_new_tokens < 2:
        parser.error('validation interval must be positive and generation must include content and EOS')
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        parser.error('stop-after-updates must be a positive absolute update cursor')
    worlds, data_manifest = load_worlds(args.dataset)
    schedule = make_schedule(worlds, json.loads(args.curriculum.read_text(encoding='utf-8')), args.seed)
    schedule_sha = canonical(schedule)
    from eval_v5_curriculum import (VAL_COUNTS, build_validation_plan, verify_plan,
                                    preflight_targets, evaluate_plan, update_selection)
    validation_path = args.validation_dataset or args.dataset
    val_worlds = worlds if validation_path.resolve() == args.dataset.resolve() else load_worlds(validation_path, require_train=False)[0]
    validation_sha = file_sha(validation_path)
    val_plan = (json.loads(args.validation_plan.read_text(encoding='utf-8')) if args.validation_plan
                else build_validation_plan(val_worlds, dataset_sha256=validation_sha, seed=args.seed))
    verify_plan(val_plan, val_worlds, dataset_sha256=validation_sha, split='val')
    if val_plan['counts'] != VAL_COUNTS:
        raise ValueError('formal training requires the fixed validation counts')
    if not args.resume and args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError('refusing to replace a nonempty output directory')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        if args.resume:
            parser.error('prepare-only cannot resume a training run')
        dump(args.out/'data_manifest.json', data_manifest)
        dump(args.out/'schedule.json', schedule)
        dump(args.out/'val_plan.json', val_plan)
        dump(args.out/'summary.json', {'status': 'prepared', 'schedule_sha256': schedule_sha,
            'validation_plan_sha256': val_plan['plan_sha256'], 'target_token_preflight': 'pending model tokenizer',
            'updates': schedule['updates'], 'question_exposures': schedule['question_exposures']})
        return
    if not all((args.model, args.writer_bundle, args.frequencies, args.pool_calibration,
                args.c_max, args.epsilon)):
        parser.error('training requires model, writer bundle, frequencies, pool calibration and both fixed caps')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    config = {key: str(value.resolve()) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key != 'stop_after_updates'}
    runner, pool_contract = build_runner(config)
    try:
        target_preflight = preflight_targets(runner, val_worlds, val_plan, max_new_tokens=args.max_new_tokens)
        if not args.resume:
            dump(args.out/'config.json', config)
        parameters = [p for p in runner.writer.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
        contract = {'schema': SCHEMA, 'arm': args.arm, 'dataset_sha256': data_manifest['dataset_sha256'],
            'config_sha256': file_sha(args.out/'config.json'),
            'schedule_sha256': schedule_sha, 'initial_writer_sha256': tensor_hash(runner.writer.state_dict().items()),
            'initial_core_writer_sha256': core_writer_hash(runner.writer), 'pooling': pool_contract,
            'frequencies_sha256': file_sha(args.frequencies), 'instruction': NEUTRAL_INSTRUCTION,
            'c_max': args.c_max, 'epsilon': args.epsilon, 'max_block_tokens': 128,
            'source_blocks': 'supplied public sentence blocks in original order; split exact token IDs only when longer than 128; no question/label writes',
            'lr': args.lr, 'weight_decay': args.weight_decay, 'trainable': 'W1 and EBAP rho only',
            'checkpoint_every': args.checkpoint_every,
            'action_gradient_audit': 'first effective update per stage and every checkpoint interval; other gradients null',
            'action_policy': 'unmasked full-vocabulary autoregressive text; no added head or prefix',
            'supervision': 'same complete mixed targets; no_action_loss zeros only the first target token CE; common full-token denominator',
            'action_span': 'exactly first target token; checked to contain no answer content; all marker suffix, separators, content and EOS supervised',
            'ablation_interpretation': 'learn Recall versus Answer choice versus the frozen model default first token (expected Recall); continuation format supervised in both arms',
            'validation': {'plan_sha256': val_plan['plan_sha256'], 'dataset_sha256': validation_sha,
                'counts': val_plan['counts'], 'max_new_tokens': args.max_new_tokens, 'every': args.val_every,
                'metric': 'equal-weight stratum macro: HotpotQA official EM, strict free-generation answer accuracy elsewhere',
                'candidates': 'final stage relative interval and final update; full fixed plan; strict improvement; earlier ties'},
            'sources': {name: file_sha(ROOT/name) for name in (
                'scripts/train_v5_curriculum.py', 'scripts/eval_v5_curriculum.py', 'scripts/v5_curriculum_contract.py', 'scripts/train_v4_e01.py',
                'scripts/calibrate_v4_excess_attention.py', 'scripts/tiny_native_binding_probe.py',
                'src/looped_delta_ngram/model/pilot.py', 'src/looped_delta_ngram/memory/writers.py',
                'src/looped_delta_ngram/memory/state.py', 'src/looped_delta_ngram/memory/v4.py',
                'src/looped_delta_ngram/memory/excess_attention.py')}}
        cursor = 0
        ledger = {'attempted_updates': 0, 'optimizer_steps': 0, 'skipped_no_gradient_updates': 0,
                  'question_exposures': 0, 'target_tokens': 0, 'no_gradient_questions': 0,
                  'action_gradient_questions': 0, 'action_path_questions': 0, 'action_gradient_audited_questions': 0,
                  'audited_stages': [], 'selection': None, 'training_seconds': 0.,
                  'no_gradient_by_kind': {}, 'no_gradient_by_difficulty': {}}
        if args.resume:
            cursor, ledger = restore_checkpoint(args.resume, runner, optimizer, contract)
            saved_schedule = json.loads((args.out/'schedule.json').read_text(encoding='utf-8'))
            if saved_schedule != schedule or cursor > len(schedule['entries']):
                raise ValueError('resume schedule or cursor differs')
            log = args.out/'train.jsonl'
            history = list(read_jsonl(log)) if log.exists() else []
            if [row['step'] for row in history] != list(range(1, cursor+1)):
                raise ValueError('resume log differs from checkpoint cursor; unsafe rewind rejected')
            if json.loads((args.out/'val_plan.json').read_text(encoding='utf-8')) != val_plan:
                raise ValueError('resume validation plan differs')
            verify_selection_resume(args.out, ledger['selection'], contract)
            pool_state_receipt(runner.writer, pool_contract)
            dump(args.out/'resume_invocation.json', config)
        else:
            dump(args.out/'method_contract.json', contract)
            dump(args.out/'data_manifest.json', data_manifest)
            dump(args.out/'schedule.json', schedule)
            dump(args.out/'val_plan.json', val_plan)
            dump(args.out/'target_length_preflight.json', target_preflight)
            save_checkpoint(args.out/'initial.pt', runner, optimizer, contract=contract, cursor=0, ledger=ledger)
        if args.stop_after_updates is not None and args.stop_after_updates <= cursor:
            raise ValueError('stop-after-updates must be later than the restored cursor')
        indexed = {w['id']: w for w in worlds}
        questions = {(w['id'], q['id']): q for w in worlds for q in w['questions']}
        stop = {'requested': False}
        def request_stop(*_):
            stop['requested'] = True
        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        started = time.monotonic()
        prior_seconds = ledger['training_seconds']
        backbone_versions = {name: p._version for name, p in runner.pilot.base.named_parameters()}
        for entry in schedule['entries'][cursor:]:
            samples = [(indexed[q['world_id']], questions[(q['world_id'], q['question_id'])]) for q in entry['questions']]
            audit_action = entry['stage_index'] not in ledger['audited_stages'] or (cursor+1) % args.checkpoint_every == 0
            row = train_update(runner, optimizer, samples, arm=args.arm, audit_action_gradient=audit_action)
            cursor += 1
            ledger['attempted_updates'] = cursor
            ledger['optimizer_steps'] += int(row['optimizer_step_applied'])
            ledger['skipped_no_gradient_updates'] += int(row['skipped_no_gradient'])
            for key in ('question_exposures', 'target_tokens', 'no_gradient_questions', 'action_gradient_questions',
                        'action_path_questions', 'action_gradient_audited_questions'):
                ledger[key] += row[key]
            if row['optimizer_step_applied'] and audit_action and entry['stage_index'] not in ledger['audited_stages']:
                ledger['audited_stages'].append(entry['stage_index'])
            for question in row['questions']:
                if not question['writer_gradient_nonzero']:
                    for field in ('kind', 'difficulty'):
                        key, value = 'no_gradient_by_'+field, str(question[field])
                        ledger[key][value] = ledger[key].get(value, 0)+1
            row.update(step=cursor, stage=entry['stage'], warmup=entry['warmup'],
                       elapsed_seconds=prior_seconds+time.monotonic()-started, pool_state=pool_state_receipt(runner.writer, pool_contract))
            append(args.out/'train.jsonl', row)
            event = validation_event(schedule, cursor, args.val_every)
            if event['due']:
                directory = args.out/'validation'/f'step_{cursor:06d}'
                validation = evaluate_plan(runner, val_worlds, val_plan, directory, dataset_sha256=validation_sha,
                    max_new_tokens=args.max_new_tokens, max_difficulty=event['max_difficulty'],
                    runtime={'step': cursor, 'stage': entry['stage'], 'selection_candidate': event['eligible'],
                             'config_sha256': contract['config_sha256']})
                ledger['selection'], improved = update_selection(ledger['selection'], validation, step=cursor,
                    eligible=event['eligible'], relative_summary=(directory/'summary.json').relative_to(args.out).as_posix(),
                    summary_sha256=file_sha(directory/'summary.json'))
                dump(args.out/'selection.json', ledger['selection'])
                if improved:
                    ledger['training_seconds'] = prior_seconds+time.monotonic()-started
                    save_checkpoint(args.out/'best.pt', runner, optimizer, contract=contract, cursor=cursor, ledger=ledger)
                print(json.dumps({'event': 'validation', 'step': cursor, 'selection_candidate': event['eligible'],
                    'macro_strict_accuracy': validation['macro_strict_accuracy'],
                    'macro_selection_accuracy': validation['macro_selection_accuracy'],
                    'best_step': ledger['selection']['best_step'], 'best_score': ledger['selection']['best_score']}), flush=True)
            ledger['training_seconds'] = prior_seconds+time.monotonic()-started
            if args.stop_after_updates is not None and cursor >= args.stop_after_updates:
                stop['requested'] = True
            if cursor % args.checkpoint_every == 0 or event['due'] or stop['requested'] or cursor == schedule['updates']:
                save_checkpoint(args.out/f'step_{cursor:06d}.pt', runner, optimizer,
                                contract=contract, cursor=cursor, ledger=ledger)
                dump(args.out/'latest.json', {'checkpoint': f'step_{cursor:06d}.pt', 'cursor': cursor, 'ledger': ledger})
            print(json.dumps({k: row[k] for k in ('step', 'stage', 'full_ce_nats_per_token', 'optimization_nats_per_target_token',
                  'target_tokens', 'optimizer_step_applied', 'no_gradient_questions')}), flush=True)
            if stop['requested']:
                break
        if backbone_versions != {name: p._version for name, p in runner.pilot.base.named_parameters()}:
            raise RuntimeError('frozen backbone parameters changed')
        save_checkpoint(args.out/'final.pt', runner, optimizer, contract=contract, cursor=cursor, ledger=ledger)
        dump(args.out/'summary.json', {'schema': SCHEMA, 'status': 'complete' if cursor == schedule['updates'] else 'interrupted',
            'arm': args.arm, 'ledger': ledger, 'schedule_sha256': schedule_sha,
            'writer_sha256': tensor_hash(runner.writer.state_dict().items()),
            'pool_state': pool_state_receipt(runner.writer, pool_contract), 'backbone_unchanged': True,
            'evaluation_checkpoint': 'best.pt' if ledger['selection'] and ledger['selection']['best_step'] is not None else None,
            'validation_selection': ledger['selection'],
            'elapsed_seconds': ledger['training_seconds']})
    finally:
        runner.close()


if __name__ == '__main__':
    main()
