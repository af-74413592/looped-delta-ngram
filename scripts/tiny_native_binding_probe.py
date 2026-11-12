"""Bounded M1 -> W1-only synthetic fact binding experiment, native reads only.

No semantic index, associative retrieval, question writes or assistant writes.
All source evidence leaves the QA context; only D1 memory crosses that boundary.
The supplied assistant prefix is Recall:\n; factual prefixes are a separately
labelled diagnostic and never enter the main free-generation score.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import torch
from torch.nn import functional as F
from looped_delta_ngram.model import Pilot

SCHEMA = 'tiny_native_binding_probe_v1'
COLORS = ('red', 'blue', 'green', 'yellow')
# Both pools contain four one-token and four two-token names under the actual
# Qwen3 tokenizer. Tokenization is recorded rather than silently inferred.
SEEN_NAMES = ('Nora', 'Mira', 'Lena', 'Tara', 'Mary', 'John', 'Bob', 'James')
NEW_NAMES = ('Vera', 'Dora', 'Nina', 'Clara', 'Alice', 'Emma', 'David', 'Sarah')
SEEN_TEMPLATES = ('{name} has a {color} key.', '{name} owns a {color} key.')
NEW_TEMPLATES = ('{name} carries a {color} key.', '{name} keeps a {color} key.')
INSTRUCTION = ('Use the stored facts to answer the question. Under Recall, reproduce '
               'the relevant fact as one sentence. Then write Answer: followed by '
               'one color word on the final line. Do not add other text.\nQuestion: ')
COLOR_RE = re.compile(r'\b(red|blue|green|yellow)\b', re.I)


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def append(path, value):
    with Path(path).open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + '\n')


def tensor_hash(items):
    h = hashlib.sha256()
    for name, value in sorted(items):
        v = value.detach().cpu().contiguous()
        h.update(json.dumps([name, str(v.dtype), list(v.shape)]).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def world_map(sample, rotate=0):
    return tuple(sorted((name, COLORS[(COLORS.index(color)+rotate) % len(COLORS)])
                        for name, color in sample['bindings']))


def materialize(sample, rotate=0):
    pairs = [(name, COLORS[(COLORS.index(color)+rotate) % len(COLORS)])
             for name, color in sample['bindings']]
    facts = [sample['template'].format(name=name, color=color) for name, color in pairs]
    return facts, dict(pairs)


def make_data(seed=17, train_worlds=32, eval_worlds=8):
    if train_worlds < 8 or eval_worlds < 1:
        raise ValueError('need >=8 training worlds and >=1 evaluation world')
    rng = random.Random(seed)
    blocked = set()

    def create(split, count, names, templates):
        rows = []
        attempts = 0
        while len(rows) < count:
            attempts += 1
            if attempts > count*1000:
                raise RuntimeError('could not sample distinct worlds')
            i = len(rows)
            chosen = rng.sample(list(names), 4)
            colors = list(COLORS)
            rng.shuffle(colors)
            sample = {'id': f'{split}_{i:04d}', 'split': split,
                      'bindings': list(zip(chosen, colors)), 'template': templates[i % len(templates)]}
            # Reject both directions of the counterfactual pair, even across templates.
            keys = {world_map(sample, r) for r in (0, 1)}
            if keys & blocked:
                continue
            blocked.update(keys)
            # The first query's correct value is balanced across worlds, with
            # entity identities determined by the independently shuffled map.
            q1 = next(name for name, color in sample['bindings'] if color == COLORS[i % 4])
            q2 = next(name for name, color in sample['bindings'] if color == COLORS[(i+2) % 4])
            sample['questions'] = [q1, q2]
            rows.append(sample)
        return rows

    train = create('train', train_worlds, SEEN_NAMES, SEEN_TEMPLATES)
    splits = {'train_fit': [dict(x, split='train_fit') for x in train[:eval_worlds]],
              'new_world': create('new_world', eval_worlds, SEEN_NAMES, SEEN_TEMPLATES),
              'new_names': create('new_names', eval_worlds, NEW_NAMES, SEEN_TEMPLATES),
              'new_templates': create('new_templates', eval_worlds, SEEN_NAMES, NEW_TEMPLATES),
              'new_names_templates': create('new_names_templates', eval_worlds, NEW_NAMES, NEW_TEMPLATES)}
    return {'schema': SCHEMA, 'seed': seed, 'train': train, 'evaluation': splits,
            'seen_names': SEEN_NAMES, 'new_names': NEW_NAMES,
            'seen_source_templates': SEEN_TEMPLATES, 'heldout_source_templates': NEW_TEMPLATES,
            'question_template': "What color is {name}'s key?",
            'question_template_held_out': False,
            'training_variants': [0, 1], 'eval_queries_per_world': 1,
            'mismatch': 'same names/order/template; every color cyclically rotated by one',
            'world_exclusion': 'all normal/rotated maps disjoint across train and test cells'}


def score(text, completed, name, expected, fact):
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    answers = [line for line in lines if line.startswith('Answer:')]
    valid = len(answers) == 1 and bool(lines) and lines[-1] == answers[0]
    answer = answers[0].split(':', 1)[1].strip() if len(answers) == 1 else ''
    answer_words = COLOR_RE.findall(answer)
    body = text.split('Recall:', 1)[-1].split('Answer:', 1)[0].strip()
    fact_colors = {x.lower() for x in COLOR_RE.findall(body)}
    singleton = fact_colors == {expected}
    has_entity = re.search(r'\b' + re.escape(name) + r'\b', body) is not None
    # Require an actual subject-property relation, not merely a name and a
    # color somewhere in a paragraph about a different person.
    bound = re.fullmatch(re.escape(name) + r'\s+(?:has|owns|carries|keeps)\s+a\s+'
                         + re.escape(expected) + r'\s+key\.?', body, re.I) is not None
    # Relaxed metrics still require an unambiguous singleton color; listing all
    # four possible answers does not earn credit.
    return {'completed': bool(completed), 'format_valid': bool(valid),
            'answer_exact': bool(completed and valid and answer.lower() == expected),
            'answer_color': bool(valid and {x.lower() for x in answer_words} == {expected}),
            'fact_binding': bool(completed and bound),
            'fact_binding_relaxed': bool(bound),
            'entity_and_single_color': bool(has_entity and singleton),
            'fact_exact': bool(completed and body == fact),
            'answer_text': answer, 'recall_text': body}


class NativeRunner:
    def __init__(self, pilot):
        self.pilot = pilot
        self.sources = {}
        self.source_encoder_tokens = 0

    def empty(self):
        return self.pilot.mem.empty('content_only')

    def encode_source(self, fact):
        if fact not in self.sources:
            ids = self.pilot.ids(fact)
            with torch.no_grad():
                emb = self.pilot.embeddings(ids)
                hidden, _ = self.pilot.run_base(emb)
            self.sources[fact] = (ids, hidden.detach(), emb.detach())
            self.source_encoder_tokens += len(ids)
        return self.sources[fact]

    def write(self, facts):
        state = self.empty()
        for fact in facts:
            ids, hidden, emb = self.encode_source(fact)
            # block_features includes the trainable W1 pool scorer: never cache it.
            state = self.pilot.mem.write(state, 'D1', ids, hidden, emb)
        assert state.commits['D1'] == len(facts)
        assert state.commits['D2'] == state.commits['D3'] == 0
        return state

    def prompt_text(self, name, *, supplied='Recall:\n', full_text=None):
        question = f"What color is {name}'s key?"
        user = INSTRUCTION + question
        if full_text is not None:
            user = 'Stored facts:\n' + '\n'.join(full_text) + '\n\n' + user
        return self.pilot.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': user}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False) + supplied

    def target_ids(self, name, fact, color):
        prompt_text = self.prompt_text(name)
        prompt = self.pilot.ids(prompt_text)
        full = self.pilot.ids(prompt_text + fact + '\nAnswer: ' + color)
        if full[:len(prompt)] != prompt:
            raise RuntimeError('target tokenization rewrites the supplied prefix')
        return prompt, full[len(prompt):] + [self.pilot.eos]

    def loss(self, state, name, fact, color):
        prompt, target = self.target_ids(name, fact, color)
        ids = prompt + target[:-1]
        residual = self.pilot.native(state, ids)
        hidden, _ = self.pilot.run_base(self.pilot.embeddings(ids), residual=residual)
        logits = self.pilot.logit(hidden[len(prompt)-1:])
        assert logits.shape[0] == len(target)
        losses = F.cross_entropy(logits, torch.tensor(target, device=self.pilot.device), reduction='none')
        return losses.mean(), len(target)

    @torch.no_grad()
    def generate(self, state, name, limit, *, supplied='Recall:\n', full_text=None):
        ids = self.pilot.ids(self.prompt_text(name, supplied=supplied, full_text=full_text))
        prompt_length = len(ids)
        hidden, cache = self.pilot.run_base(self.pilot.embeddings(ids), residual=self.pilot.native(state, ids))
        output = []
        completed = False
        for _ in range(limit):
            token = int(self.pilot.logit(hidden[-1]).argmax())
            if token == self.pilot.eos:
                completed = True
                break
            output.append(token)
            ids.append(token)
            hidden, cache = self.pilot.run_base(self.pilot.embeddings([token]), cache,
                                               residual=self.pilot.native(state, ids, start=len(ids)-1))
        return {'text': supplied + self.pilot.tokenizer.decode(output, skip_special_tokens=True),
                'completed': completed, 'tokens': output, 'prompt_tokens': prompt_length,
                'generated_tokens': len(output)}


BOOL_METRICS = ('completed', 'format_valid', 'answer_exact', 'answer_color',
                'fact_binding', 'fact_binding_relaxed', 'fact_exact', 'entity_and_single_color')


@torch.no_grad()
def evaluate(runner, data, out, label, limit, diagnostic_worlds):
    records, groups, pairs = [], defaultdict(list), defaultdict(dict)
    for split, samples in data['evaluation'].items():
        for index, sample in enumerate(samples):
            name = sample['questions'][0]
            facts0, values0 = materialize(sample, 0)
            facts1, values1 = materialize(sample, 1)
            source = {0: facts0, 1: facts1}
            values = {0: values0, 1: values1}
            states = {r: runner.write(source[r]).detach() for r in (0, 1)}
            fact_index = next(i for i, (entity, _) in enumerate(sample['bindings']) if entity == name)
            for condition, state, reference in [('matched', states[0], 0), ('mismatched', states[1], 1),
                                                 ('empty', runner.empty(), 0)]:
                generated = runner.generate(state, name, limit)
                original_score = score(generated['text'], generated['completed'], name, values0[name], facts0[fact_index])
                memory_score = score(generated['text'], generated['completed'], name,
                                     values[reference][name], source[reference][fact_index])
                record = {'checkpoint': label, 'split': split, 'id': sample['id'], 'condition': condition,
                          'name': name, 'name_tokens': runner.pilot.ids(name),
                          'original_target': values0[name], 'memory_target': values[reference][name],
                          **generated, 'original_score': original_score, 'memory_score': memory_score}
                records.append(record)
                append(out / f'{label}_outputs.jsonl', record)
                groups[f'{split}/{condition}'].append(record)
                if condition in ('matched', 'mismatched'):
                    pairs[(split, sample['id'])][condition] = memory_score
            if index < diagnostic_worlds:
                # Gold factual prefix is allowed ONLY in this labelled diagnostic.
                for condition, state, r in [('given_prefix_matched', states[0], 0),
                                             ('given_prefix_mismatched', states[1], 1),
                                             ('given_prefix_empty', runner.empty(), 0)]:
                    fact = facts0[fact_index]
                    prefix = 'Recall:\n' + fact[:fact.index(values0[name])].rstrip()
                    generated = runner.generate(state, name, limit, supplied=prefix)
                    record = {'checkpoint': label, 'split': split, 'id': sample['id'], 'condition': condition,
                              'name': name, 'original_target': values0[name], 'memory_target': values[r][name],
                              **generated,
                              'original_score': score(generated['text'], generated['completed'], name, values0[name], fact),
                              'memory_score': score(generated['text'], generated['completed'], name, values[r][name], source[r][fact_index])}
                    records.append(record)
                    append(out / f'{label}_outputs.jsonl', record)
                    groups[f'{split}/{condition}'].append(record)
                # Frozen-backbone text oracle is explicitly outside main results.
                generated = runner.generate(runner.empty(), name, limit, full_text=facts0)
                s = score(generated['text'], generated['completed'], name, values0[name], facts0[fact_index])
                record = {'checkpoint': label, 'split': split, 'id': sample['id'], 'condition': 'full_text_oracle',
                          'name': name, 'original_target': values0[name], 'memory_target': values0[name],
                          **generated, 'original_score': s, 'memory_score': s}
                records.append(record)
                append(out / f'{label}_outputs.jsonl', record)
                groups[f'{split}/full_text_oracle'].append(record)
        print(json.dumps({'event': 'evaluated_split', 'checkpoint': label, 'split': split,
                          'worlds': len(samples)}), flush=True)
    summary = {}
    for key, rows in groups.items():
        summary[key] = {'n': len(rows), 'original_target': {}, 'memory_target': {}}
        for field, metric_key in [('original_score', 'original_target'), ('memory_score', 'memory_target')]:
            summary[key][metric_key] = {m: sum(r[field][m] for r in rows)/len(rows) for m in BOOL_METRICS}
    pair_summary = {}
    for split in data['evaluation']:
        entries = [p for (s, _), p in pairs.items() if s == split]
        pair_summary[split] = {'n': len(entries), **{
            m + '_both_correct': sum(p['matched'][m] and p['mismatched'][m] for p in entries)/len(entries)
            for m in ('answer_exact', 'answer_color', 'fact_binding', 'fact_binding_relaxed')}}
    empty_outputs = {f"{r['split']}/{r['id']}": {'tokens': r['tokens'], 'completed': r['completed']}
                     for r in records if r['condition'] == 'empty'}
    length_groups = defaultdict(list)
    for r in records:
        if 'name_tokens' in r:
            length_groups[f"{r['split']}/{r['condition']}/{len(r['name_tokens'])}_name_tokens"].append(r)
    length_summary = {key: {'n': len(rows), 'original_target': {
        m: sum(r['original_score'][m] for r in rows)/len(rows) for m in BOOL_METRICS},
        'memory_target': {m: sum(r['memory_score'][m] for r in rows)/len(rows) for m in BOOL_METRICS}}
        for key, rows in length_groups.items()}
    result = {'metrics': summary, 'counterfactual_pairs': pair_summary,
              'by_name_token_length': length_summary,
              'empty_output_sha256': hashlib.sha256(json.dumps(empty_outputs, sort_keys=True).encode()).hexdigest(),
              'note': 'Mismatch original-target scores measure degradation; memory-target scores and pairs measure tracking changed facts.'}
    dump(out / f'{label}_summary.json', result)
    return result


def tokenization_audit(runner, data):
    names = {n: {'standalone': runner.pilot.ids(n), 'after_newline': runner.pilot.ids('\n'+n)}
             for n in SEEN_NAMES + NEW_NAMES}
    examples = []
    for split, samples in data['evaluation'].items():
        sample = samples[0]
        facts, values = materialize(sample)
        name = sample['questions'][0]
        fact = next(f for f in facts if f.startswith(name+' '))
        prompt, target = runner.target_ids(name, fact, values[name])
        examples.append({'split': split, 'name': name, 'fact': fact, 'fact_ids': runner.pilot.ids(fact),
                         'prompt_ids': prompt, 'continuation_ids_including_eos': target})
    return {'names': names, 'examples': examples, 'eos_id': runner.pilot.eos,
            'prefix': 'Recall:\n', 'question_template_is_fixed': True}


def self_test():
    data = make_data()
    train_maps = {world_map(x, r) for x in data['train'] for r in (0, 1)}
    assert set(SEEN_NAMES).isdisjoint(NEW_NAMES)
    for split, samples in data['evaluation'].items():
        for sample in samples:
            a, av = materialize(sample)
            b, bv = materialize(sample, 1)
            assert av.keys() == bv.keys() and all(av[n] != bv[n] for n in av)
            assert len(a) == len(b) == 4
            if split != 'train_fit':
                assert not train_maps & {world_map(sample, r) for r in (0, 1)}
    text = 'Recall:\nNora has a red key.\nAnswer: red'
    assert score(text, True, 'Nora', 'red', 'Nora has a red key.')['answer_exact']
    assert not score(text, False, 'Nora', 'red', 'Nora has a red key.')['answer_exact']
    assert not score(text+'\nAnswer: blue', True, 'Nora', 'red', '')['format_valid']
    assert not score('Recall:\nNora red blue\nAnswer: red or blue', True, 'Nora', 'red', '')['fact_binding']
    assert not score('Recall:\nNora is here. Mira has a red key.\nAnswer: red', True, 'Nora', 'red', '')['fact_binding']
    print(json.dumps({'self_test': 'passed', 'train_worlds': len(data['train']),
                      'eval_worlds': {k: len(v) for k, v in data['evaluation'].items()}}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model')
    parser.add_argument('--writer-bundle')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--updates', type=int, default=256)
    parser.add_argument('--train-worlds', type=int, default=32)
    parser.add_argument('--eval-worlds', type=int, default=8)
    parser.add_argument('--diagnostic-worlds', type=int, default=2)
    parser.add_argument('--max-new-tokens', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--max-train-seconds', type=float, default=0)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.model or not args.writer_bundle or not args.out:
        parser.error('--model, --writer-bundle, --out are required')
    if args.updates < 1 or args.max_new_tokens < 1 or args.diagnostic_worlds < 0:
        parser.error('invalid bounded run sizes')
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    dump(args.out/'config.json', {**vars(args), 'out': str(args.out), 'schema': SCHEMA,
         'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'trainable': 'W1 only', 'reader': 'native 2/3-gram',
         'writes': 'source facts D1 only', 'loss': 'all continuation tokens, Answer delimiter and EOS included',
         'source_cache': 'frozen hidden and embeddings only; W1 and pool features recomputed'})
    data = make_data(args.seed, args.train_worlds, args.eval_worlds)
    dump(args.out/'data.json', data)
    pilot = Pilot(args.model, args.device, 'recompose', args.seed, args.writer_bundle,
                  score_mode='cosine', temperature=.2, gate_policy='question_only')
    pilot.requires_grad_(False).eval()
    pilot.mem.W1.requires_grad_(True)
    pilot.no_recall = pilot.no_d2 = pilot.no_d3 = True
    trainable = [name for name, p in pilot.named_parameters() if p.requires_grad]
    assert trainable and all(name.startswith('mem.W1.') for name in trainable)
    frozen = lambda: [(n, p) for n, p in pilot.named_parameters() if not n.startswith(('base.', 'mem.W1.'))]
    frozen_hash = tensor_hash(frozen())
    base_versions = {n: p._version for n, p in pilot.base.named_parameters()}
    initial_w1 = tensor_hash(pilot.mem.W1.state_dict().items())
    runner = NativeRunner(pilot)
    dump(args.out/'tokenization.json', tokenization_audit(runner, data))
    dump(args.out/'initialization.json', {'writer': pilot.writer_receipt, 'trainable_names': trainable,
         'trainable_parameters': sum(p.numel() for p in pilot.parameters() if p.requires_grad),
         'W1_sha256': initial_w1, 'frozen_addons_sha256': frozen_hash})
    parameters = list(pilot.mem.W1.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.01)
    baseline = evaluate(runner, data, args.out, 'm1', args.max_new_tokens, args.diagnostic_worlds)
    stop = {'requested': False}
    def request_stop(*_):
        stop['requested'] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    training_started = time.monotonic()
    rng = random.Random(args.seed+101)
    deck = [(i, r) for i in range(len(data['train'])) for r in (0, 1)]
    order = []
    total_targets = 0

    def checkpoint(step, label):
        path = args.out/f'{label}.pt'
        torch.save({'schema': SCHEMA, 'step': step, 'writer': pilot.mem.W1.state_dict(),
                    'optimizer': optimizer.state_dict(), 'seed': args.seed,
                    'loss_tokens': total_targets, 'rng': rng.getstate(), 'remaining_order': order}, path)
        dump(args.out/'latest.json', {'checkpoint': path.name, 'step': step, 'loss_tokens': total_targets})

    for step in range(1, args.updates+1):
        tick = time.monotonic()
        if not order:
            order = deck.copy()
            rng.shuffle(order)
        i, rotation = order.pop()
        sample = data['train'][i]
        facts, values = materialize(sample, rotation)
        optimizer.zero_grad(set_to_none=True)
        state = runner.write(facts)
        losses, token_count = [], 0
        for name in sample['questions']:
            fact = next(f for f in facts if f.startswith(name+' '))
            loss, n = runner.loss(state, name, fact, values[name])
            losses.append(loss)
            token_count += n
        loss = torch.stack(losses).mean()
        if not loss.requires_grad or not torch.isfinite(loss):
            raise RuntimeError('loss must have a finite W1 gradient path')
        loss.backward()
        assert all(p.grad is None for name, p in pilot.named_parameters() if not name.startswith('mem.W1.'))
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
        if not torch.isfinite(norm):
            raise RuntimeError('nonfinite writer gradient')
        optimizer.step()
        total_targets += token_count
        row = {'step': step, 'world': sample['id'], 'rotation': rotation, 'loss': float(loss.detach()),
               'grad_norm': float(norm), 'loss_tokens': total_targets, 'batch_targets': token_count,
               'seconds': time.monotonic()-tick, 'training_seconds': time.monotonic()-training_started}
        append(args.out/'metrics.jsonl', row)
        if step == 1 or step % 16 == 0:
            print(json.dumps(row), flush=True)
        if step % 64 == 0:
            checkpoint(step, f'step_{step}')
        if stop['requested'] or (args.max_train_seconds > 0 and row['training_seconds'] >= args.max_train_seconds):
            break
    checkpoint(step, 'final')
    training_seconds = time.monotonic()-training_started
    assert tensor_hash(frozen()) == frozen_hash
    assert {n: p._version for n, p in pilot.base.named_parameters()} == base_versions
    final_w1 = tensor_hash(pilot.mem.W1.state_dict().items())
    assert final_w1 != initial_w1
    trained = None if stop['requested'] else evaluate(runner, data, args.out, 'trained', args.max_new_tokens, args.diagnostic_worlds)
    if trained is not None:
        assert trained['empty_output_sha256'] == baseline['empty_output_sha256'], 'W1 updates altered empty-memory generation'
    result = {'status': 'interrupted_saved' if stop['requested'] else 'complete', 'updates': step,
              'loss_tokens': total_targets, 'training_seconds': training_seconds,
              'elapsed_seconds': time.monotonic()-started, 'frozen_addons_unchanged': True,
              'base_parameter_versions_unchanged': True, 'empty_outputs_unchanged': trained is not None,
              'initial_W1_sha256': initial_w1,
              'final_W1_sha256': final_w1, 'source_encoder_tokens': runner.source_encoder_tokens,
              'm1': baseline, 'trained': trained,
              'limitations': ['single seed, small sample', 'fixed question wording',
                  'full sentence CE includes format tokens', '32-token generation default',
                  'fixed Recall trigger; this does not train whether to recall',
                  'given-prefix and full-text are diagnostic, excluded from main results']}
    dump(args.out/'summary.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('m1', 'trained')}), flush=True)


if __name__ == '__main__':
    main()
