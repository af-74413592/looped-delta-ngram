"""Read-only M1 and frozen-backbone references after a completed V5 rerun.

All conditions use the same fixed test occurrences as the trained evaluation.
The M1 condition restores the verified step-zero writer. Backbone references
use no native memory residual, no label-derived context, no truncation, and the
same neutral answer-format instruction. No reference score selects a model.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import torch

from eval_v5_curriculum import (build_test_plan, canonical, evaluate_plan, file_sha,
    reconstruct_selected, score_output, summarize_outputs, verify_plan)
from train_v4_e01 import append, dump, tensor_hash
from train_v5_curriculum import SCHEMA as TRAIN_SCHEMA
from v5_curriculum_contract import NEUTRAL_INSTRUCTION, question_prompt, target_text


SCHEMA = 'v5_rerun_readonly_references_v1'
MAX_NEW_TOKENS = 256
EXPECTED_COUNTS = {'m1': 6024, 'hotpot_closed_book': 1000,
                   'hotpot_full_context': 1000, 'babi_full_context': 2000}


def streaming_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def model_binding(model_path):
    """Record actual local model/tokenizer bytes without loading another model."""
    root = Path(model_path)
    if not root.is_dir():
        raise ValueError('reference evaluation requires the recorded local model directory')
    required = [root/'config.json', root/'tokenizer.json']
    if any(not path.is_file() for path in required):
        raise ValueError('reference model config/tokenizer identity is missing')
    weights = sorted(set(root.glob('*.safetensors')) | set(root.glob('pytorch_model*.bin')))
    if not weights:
        raise ValueError('reference model weights are missing')
    optional = [root/name for name in ('tokenizer_config.json', 'generation_config.json',
        'special_tokens_map.json', 'vocab.json', 'merges.txt', 'model.safetensors.index.json',
        'pytorch_model.bin.index.json') if (root/name).is_file()]
    files = {path.name: {'bytes': path.stat().st_size, 'sha256': streaming_sha(path)}
             for path in required+optional+weights}
    return {'path': str(root.resolve()), 'files': files, 'files_sha256': canonical(files),
            'scope': 'actual local model and tokenizer used by the verified training reconstruction'}


def restore_initial(runner, run):
    """Load only the checkpoint whose bytes represent this run's pretraining M1."""
    run = Path(run)
    contract = json.loads((run/'method_contract.json').read_text(encoding='utf-8'))
    if contract['validation']['max_new_tokens'] != MAX_NEW_TOKENS:
        raise ValueError('rerun references require the declared 256-token generation limit')
    saved = torch.load(run/'initial.pt', map_location=runner.pilot.device, weights_only=False)
    if (saved.get('schema') != TRAIN_SCHEMA or saved.get('method_contract') != contract
            or saved.get('step') != 0 or saved.get('curriculum_cursor') != 0
            or saved.get('ledger', {}).get('attempted_updates') != 0
            or saved['ledger'].get('optimizer_steps') != 0
            or saved.get('gate') is not None
            or saved.get('optimizer', {}).get('state') != {}
            or tensor_hash(saved['writer'].items()) != contract['initial_writer_sha256']):
        raise ValueError('initial checkpoint is not the exact step-zero writer for this completed run')
    runner.writer.load_state_dict(saved['writer'], strict=True)
    runner.writer.eval().requires_grad_(False)
    if tensor_hash(runner.writer.state_dict().items()) != contract['initial_writer_sha256']:
        raise ValueError('restored step-zero writer identity differs')
    return {'checkpoint': 'initial.pt', 'checkpoint_step': 0,
        'checkpoint_sha256': streaming_sha(run/'initial.pt'),
        'writer_sha256': contract['initial_writer_sha256'],
        'method_contract_sha256': file_sha(run/'method_contract.json'),
        'optimizer_steps': 0, 'selection_uses_reference_scores': False}


def public_context(world):
    """Project only supplied public passages, preserving every source string."""
    if world['variant'] != 'base':
        raise ValueError('backbone context references require original base worlds')
    if world['family'] == 'hotpotqa':
        paragraphs = world['metadata'].get('paragraphs')
        if (not isinstance(paragraphs, list) or not paragraphs
                or any(not isinstance(p, dict) or set(p) != {'idx', 'title', 'sentences'} for p in paragraphs)
                or [p['idx'] for p in paragraphs] != list(range(len(paragraphs)))
                or any(type(p['idx']) is not int or not isinstance(p['title'], str)
                       or not isinstance(p['sentences'], list)
                       or any(not isinstance(s, str) for s in p['sentences']) for p in paragraphs)):
            raise ValueError('HotpotQA public paragraphs must retain their original ordered projection')
        blocks = [p['title']+': '+sentence for p in paragraphs for sentence in p['sentences']]
        if blocks != world['blocks']:
            raise ValueError('HotpotQA public paragraphs differ from the written source sentences')
        # A few official distractor examples contain fewer than ten paragraphs.
        # Preserve all supplied paragraphs; never pad, filter or choose support.
        context = '\n\n'.join('\n'.join([p['title']+':', *p['sentences']]) for p in paragraphs)
        return context, {'source': 'metadata.paragraphs public projection',
            'paragraphs': len(paragraphs), 'source_sentences': len(blocks),
            'public_input_sha256': canonical(paragraphs), 'truncated': False,
            'all_supplied_paragraphs_in_official_order': True}
    if world['family'] not in ('babi_qa1', 'babi_qa2'):
        raise ValueError('full-context references support only official HotpotQA and bAbI')
    metadata = world['metadata']
    if (metadata.get('original_official_question') is not True
            or metadata.get('official_split') != 'test'
            or metadata.get('source') != 'official_babi_v1.2_en10k'
            or not isinstance(world['blocks'], list)
            or any(not isinstance(block, str) for block in world['blocks'])):
        raise ValueError('bAbI full-context reference requires original official public blocks')
    return '\n'.join(world['blocks']), {'source': 'world.blocks original public sentences',
        'source_sentences': len(world['blocks']), 'public_input_sha256': canonical(world['blocks']),
        'truncated': False, 'all_supplied_sentences_in_official_order': True}


def full_context_prompt(tokenizer, question, context):
    """The neutral format instruction plus public context, then the question."""
    if not isinstance(question, str) or not question.strip() or not isinstance(context, str):
        raise ValueError('full-context generation requires a public context and nonempty question string')
    suffix = '\n\nQuestion: '
    if not NEUTRAL_INSTRUCTION.endswith(suffix):
        raise ValueError('neutral prompt contract changed')
    content = NEUTRAL_INSTRUCTION[:-len(suffix)]+'\n\nContext:\n'+context+suffix+question
    return tokenizer.apply_chat_template([{'role': 'user', 'content': content}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)


def prompt_receipt(pilot, prompt):
    ids = pilot.ids(prompt)
    if not ids:
        raise ValueError('empty generation prompt')
    return {'prompt_text': prompt,
        'prompt_utf8_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
        'prompt_token_ids_sha256': canonical(ids), 'prompt_tokens': len(ids)}


def complete_generation_receipt(pilot, generated, receipt, *, native_memory):
    if generated['prompt_tokens'] != receipt['prompt_tokens']:
        raise RuntimeError('reported generation prompt length differs from the exact prompt')
    return {**generated, **receipt, 'max_new_tokens': MAX_NEW_TOKENS,
        'eos_token_id': pilot.eos, 'eos_emitted': generated['completed'],
        'sampled_token_ids': generated['tokens']+([pilot.eos] if generated['completed'] else []),
        'native_memory_enabled': native_memory, 'decoding': 'greedy full vocabulary',
        'enable_thinking': False, 'prompt_truncated': False}


class PromptReceiptRunner:
    """Add prompt evidence while retaining the existing native M1 generation."""
    def __init__(self, runner):
        self.runner = runner

    def __getattr__(self, name):
        return getattr(self.runner, name)

    def generate_question(self, state, question, limit=MAX_NEW_TOKENS):
        if limit != MAX_NEW_TOKENS:
            raise ValueError('reference generation limit is fixed at 256')
        receipt = prompt_receipt(self.pilot, self.runner.prompt_text(question))
        generated = self.runner.generate_question(state, question, limit=limit)
        return complete_generation_receipt(self.pilot, generated, receipt, native_memory=True)


@torch.no_grad()
def generate_base_prompt(pilot, prompt):
    """Greedy frozen backbone decoding, with no memory or addon invocation."""
    receipt = prompt_receipt(pilot, prompt)
    ids = pilot.ids(prompt)
    maximum = getattr(getattr(pilot.base, 'config', None), 'max_position_embeddings', None)
    if maximum is not None and len(ids)+MAX_NEW_TOKENS > maximum:
        raise ValueError('full untruncated prompt plus generation budget exceeds the backbone context window')
    hidden, cache = pilot.run_base(pilot.embeddings(ids), residual=None)
    output, completed, first = [], False, None
    for _ in range(MAX_NEW_TOKENS):
        token = int(pilot.logit(hidden[-1]).argmax())
        if first is None:
            first = token
        if token == pilot.eos:
            completed = True
            break
        output.append(token)
        hidden, cache = pilot.run_base(pilot.embeddings([token]), cache, residual=None)
    generated = {'text': pilot.tokenizer.decode(output, skip_special_tokens=True), 'tokens': output,
        'completed': completed, 'prompt_tokens': len(ids), 'generated_tokens': len(output),
        'first_generated_token_id': first,
        'first_generated_token_text': pilot.tokenizer.decode([first], skip_special_tokens=False),
        'memory_readonly': True, 'provided_action_prefix': '', 'vocabulary_mask': False}
    return complete_generation_receipt(pilot, generated, receipt, native_memory=False)


def condition_plans(plan, *, expected_counts=EXPECTED_COUNTS):
    """Preserve occurrence IDs from the parent test plan in every reference."""
    if plan['split'] != 'test':
        raise ValueError('references require the fixed test plan')
    conditions = {}
    for name, families in (('hotpot_closed_book', {'hotpotqa'}),
                           ('hotpot_full_context', {'hotpotqa'}),
                           ('babi_full_context', {'babi_qa1', 'babi_qa2'})):
        items = [copy.deepcopy(item) for item in plan['items'] if item['family'] in families
                 and item['stratum'] == 'official_base/'+item['family'] and item['role'] == 'base'
                 and item['variant'] == 'base']
        value = {'schema': plan['schema'], 'split': 'test', 'seed': plan['seed'],
            'dataset_sha256': plan['dataset_sha256'], 'counts': {'questions': len(items)},
            'items': items, 'strata': sorted({item['stratum'] for item in items}),
            'parent_test_plan_sha256': plan['plan_sha256'], 'reference_condition': name,
            'selection_uses_model_outputs': False,
            'sampling': 'identical official-base occurrences from the fixed parent test plan; no further sampling'}
        conditions[name] = {**value, 'plan_sha256': canonical(value)}
    actual = {'m1': len(plan['items']), **{name: len(value['items']) for name, value in conditions.items()}}
    if actual != expected_counts:
        raise ValueError(f'reference plan counts differ: expected {expected_counts}, found {actual}')
    if [item['id'] for item in conditions['hotpot_closed_book']['items']] != [
            item['id'] for item in conditions['hotpot_full_context']['items']]:
        raise ValueError('HotpotQA baseline conditions do not share exact test IDs')
    babi = conditions['babi_full_context']['items']
    per_family = {family: sum(item['family'] == family for item in babi) for family in ('babi_qa1', 'babi_qa2')}
    if len(set(per_family.values())) != 1:
        raise ValueError('bAbI references must include the same complete count for each official task')
    return conditions


def parameter_snapshot(runner):
    pilot, writer, base = runner.pilot, runner.writer, runner.pilot.base
    writer_ids = {id(value) for value in writer.parameters()}
    addons = [(name, value) for name, value in pilot.named_parameters()
              if not name.startswith('base.') and id(value) not in writer_ids]
    addon_buffers = [('buffer.'+name, value) for name, value in pilot.named_buffers()
                     if not name.startswith('base.')]
    parameters = [('writer.'+name, value) for name, value in writer.named_parameters()]
    parameters += [('pilot.'+name, value) for name, value in pilot.named_parameters()]
    if any(value.requires_grad for _, value in parameters):
        raise ValueError('reference parameters must all be frozen')
    return {'writer_sha256': tensor_hash(writer.state_dict().items()),
        'base_sha256': tensor_hash(base.state_dict().items()),
        'frozen_addons_sha256': tensor_hash(addons+addon_buffers),
        'gradient_sha256': tensor_hash((name, value.grad) for name, value in parameters if value.grad is not None),
        'base_versions': {name: value._version for name, value in base.named_parameters()}}


def assert_unchanged(runner, expected):
    if parameter_snapshot(runner) != expected:
        raise RuntimeError('read-only references changed the writer, backbone, addons or gradient buffers')


@torch.no_grad()
def evaluate_base_condition(runner, worlds, plan, out, *, runtime):
    indexed = verify_plan(plan, worlds, dataset_sha256=runtime['dataset_sha256'], split='test')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    dump(out/'plan.json', plan)
    rows, started = [], time.monotonic()
    condition = plan['reference_condition']
    initial = {'schema': SCHEMA, 'status': 'running', 'split': 'test', 'condition': condition,
        'plan_sha256': plan['plan_sha256'], 'parent_test_plan_sha256': plan['parent_test_plan_sha256'],
        'dataset_sha256': runtime['dataset_sha256'], 'runtime': runtime,
        'native_memory_enabled': False, 'selection_uses_results': False, 'optimizer_steps': 0}
    dump(out/'summary.json', initial)
    try:
        for item in plan['items']:
            world = indexed[item['world_id']]
            question = next(q for q in world['questions'] if q['id'] == item['question_id'])
            if condition == 'hotpot_closed_book':
                prompt = question_prompt(runner.pilot.tokenizer, question['question'])
                public = {'source': 'question only', 'source_sentences': 0,
                          'public_input_sha256': canonical(question['question']), 'truncated': False}
            else:
                context, public = public_context(world)
                prompt = full_context_prompt(runner.pilot.tokenizer, question['question'], context)
            generated = generate_base_prompt(runner.pilot, prompt)
            row = {**item, 'condition': condition, 'question': question['question'], 'public_input': public,
                'official_source_id': world['metadata'].get('source_id'),
                'source_input_projection_sha256': world['metadata'].get('input_projection_sha256'),
                'reference': {**{key: question[key] for key in ('answer', 'kind', 'needs_recall')},
                              'recall': list(question['recall']), 'target_text': target_text(question)},
                'generation': generated,
                'score': score_output(generated['text'], generated['completed'], question['answer'],
                    kind=question['kind'], needs_recall=question['needs_recall'],
                    support=question['recall'], family=world['family'])}
            rows.append(row)
            append(out/'outputs.jsonl', row)
            if len(rows) % 25 == 0 or len(rows) == len(plan['items']):
                print(json.dumps({'event': 'reference_progress', 'condition': condition,
                                  'questions': len(rows), 'total': len(plan['items'])}), flush=True)
        summary = {**initial, 'status': 'complete',
            **summarize_outputs(rows, plan=plan, full_plan=True),
            'outputs_file': 'outputs.jsonl', 'outputs_sha256': file_sha(out/'outputs.jsonl'),
            'elapsed_seconds': time.monotonic()-started}
        dump(out/'summary.json', summary)
        return summary
    except Exception as error:
        dump(out/'summary.json', {**initial, 'status': 'failed', 'error': str(error),
            'completed_questions': len(rows), 'elapsed_seconds': time.monotonic()-started})
        raise


@torch.no_grad()
def evaluate_references(runner, worlds, runtime, plan, out, *, initial, model,
                        expected_counts=EXPECTED_COUNTS):
    verify_plan(plan, worlds, dataset_sha256=runtime['dataset_sha256'], split='test')
    conditions = condition_plans(plan, expected_counts=expected_counts)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    dump(out/'test_plan.json', plan)
    before = parameter_snapshot(runner)
    if before['writer_sha256'] != initial['writer_sha256']:
        raise ValueError('references did not start from the verified initial writer')
    started, results = time.monotonic(), {}
    bound_runtime = {**runtime, 'reference_writer': initial, 'model_binding_sha256': model['files_sha256'],
                     'selected_checkpoint_verified_before_initial_restore': True}
    manifest = {'schema': SCHEMA, 'status': 'running', 'runtime': bound_runtime,
        'parent_test_plan_sha256': plan['plan_sha256'], 'model': model,
        'model_identity_verified_against_training_pool_calibration': True,
        'expected_questions': expected_counts, 'total_expected_generations': sum(expected_counts.values()),
        'parameter_snapshot': before, 'optimizer_steps': 0, 'selection_uses_results': False,
        'source_sha256': streaming_sha(__file__), 'max_new_tokens': MAX_NEW_TOKENS,
        'interpretation': {
            'm1': 'same neutral prompt and native memory protocol with this run\'s exact step-zero M1 writer',
            'hotpot_closed_book': 'frozen 0.6B, question only; neutral Recall/Answer format differs from the earlier 16-question feasibility prompt, so those scores are not a paired comparison',
            'full_context': 'frozen 0.6B with every supplied official paragraph/sentence in order; context-provided reference, not a mathematical upper bound',
            'scope': 'read-only test references after completed training; never checkpoint selection; no label-derived context, source filtering or prompt truncation'}}
    dump(out/'manifest.json', manifest)
    try:
        results['m1'] = evaluate_plan(PromptReceiptRunner(runner), worlds, plan, out/'m1',
            dataset_sha256=runtime['dataset_sha256'], max_new_tokens=MAX_NEW_TOKENS,
            runtime={**bound_runtime, 'condition': 'm1_initial'})
        assert_unchanged(runner, before)
        for name, condition in conditions.items():
            results[name] = evaluate_base_condition(runner, worlds, condition, out/name, runtime=bound_runtime)
            assert_unchanged(runner, before)
        actual = {name: result['overall']['questions'] for name, result in results.items()}
        if actual != expected_counts or any(result['status'] != 'complete' for result in results.values()):
            raise RuntimeError('references did not complete the fixed generation counts')
        summary = {**manifest, 'status': 'complete', 'completed_questions': actual,
            'total_completed_generations': sum(actual.values()), 'parameters_unchanged': True,
            'gradients_unchanged': True, 'elapsed_seconds': time.monotonic()-started,
            'conditions': {name: {'summary_file': name+'/summary.json',
                'summary_sha256': file_sha(out/name/'summary.json'),
                'outputs_sha256': value['outputs_sha256'], 'overall': value['overall'],
                'strata': value['strata'], 'official_base': value['official_base'],
                'first_token_distribution': value['first_token_distribution']} for name, value in results.items()}}
        dump(out/'summary.json', summary)
        return summary
    except Exception as error:
        dump(out/'summary.json', {**manifest, 'status': 'failed', 'error': str(error),
            'completed_conditions': list(results), 'elapsed_seconds': time.monotonic()-started})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--data-manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('refusing to replace existing reference evidence')
    # This enforces completed budget, validated best selection and all training
    # source/data/calibration identities before any reference generation.
    runner, worlds, runtime = reconstruct_selected(args.run, args.dataset, args.data_manifest, device=args.device)
    try:
        initial = restore_initial(runner, args.run)
        config = json.loads((args.run/'config.json').read_text(encoding='utf-8'))
        model = model_binding(config['model'])
        plan = build_test_plan(worlds, dataset_sha256=runtime['dataset_sha256'], seed=runtime['training_seed'])
        result = evaluate_references(runner, worlds, runtime, plan, args.out, initial=initial, model=model)
        print(json.dumps({'status': result['status'], 'generations': result['total_completed_generations'],
                          'conditions': result['completed_questions']}), flush=True)
    finally:
        runner.close()


if __name__ == '__main__':
    main()
