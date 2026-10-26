"""One frozen-backbone baseline runner with task-specific prompt adapters.

Hop and mixed probes share canonical Episode answers, loading, greedy batched
generation, provenance, and artifact I/O. Their historical prompts remain task
feasibility protocols, not matched sequential memory-model conversations.
The legacy sentence-color helper keeps its original generation call unchanged.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

from ..data.schema import load_episodes, normalize_document
from .scoring import (LEGACY_SCORING_VERSION, SCORING_VERSION, answer_contract, score,
                      score_baseline_reply, scoring_metadata)

MODEL_ID = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
MODEL_SHA256 = 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
CONDITIONS = ('full_context', 'query_only')
GENERATION_PROTOCOL_VERSION = 'frozen_batched_explicit_greedy_v2'
LEGACY_GENERATION_PROTOCOL_VERSION = 'legacy_sentence_color_generate_v1'

BASELINE_CONFIG_KEYS = {
    'baseline', 'model', 'data', 'out', 'root', 'experiment_root', 'splits',
    'conditions', 'device', 'batch_size', 'max_new_tokens', 'max_tokens', 'seed',
    'validate_only', 'no_system_prompt', 'max_per_split_hop', 'max_worlds_per_family',
    'eval_size', 'input_mode', 'writer_bundle', 'score_mode', 'temperature',
    'gate_policy', 'diagnostics',
}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                          encoding='utf-8')


def extract_reply(sequence_ids, padded_prompt_width, eos_id):
    """Slice after the shared padded prompt, then stop at the first EOS."""
    generated = list(sequence_ids[padded_prompt_width:])
    if eos_id in generated:
        terminal = generated.index(eos_id)
        return generated[:terminal], True, generated[:terminal + 1]
    return generated, False, generated


def normalize_examples(document):
    """Project canonical Episode questions back to independent baseline jobs.

    Selection still uses original example order and IDs. Target, prefix, answer
    vocabulary, facts, and question order come from the same schema as Pilot.
    Episode ownership is recorded, but never creates baseline cross-QA state.
    """
    by_id, ordered = {}, []
    for episode in normalize_document(document):
        if episode['episode_format'] != 'generic':
            raise ValueError('independent baselines require generic Episode questions')
        facts = episode.get('baseline_facts', episode['facts'])
        if (not isinstance(facts, list) or len(facts) != len(episode['facts'])
                or not all(isinstance(fact, str) for fact in facts)):
            raise ValueError('baseline_facts must preserve the complete ordered paragraph count')
        for index, question in enumerate(episode['questions']):
            if question['id'] in by_id:
                raise ValueError('duplicate baseline question id: ' + question['id'])
            by_id[question['id']] = {
                **{key: value for key, value in question.items() if key != 'source_example'},
                'episode_id': episode['id'], 'world_id': episode['world_id'],
                'split': episode['split'], 'facts': list(facts),
                'question_index': index,
            }
            ordered.append(by_id[question['id']])
    if isinstance(document, dict) and isinstance(document.get('examples'), list):
        return [by_id[example['id']] for example in document['examples']]
    return ordered


class _GenericEpisodeAdapter:
    """Canonical paragraph episodes through the same loader and generation loop."""

    @staticmethod
    def validate_dataset(document, *, examples):
        scoring_metadata(examples)
        return {'n_examples': len(examples), 'unique_ids': True,
                'fact_selection': 'all baseline_facts when supplied, otherwise all facts',
                'support_labels_used_for_selection': False}

    @staticmethod
    def select_examples(examples, splits, limit):
        missing = set(splits) - {example['split'] for example in examples}
        if missing:
            raise ValueError('Requested splits not found: ' + ', '.join(sorted(missing)))
        selected, episode_ids = [], defaultdict(set)
        for example in examples:
            split, episode = example['split'], example['episode_id']
            if split not in splits:
                continue
            if episode not in episode_ids[split] and limit and len(episode_ids[split]) >= limit:
                continue
            episode_ids[split].add(episode)
            selected.append(example)
        if not selected:
            raise ValueError('No selected examples')
        return selected

    @staticmethod
    def build_messages(example, condition, include_system=False):
        if condition not in CONDITIONS:
            raise ValueError('Unknown baseline condition')
        content = example['question']
        if condition == 'full_context':
            content = 'Facts:\n' + '\n'.join(example['facts']) + '\n\n' + content
        return [{'role': 'user', 'content': content}]


def aggregate_records(records, group_fields):
    """Aggregate canonical per-reply scores and retain named legacy aliases."""
    grouped = defaultdict(list)
    for record in records:
        grouped[tuple(record[field] for field in group_fields)].append(record)
    summaries = []
    for key, rows in sorted(grouped.items()):
        n = len(rows)
        scores = [row['scores'] for row in rows]
        color = [item for item in scores if item['is_color_question']]
        evidence = [item['evidence'] for item in scores if item['evidence'] is not None]
        worlds, positions = defaultdict(list), defaultdict(list)
        for row in rows:
            worlds[row['world_id']].append(row['scores']['unique_color_correct'])
            positions[row.get('question_index', row.get('qa_index', 0)) or 0].append(row['scores']['final_answer_correct'])
        total = lambda field: sum(item[field] for item in scores)
        normalized = total('strict_normalized_exact')
        unique = total('unique_color_correct')
        canonical_color = (sum(item['whole_reply_unique_color_correct'] for item in color) / len(color)
                           if color else None)
        summary = {
            **dict(zip(group_fields, key)),
            **scoring_metadata([{**row, 'scoring_profile': item.get('scoring_profile')}
                                for row, item in zip(rows, scores)]),
            'n_questions': n, 'n_worlds': len(worlds), 'n_color_questions': len(color),
            'final_answer_correct': total('final_answer_correct'),
            'final_answer_accuracy': total('final_answer_correct') / n,
            'final_answer_format_rate': total('final_answer_format_valid') / n,
            'full_reply_exact_match': total('full_reply_exact_match') / n,
            'strict_normalized_exact_match': normalized / n,
            'strict_normalized_exact': normalized,
            'strict_normalized_exact_accuracy': normalized / n,
            'strict_normalized_reply_accuracy': normalized / n,
            'eos_complete': total('eos_complete'), 'eos_completion': total('eos_complete') / n,
            'eos_completion_rate': total('eos_complete') / n,
            'color_accuracy': canonical_color,
            'whole_reply_unique_color_accuracy_legacy': canonical_color,
            'unique_color_correct': unique, 'unique_color_accuracy': unique / n,
            'world_all_questions_color_correct': sum(all(values) for values in worlds.values()),
            'question_position_accuracy': {str(position): sum(values) / len(values)
                                           for position, values in sorted(positions.items())},
            'answer_counts': dict(sorted(Counter(row['answer'] for row in rows).items())),
            'evidence_canonical_exact_rate': (sum(item['canonical_support_exact_in_input_order'] for item in evidence)
                                              / len(evidence) if evidence else None),
            'evidence_canonical_recall_mean': (sum(item['canonical_support_recall'] for item in evidence) / len(evidence)
                                               if evidence and all(item['canonical_support_recall'] is not None
                                                                   for item in evidence) else None),
        }
        answer_f1 = [item['answer_f1'] for item in scores if 'answer_f1' in item]
        if answer_f1:
            summary.update(answer_f1=sum(answer_f1) / len(answer_f1), n_answer_f1_questions=len(answer_f1))
        summaries.append(summary)
    return summaries


def _source_snapshot(output):
    source = Path(__file__).resolve().parent
    files = {name: source / name for name in ('baselines.py', '_hop_baseline.py', '_mixed_baseline.py', 'scoring.py')}
    files['data_schema.py'] = source.parent / 'data/schema.py'
    hashes = {name: file_sha256(path) for name, path in files.items()}
    snapshot = output / 'source_snapshot'
    snapshot.mkdir()
    for name, path in files.items():
        shutil.copyfile(path, snapshot / name)
        if file_sha256(snapshot / name) != hashes[name]:
            raise RuntimeError('Source changed while creating the baseline snapshot')
    return hashes


def _load_frozen_backbone(args, manifest):
    """The only model-loading path for independent hop and mixed probes."""
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    model_path = (args.model or args.root / 'models/Qwen3-0.6B').resolve()
    actual_sha = file_sha256(model_path / 'model.safetensors')
    if actual_sha != MODEL_SHA256:
        raise ValueError('Weights do not match the fixed Qwen3-0.6B revision')
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = 'left'
    if tokenizer.eos_token_id != 151645 or tokenizer.pad_token_id != 151643:
        raise ValueError('Unexpected pinned tokenizer EOS/padding identity')
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
                                                torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    model.to(args.device).eval().requires_grad_(False)
    if model.config.hidden_size != 1024 or model.config.num_hidden_layers != 28:
        raise ValueError('Unexpected frozen backbone dimensions')
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise AssertionError('Backbone must be fully frozen')
    manifest['model'] = {
        'id': MODEL_ID, 'revision': REVISION, 'path': str(model_path), 'weights_sha256': actual_sha,
        'hidden_size': model.config.hidden_size, 'layers': model.config.num_hidden_layers,
        'device': args.device, 'torch': torch.__version__, 'transformers': transformers.__version__,
        'dtype': 'bfloat16', 'attn_implementation': 'sdpa',
        'eos_token_id': tokenizer.eos_token_id, 'pad_token_id': tokenizer.pad_token_id,
        'tokenizer_config_sha256': file_sha256(model_path / 'tokenizer_config.json'),
        'tokenizer_json_sha256': file_sha256(model_path / 'tokenizer.json'),
    }
    manifest['runtime'] = {'deterministic_algorithms': True, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                           'num_threads': 4, 'cuda_matmul_allow_tf32': True}
    return model, tokenizer


def _generate_batches(model, tokenizer, examples, args, adapter):
    """Shared left-padded, explicitly greedy generation; no artifact writes."""
    import torch

    with torch.inference_mode():
        for condition in args.conditions:
            for offset in range(0, len(examples), args.batch_size):
                batch = examples[offset:offset + args.batch_size]
                prompts = [tokenizer.apply_chat_template(
                    adapter.build_messages(example, condition, include_system=not args.no_system_prompt),
                    tokenize=False, add_generation_prompt=True, enable_thinking=False) for example in batch]
                inputs = tokenizer(prompts, return_tensors='pt', padding=True, truncation=False,
                                   add_special_tokens=False)
                width = inputs['input_ids'].shape[1]
                if width + args.max_new_tokens > model.config.max_position_embeddings:
                    raise ValueError('Prompt exceeds context limit; truncation is forbidden')
                prompt_ids = [row[mask.bool()].tolist() for row, mask in zip(inputs['input_ids'], inputs['attention_mask'])]
                padded_ids = inputs['input_ids'].tolist()
                device_inputs = {key: value.to(args.device) for key, value in inputs.items()}
                # Explicit kwargs override saved model defaults. Avoid mixing
                # them with GenerationConfig, which newer Transformers deprecates.
                sequences = model.generate(**device_inputs, do_sample=False,
                                           num_beams=1, num_return_sequences=1, max_new_tokens=args.max_new_tokens,
                                           eos_token_id=tokenizer.eos_token_id,
                                           pad_token_id=tokenizer.pad_token_id, use_cache=True)
                values = sequences.detach().cpu().tolist()
                if len(values) != len(batch):
                    raise AssertionError('Generation must return exactly one sequence per example')
                records = []
                for example, prompt, ids, padded, sequence in zip(batch, prompts, prompt_ids, padded_ids, values):
                    if sequence[:width] != padded:
                        raise AssertionError('Generation did not preserve the exact padded input prefix')
                    reply_ids, completed, through_eos = extract_reply(sequence, width, tokenizer.eos_token_id)
                    text = tokenizer.decode(reply_ids, skip_special_tokens=True)
                    scores = score_baseline_reply(text, example, completed)
                    evidence = getattr(adapter, 'evidence_diagnostics', None)
                    if evidence is not None:
                        scores['evidence'] = evidence(text, example, scores['parsed_final_answer'])
                    records.append({
                        **{key: example.get(key) for key in ('id', 'world_id', 'episode_id', 'qa_index',
                            'question_index', 'split', 'hop', 'family', 'output_style', 'answer_type',
                            'answer', 'target', 'allowed_answers', 'final_answer_prefix', 'target_entity')},
                        **({'scoring_profile': scores['scoring_profile']} if 'scoring_profile' in scores else {}),
                        'condition': condition, 'scoring_version': scores['scoring_version'],
                        'generation_protocol_version': GENERATION_PROTOCOL_VERSION,
                        'answer_contract': scores['answer_contract'],
                        'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                        'prompt_token_ids': ids, 'prompt_tokens': len(ids), 'batch_padded_prompt_width': width,
                        'reply_token_ids': reply_ids, 'generated_through_eos_ids': through_eos,
                        'reply': text, 'reply_tokens': len(reply_ids), 'completed': completed,
                        'pad_tokens_generated_before_eos': reply_ids.count(tokenizer.pad_token_id), 'scores': scores,
                    })
                yield condition, offset + len(batch), records


def run_probe(args, kind):
    """Execute a task adapter through the single independent-example runner."""
    if kind == 'hops':
        from . import _hop_baseline as adapter
        selection_limit = args.max_per_split_hop
        if selection_limit is not None and (type(selection_limit) is not int or selection_limit <= 0):
            raise ValueError('max-per-split-hop must be a positive integer')
    elif kind == 'mixed':
        from . import _mixed_baseline as adapter
        selection_limit = args.max_worlds_per_family
        if type(selection_limit) is not int or selection_limit < 0:
            raise ValueError('max-worlds-per-family must be a nonnegative integer')
    elif kind == 'generic':
        adapter = _GenericEpisodeAdapter
        selection_limit = args.eval_size
        if type(selection_limit) is not int or selection_limit < 0:
            raise ValueError('eval_size must be a nonnegative integer')
    else:
        raise ValueError('independent baseline kind must be hops, mixed, or generic')
    if args.batch_size <= 0 or args.max_new_tokens <= 0:
        raise ValueError('batch-size and max-new-tokens must be positive')
    if len(args.conditions) != len(set(args.conditions)) or len(args.splits) != len(set(args.splits)):
        raise ValueError('Duplicate conditions or splits')
    if set(args.conditions) - set(CONDITIONS):
        raise ValueError('Unknown baseline condition')
    output, data_path = args.out.resolve(), args.data.resolve()
    if output.exists():
        raise FileExistsError('Use a new baseline output directory')
    document = json.loads(data_path.read_text(encoding='utf-8'))
    canonical = normalize_examples(document)
    if kind != 'generic' and (not isinstance(document, dict) or not isinstance(document.get('examples'), list)):
        raise ValueError('historical hop/mixed adapters require an examples document; use baseline: generic')
    validation = adapter.validate_dataset(document, examples=canonical)
    selected = adapter.select_examples(canonical if kind == 'generic' else document['examples'], args.splits, selection_limit)
    by_id = {example['id']: example for example in canonical}
    examples = [by_id[example['id']] for example in selected]
    is_hop = kind == 'hops'
    group_fields = ('condition', 'split', 'hop') if is_hop else ('condition', 'split', 'family', 'output_style')
    protocol = {'hops': 'frozen_qwen3_06b_hop_baseline_v2', 'mixed': 'frozen_qwen3_06b_mixed_feasibility_v2',
                'generic': 'frozen_qwen3_06b_generic_episode_baseline_v1'}[kind]
    score_metadata = scoring_metadata(examples)
    manifest = {
        'protocol': protocol, **score_metadata,
        'generation_protocol_version': GENERATION_PROTOCOL_VERSION,
        'status': 'validated' if args.validate_only else 'starting', 'root': str(args.root),
        'data': str(data_path), 'data_sha256': file_sha256(data_path),
        'schema_version': document.get('schema_version') if isinstance(document, dict) else 'canonical_episode_list',
        'dataset_validation': validation,
        'dataset_metadata': ({key: value for key, value in document.items() if key not in ('examples', 'worlds')}
                             if isinstance(document, dict) else
                             {'episode_schema_versions': sorted({episode.get('schema_version', 'unspecified')
                                                                  for episode in document})}),
        'selected_example_ids': [example['id'] for example in examples],
        'selected_episode_ids': list(dict.fromkeys(example['episode_id'] for example in examples)),
        'selected_count': len(examples), 'selected_splits': args.splits, 'conditions': args.conditions,
        'expected_generations': len(examples) * len(args.conditions),
        ('max_per_split_hop' if is_hop else 'eval_size' if kind == 'generic' else 'max_worlds_per_family'): selection_limit,
        'selection_policy': ('first sorted examples per split/hop' if is_hop
                             else 'first episodes per split in document order, preserving all their questions' if kind == 'generic'
                             else 'whole worlds with every paired style and QA preserved'),
        'system_prompt': adapter.SYSTEM_PROMPT if is_hop and not args.no_system_prompt else None,
        'chat_roles': ['system', 'user'] if is_hop and not args.no_system_prompt else ['user'],
        'thinking_enabled': False, 'model_visible_fields': ['facts (full_context only)', 'question'],
        'answer_used_in_model_prompt': False, 'targets_or_support_labels_in_model_prompt': False,
        'teacher_targets_for_training': False, 'training': False, 'memory_module_loaded': False,
        'independent_examples_no_cross_question_history': True,
        'scope': 'frozen full-context task feasibility, not matched sequential fact/reply/history prompts',
        'prompt_comparison_scope': 'task feasibility; not a strictly matched prompt comparison with the existing Pilot',
        'decode': {'do_sample': False, 'num_beams': 1, 'num_return_sequences': 1, 'batch_size': args.batch_size,
                   'max_new_tokens': args.max_new_tokens, 'seed': args.seed, 'padding_side': 'left',
                   'response_slice': 'after common padded prompt width',
                   'sampling_override': 'explicit generate(do_sample=False, num_beams=1) kwargs'},
        'answer_scoring': 'canonical Episode target/prefix defaults and eval.scoring.score_hop_questions',
        'answer_contracts': sorted({answer_contract(example) for example in examples}),
        'legacy_unique_color_metric_role': 'auxiliary only; compare final_answer_accuracy for task correctness',
    }
    if is_hop:
        manifest['graph_and_split_validation_scope'] = validation['graph_semantics_and_split_disjointness']
    output.mkdir(parents=True)
    manifest['source_sha256'] = _source_snapshot(output)
    manifest['script_sha256'] = manifest['source_sha256']['baselines.py']
    write_json(output / 'manifest.json', manifest)
    if args.validate_only:
        result = {'status': 'validated', 'selected_examples': len(examples),
                  'expected_generations': manifest['expected_generations'], 'model_loaded': False,
                  **score_metadata, 'generation_protocol_version': GENERATION_PROTOCOL_VERSION,
                  'out': str(output)}
        print(json.dumps(result), flush=True)
        return result
    model, tokenizer = _load_frozen_backbone(args, manifest)
    write_json(output / 'manifest.json', manifest)
    records, started = [], time.monotonic()
    with (output / 'predictions.jsonl').open('w', encoding='utf-8') as stream:
        for condition, completed, batch in _generate_batches(model, tokenizer, examples, args, adapter):
            records.extend(batch)
            for record in batch:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
            print(json.dumps({'condition': condition, 'completed_examples': completed,
                              'total_examples': len(examples), 'elapsed_seconds': round(time.monotonic() - started, 3)}), flush=True)
    manifest.update(status='complete', elapsed_seconds=round(time.monotonic() - started, 3))
    write_json(output / 'manifest.json', manifest)
    metric_key = 'metrics_by_condition_split_hop' if is_hop else 'metrics_by_condition_split_family_style'
    summary = {'status': 'complete', 'protocol': protocol, **score_metadata,
               'generation_protocol_version': GENERATION_PROTOCOL_VERSION,
               'data_sha256': manifest['data_sha256'], 'model': manifest['model'],
               'n_generations': len(records), 'elapsed_seconds': manifest['elapsed_seconds'],
               metric_key: aggregate_records(records, group_fields),
               'metrics_by_condition': aggregate_records(records, ('condition',)),
               'limitations': [
                   'Frozen full-context task feasibility is not evidence of memory-model generalization.',
                   'Historical task prompts are preserved; facts are concatenated, not replayed as fact/reply turns.',
                   'Every QA is independent, even when its canonical Episode contains multiple questions.',
                   'Legacy unique-color metrics are auxiliary; final_answer_accuracy uses the shared answer contract.',
                   'Canonical evidence coverage does not judge alternative sufficient supports.',
                   'Subset selection does not guarantee answer balance.',
               ]}
    write_json(output / 'summary.json', summary)
    print(json.dumps(summary), flush=True)
    return summary


def full_context_baseline(pilot, samples):
    """The original runner full-context generation and scoring, unchanged."""
    import torch

    with torch.no_grad():
        predictions = []
        for sample in samples:
            for qa in sample['questions']:
                content = '\n'.join(sample['facts'])+'\n'+qa['question']
                text = pilot.tokenizer.apply_chat_template([{'role':'user','content':content}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = torch.tensor([pilot.ids(text)], device=pilot.device)
                out = pilot.base.generate(ids, attention_mask=torch.ones_like(ids),max_new_tokens=18, do_sample=False,
                                          pad_token_id=pilot.eos, eos_token_id=pilot.eos)
                toks = out[0, ids.shape[1]:].tolist()
                predictions.append({'text': pilot.tokenizer.decode(toks, skip_special_tokens=True),
                                    'completed': pilot.eos in toks, 'target': qa['target'],
                                    'color': qa['color'], 'entity': qa['entity']})
        return {**score(predictions), 'predictions': predictions}


def _validate_common(config, supported):
    unknown = set(config) - supported
    if unknown:
        raise ValueError(f'unsupported baseline configuration keys: {sorted(unknown)}')
    if not config.get('data') or not config.get('out'):
        raise ValueError('baseline requires data and out')
    if not config.get('validate_only', False) and not config.get('model'):
        raise ValueError('baseline inference requires an explicit resolved model path')
    for key in ('validate_only', 'no_system_prompt', 'diagnostics'):
        if key in config and type(config[key]) is not bool:
            raise ValueError(f'{key} must be boolean')
    if 'seed' in config and type(config['seed']) is not int:
        raise ValueError('seed must be an integer')
    for key in ('splits', 'conditions'):
        if key in config and (not isinstance(config[key], list) or not config[key] or
                              not all(isinstance(value, str) for value in config[key])):
            raise ValueError(f'{key} must be a nonempty list of strings')


def _probe_options(config, kind):
    supported = {'baseline', 'model', 'data', 'out', 'root', 'experiment_root', 'splits',
                 'conditions', 'device', 'batch_size', 'max_new_tokens', 'max_tokens',
                 'seed', 'validate_only'}
    supported |= ({'no_system_prompt', 'max_per_split_hop'} if kind == 'hops'
                  else {'eval_size'} if kind == 'generic' else {'max_worlds_per_family'})
    _validate_common(config, supported)
    defaults = {'model': None, 'splits': ['validation', 'test_entities', 'test_templates'] if kind == 'hops' else ['validation'],
                'conditions': ['full_context', 'query_only'], 'device': 'cuda:0', 'batch_size': 8,
                'max_new_tokens': 32 if kind == 'hops' else 64 if kind == 'generic' else 160,
                'seed': 17, 'validate_only': False,
                'no_system_prompt': False, 'max_per_split_hop': None, 'max_worlds_per_family': 0, 'eval_size': 0}
    options = {**defaults, **config}
    if 'max_tokens' in config:
        if 'max_new_tokens' in config and config['max_tokens'] != config['max_new_tokens']:
            raise ValueError('max_tokens and max_new_tokens disagree')
        options['max_new_tokens'] = config['max_tokens']
    for key in ('batch_size', 'max_new_tokens'):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if set(options['conditions']) - {'full_context', 'query_only'}:
        raise ValueError('baseline conditions must be full_context and/or query_only')
    options['data'], options['out'] = Path(options['data']).resolve(), Path(options['out']).resolve()
    if options['model'] is not None:
        options['model'] = Path(options['model']).resolve()
    declared_root = config.get('experiment_root', config.get('root'))
    if declared_root is None:
        paths = [str(options['data'].parent), str(options['out'].parent)]
        if options['model'] is not None:
            paths.append(str(options['model'].parent))
        try:
            declared_root = os.path.commonpath(paths)
        except ValueError:
            declared_root = options['data'].parent
    # Package config already resolves each path. This common root is legacy
    # provenance metadata only, not a new containment restriction.
    options['root'] = Path(declared_root).resolve()
    return SimpleNamespace(**options)


def _run_legacy_full_context(config):
    supported = {'baseline', 'model', 'data', 'out', 'root', 'experiment_root', 'splits',
                 'device', 'seed', 'validate_only', 'eval_size', 'input_mode', 'writer_bundle',
                 'score_mode', 'temperature', 'gate_policy', 'diagnostics', 'max_tokens', 'max_new_tokens'}
    _validate_common(config, supported)
    if any(config[key] != 18 for key in ('max_tokens', 'max_new_tokens') if key in config):
        raise ValueError('legacy_full_context preserves the historical 18-token limit')
    data_path, output = Path(config['data']).resolve(), Path(config['out']).resolve()
    if output.exists():
        raise FileExistsError('Use a new baseline output directory')
    samples = load_episodes(data_path, config.get('splits', ['validation', 'test']))
    if any(sample['episode_format'] != 'legacy_color' for sample in samples):
        raise ValueError('legacy_full_context expects the legacy color episode format')
    grouped = defaultdict(list)
    for sample in samples:
        grouped[sample['split']].append(sample)
    limit = config.get('eval_size', 0)
    if type(limit) is not int or limit < 0:
        raise ValueError('eval_size must be a nonnegative integer')
    if limit:
        grouped = {split: selected[:limit] for split, selected in grouped.items()}
    manifest = {'baseline': 'legacy_full_context', 'data': str(data_path),
                'scoring_version': LEGACY_SCORING_VERSION,
                'generation_protocol_version': LEGACY_GENERATION_PROTOCOL_VERSION,
                'answer_contract': 'legacy_sentence_color',
                'data_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
                'selected_episode_ids': [sample['id'] for selected in grouped.values() for sample in selected],
                'expected_generations': sum(len(sample['questions']) for selected in grouped.values() for sample in selected),
                'model': config.get('model'), 'max_new_tokens': 18, 'do_sample': False,
                'pad_policy': 'pad_token_id equals eos_token_id, as in the legacy runner',
                'generation_config_policy': 'unchanged legacy generate call; model-config warnings may remain',
                'system_prompt': None, 'thinking_enabled': False,
                'status': 'validated' if config.get('validate_only', False) else 'starting'}
    output.mkdir(parents=True)
    write_json(output / 'manifest.json', manifest)
    if config.get('validate_only', False):
        return {**manifest, 'model_loaded': False, 'out': str(output)}
    from ..model.pilot import Pilot
    pilot = Pilot(config['model'], config.get('device', 'cuda:0'), config.get('input_mode', 'recompose'),
                  config.get('seed', 17), config.get('writer_bundle'), config.get('score_mode', 'scaled_dot'),
                  config.get('temperature', 1.0), config.get('gate_policy', 'learned'), config.get('diagnostics', False))
    pilot.eval().requires_grad_(False)
    by_split = {split: full_context_baseline(pilot, selected) for split, selected in grouped.items()}
    result = {'status': 'complete', 'baseline': 'legacy_full_context',
              'scoring_version': LEGACY_SCORING_VERSION,
              'generation_protocol_version': LEGACY_GENERATION_PROTOCOL_VERSION,
              'metrics_by_split': by_split}
    write_json(output / 'summary.json', result)
    manifest['status'] = 'complete'
    write_json(output / 'manifest.json', manifest)
    return result


def run_baseline(config: dict) -> dict:
    """Run legacy_full_context, hops, mixed, or generic from resolved flat config.

    No argument parsing occurs here. validate_only performs dataset selection
    and artifact preparation without importing Torch or loading a model.
    """
    kind = config.get('baseline')
    if kind == 'legacy_full_context':
        return _run_legacy_full_context(config)
    if kind in ('hops', 'mixed', 'generic'):
        return run_probe(_probe_options(config, kind), kind)
    raise ValueError('baseline must be legacy_full_context, hops, mixed, or generic')
