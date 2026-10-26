"""Frozen full-context/query-only feasibility for mixed tasks and output styles.

Each example is an independent prompt. Only facts and question are visible to
the model; targets, oracle programs, and support labels are scoring metadata.
This is a task-feasibility baseline, not a match to the memory model's full
sequence of separate fact turns and generated acknowledgments.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

from ._hop_baseline import (MODEL_ID, MODEL_SHA256, REVISION, extract_reply,
                                file_sha256, write_json)

CONDITIONS = ('full_context', 'query_only')


def normalize_value(value):
    return ' '.join(value.casefold().split())


def parse_final_answer(text, prefix='Answer:'):
    """One explicit marker on the last nonempty line; no cross-line matching."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    marker = re.compile(r'^[ \t]*' + re.escape(prefix), re.IGNORECASE)
    if not lines or sum(bool(marker.match(line)) for line in lines) != 1:
        return None
    match = re.fullmatch(re.escape(prefix) + r'[ \t]*(\S(?:[^\r\n]*\S)?)[ \t]*',
                         lines[-1], flags=re.IGNORECASE)
    return match[1].strip() if match else None


def score_reply(text, example, completed):
    prefix = example.get('final_answer_prefix', 'Answer:')
    parsed = parse_final_answer(text, prefix)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    output_style = example.get('output_style', 'answer_only')
    result = {
        'parsed_final_answer': parsed,
        'final_answer_correct': parsed is not None and normalize_value(parsed) == normalize_value(example['answer']),
        'final_answer_format_valid': parsed is not None,
        'strict_normalized_reply_match': normalize_value(text) == normalize_value(example.get('target', prefix+' '+example['answer'])),
        'eos_complete': bool(completed),
        'answer_only_one_line': len(lines) == 1 and parsed is not None if output_style == 'answer_only' else None,
        'evidence': None,
    }
    indices = example.get('supporting_fact_indices', example.get('required_fact_indices'))
    if output_style == 'evidence_then_answer' and indices is not None:
        expected = [example['facts'][index] for index in indices]
        observed = lines[:-1] if parsed is not None else lines
        observed = [line for line in observed if line.casefold() != 'evidence:']
        overlap = sum((Counter(observed) & Counter(expected)).values())
        result['evidence'] = {
            'expected_canonical_sentences': len(expected), 'observed_lines': len(observed),
            'canonical_support_precision': overlap/len(observed) if observed else 0.0,
            'canonical_support_recall': overlap/len(expected) if expected else None,
            'all_observed_lines_are_verbatim_input_facts': bool(observed) and all(line in example['facts'] for line in observed),
            'canonical_support_exact_in_input_order': observed == expected,
            'scope': 'canonical copy/coverage only; alternative sufficient supports require the task oracle',
        }
    return result


def validate_dataset(document):
    examples = document.get('examples') if isinstance(document, dict) else None
    if not isinstance(examples, list) or not examples:
        raise ValueError('Dataset requires a nonempty examples list')
    ids, worlds, counts = set(), {}, Counter()
    for example in examples:
        for key in ('id', 'world_id', 'split', 'family', 'question', 'answer', 'output_style'):
            if not isinstance(example.get(key), str) or not example[key].strip():
                raise ValueError('Example requires a nonempty string: '+key)
        if example['id'] in ids:
            raise ValueError('Duplicate example id: '+example['id'])
        ids.add(example['id'])
        if '\n' in example['answer'] or '\r' in example['answer']:
            raise ValueError('Answer must be a single-line typed value')
        facts = example.get('facts')
        if (not isinstance(facts, list) or not facts or
                not all(isinstance(fact, str) and fact.strip() and '\n' not in fact and '\r' not in fact for fact in facts)):
            raise ValueError('facts must be a nonempty ordered list of single-line sentences')
        prefix = example.get('final_answer_prefix', 'Answer:')
        if not isinstance(prefix, str) or not prefix.strip() or '\n' in prefix or '\r' in prefix:
            raise ValueError('final_answer_prefix must be a nonempty single-line marker')
        target = example.get('target', prefix+' '+example['answer'])
        target_answer = parse_final_answer(target, prefix) if isinstance(target, str) else None
        if target_answer is None or normalize_value(target_answer) != normalize_value(example['answer']):
            raise ValueError('Target final answer disagrees with the scoring answer')
        choices = example.get('allowed_answers')
        if choices is not None:
            if (not isinstance(choices, list) or not choices or
                    not all(isinstance(value, str) and value.strip() and '\n' not in value and '\r' not in value for value in choices) or
                    len({normalize_value(value) for value in choices}) != len(choices) or
                    normalize_value(example['answer']) not in {normalize_value(value) for value in choices}):
                raise ValueError('allowed_answers must contain distinct typed values including the answer')
        indices = example.get('supporting_fact_indices', example.get('required_fact_indices'))
        if indices is not None and (not isinstance(indices, list) or len(set(indices)) != len(indices) or
                                    not all(type(index) is int and 0 <= index < len(facts) for index in indices)):
            raise ValueError('Invalid supporting fact indices')
        key = (example['split'], example['family'], example['world_id'])
        if key in worlds and worlds[key] != facts:
            raise ValueError('Paired examples in one world must have the same ordered fact input')
        worlds[key] = list(facts)
        counts[(example['split'], example['family'], example['output_style'])] += 1
    return {'n_examples': len(examples), 'n_split_family_worlds': len(worlds),
            'counts': [{'split': split, 'family': family, 'output_style': style, 'n': n}
                       for (split, family, style), n in sorted(counts.items())],
            'unique_ids': True, 'paired_world_fact_inputs_match': True,
            'graph_oracle_and_split_semantics': 'validated by the independent mixed-task generator, not inferred by this baseline'}


def select_examples(examples, splits, max_worlds_per_family=0):
    """Select whole worlds; never truncate their paired styles or QA examples."""
    if max_worlds_per_family < 0:
        raise ValueError('max-worlds-per-family must be nonnegative; zero means all')
    missing = set(splits) - {example['split'] for example in examples}
    if missing:
        raise ValueError('Requested splits not found: '+', '.join(sorted(missing)))
    groups = defaultdict(list)
    for example in examples:
        if example['split'] in splits:
            groups[(example['split'], example['family'], example['world_id'])].append(example)
    counts, selected = Counter(), []
    for (split, family, world_id), members in sorted(groups.items()):
        key = (split, family)
        if max_worlds_per_family and counts[key] >= max_worlds_per_family:
            continue
        counts[key] += 1
        selected.extend(sorted(members, key=lambda ex: (ex.get('episode_id', ''), ex.get('qa_index', 0), ex['id'])))
    if not selected:
        raise ValueError('No selected examples')
    return selected


def build_messages(example, condition):
    if condition not in CONDITIONS:
        raise ValueError('Unknown baseline condition')
    content = example['question']
    if condition == 'full_context':
        content = 'Facts:\n'+'\n'.join(example['facts'])+'\n\n'+content
    # Match the Pilot's role/template settings, while keeping this an explicitly
    # different full-context feasibility task rather than a turn-history replay.
    return [{'role': 'user', 'content': content}]


def aggregate(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[(row['condition'], row['split'], row['family'], row['output_style'])].append(row)
    summaries = []
    for (condition, split, family, style), rows in sorted(grouped.items()):
        n = len(rows)
        evidence = [row['scores']['evidence'] for row in rows if row['scores']['evidence'] is not None]
        summaries.append({
            'condition': condition, 'split': split, 'family': family, 'output_style': style,
            'n_questions': n, 'n_worlds': len({row['world_id'] for row in rows}),
            'final_answer_correct': sum(row['scores']['final_answer_correct'] for row in rows),
            'final_answer_accuracy': sum(row['scores']['final_answer_correct'] for row in rows)/n,
            'final_answer_format_rate': sum(row['scores']['final_answer_format_valid'] for row in rows)/n,
            'strict_normalized_reply_accuracy': sum(row['scores']['strict_normalized_reply_match'] for row in rows)/n,
            'eos_completion_rate': sum(row['scores']['eos_complete'] for row in rows)/n,
            'answer_counts': dict(sorted(Counter(row['answer'] for row in rows).items())),
            'evidence_canonical_exact_rate': sum(item['canonical_support_exact_in_input_order'] for item in evidence)/len(evidence) if evidence else None,
            'evidence_canonical_recall_mean': sum(item['canonical_support_recall'] for item in evidence)/len(evidence) if evidence and all(item['canonical_support_recall'] is not None for item in evidence) else None,
        })
    return summaries


def run(args):
    """Run with a validated options namespace supplied by the package adapter."""
    if args.batch_size <= 0 or args.max_new_tokens <= 0 or args.max_worlds_per_family < 0:
        raise ValueError('Invalid batch, output-token, or world-count limit')
    if len(set(args.splits)) != len(args.splits) or len(set(args.conditions)) != len(args.conditions):
        raise ValueError('Duplicate splits or conditions')
    root, data_path, output = args.root.resolve(), args.data.resolve(), args.out.resolve()
    if output.exists():
        raise ValueError('Output must be a new directory')
    document = json.loads(data_path.read_text(encoding='utf-8'))
    validation = validate_dataset(document)
    examples = select_examples(document['examples'], args.splits, args.max_worlds_per_family)
    source = Path(__file__).resolve().parent
    source_files = ('_mixed_baseline.py', '_hop_baseline.py', 'baselines.py')
    manifest = {
        'protocol': 'frozen_qwen3_06b_mixed_feasibility_v1', 'status': 'validated' if args.validate_only else 'starting',
        'data': str(data_path), 'data_sha256': file_sha256(data_path),
        'schema_version': document.get('schema_version'), 'dataset_validation': validation,
        'source_sha256': {name: file_sha256(source/name) for name in source_files},
        'selected_example_ids': [example['id'] for example in examples],
        'selected_count': len(examples), 'selected_splits': args.splits,
        'max_worlds_per_family': args.max_worlds_per_family,
        'selection_policy': 'whole worlds with every paired style and QA preserved',
        'conditions': args.conditions, 'expected_generations': len(examples)*len(args.conditions),
        'model_visible_fields': ['facts (full_context only)', 'question'],
        'system_prompt': None, 'chat_roles': ['user'], 'thinking_enabled': False,
        'targets_or_support_labels_in_model_prompt': False,
        'independent_examples_no_cross_question_history': True,
        'scope': 'frozen full-context task feasibility, not matched sequential fact/reply/history prompts',
        'training': False, 'memory_module_loaded': False,
        'decode': {'do_sample': False, 'batch_size': args.batch_size, 'max_new_tokens': args.max_new_tokens,
                   'seed': args.seed, 'padding_side': 'left', 'response_slice': 'after common padded prompt width'},
        'answer_scoring': 'unique explicit Answer marker on the last nonempty line; casefold/whitespace normalization only',
    }
    output.mkdir(parents=True)
    snapshot = output/'source_snapshot'; snapshot.mkdir()
    for name in source_files:
        shutil.copyfile(source/name, snapshot/name)
        if file_sha256(snapshot/name) != manifest['source_sha256'][name]:
            raise RuntimeError('Source changed while creating the diagnostic snapshot')
    write_json(output/'manifest.json', manifest)
    if args.validate_only:
        print(json.dumps({'status': 'validated', 'selected_examples': len(examples),
                          'expected_generations': manifest['expected_generations'], 'model_loaded': False,
                          'out': str(output)}), flush=True)
        return {'status': 'validated', 'selected_examples': len(examples), 'expected_generations': manifest['expected_generations'], 'model_loaded': False, 'out': str(output)}

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    model_path = (args.model or root/'models/Qwen3-0.6B').resolve()
    actual_sha = file_sha256(model_path/'model.safetensors')
    if actual_sha != MODEL_SHA256:
        raise ValueError('Weights differ from the fixed Qwen3-0.6B revision')
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = 'left'
    if tokenizer.eos_token_id != 151645 or tokenizer.pad_token_id != 151643:
        raise ValueError('Unexpected fixed tokenizer EOS/padding identity')
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
                                                torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    model.to(args.device).eval().requires_grad_(False)
    if model.config.hidden_size != 1024 or model.config.num_hidden_layers != 28:
        raise ValueError('Unexpected frozen backbone dimensions')
    manifest['model'] = {
        'id': MODEL_ID, 'revision': REVISION, 'path': str(model_path), 'weights_sha256': actual_sha,
        'hidden_size': model.config.hidden_size, 'layers': model.config.num_hidden_layers,
        'device': args.device, 'torch': torch.__version__, 'transformers': transformers.__version__,
        'dtype': 'bfloat16', 'attn_implementation': 'sdpa',
        'tokenizer_config_sha256': file_sha256(model_path/'tokenizer_config.json'),
        'tokenizer_json_sha256': file_sha256(model_path/'tokenizer.json'),
    }
    manifest['runtime'] = {'deterministic_algorithms': True, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                           'num_threads': 4, 'cuda_matmul_allow_tf32': True}
    write_json(output/'manifest.json', manifest)
    config = GenerationConfig(do_sample=False, max_new_tokens=args.max_new_tokens,
                              eos_token_id=tokenizer.eos_token_id,
                              pad_token_id=tokenizer.pad_token_id, use_cache=True)
    records, started = [], time.monotonic()
    with torch.inference_mode(), (output/'predictions.jsonl').open('w', encoding='utf-8') as stream:
        for condition in args.conditions:
            for offset in range(0, len(examples), args.batch_size):
                batch = examples[offset:offset+args.batch_size]
                prompts = [tokenizer.apply_chat_template(build_messages(ex, condition), tokenize=False,
                                                         add_generation_prompt=True, enable_thinking=False) for ex in batch]
                inputs = tokenizer(prompts, return_tensors='pt', padding=True, truncation=False,
                                   add_special_tokens=False)
                width = inputs['input_ids'].shape[1]
                if width+args.max_new_tokens > model.config.max_position_embeddings:
                    raise ValueError('Prompt exceeds context length; truncation is forbidden')
                prompt_ids = [row[mask.bool()].tolist() for row, mask in zip(inputs['input_ids'], inputs['attention_mask'])]
                device_inputs = {key: value.to(args.device) for key, value in inputs.items()}
                sequences = model.generate(**device_inputs, generation_config=config)
                for ex, prompt, ids, sequence in zip(batch, prompts, prompt_ids, sequences.detach().cpu().tolist()):
                    reply_ids, completed, through_eos = extract_reply(sequence, width, tokenizer.eos_token_id)
                    text = tokenizer.decode(reply_ids, skip_special_tokens=True)
                    record = {
                        'id': ex['id'], 'world_id': ex['world_id'], 'episode_id': ex.get('episode_id'),
                        'qa_index': ex.get('qa_index'), 'split': ex['split'], 'family': ex['family'],
                        'output_style': ex['output_style'], 'answer_type': ex.get('answer_type'),
                        'answer': ex['answer'], 'condition': condition,
                        'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                        'prompt_token_ids': ids, 'prompt_tokens': len(ids), 'batch_padded_prompt_width': width,
                        'reply_token_ids': reply_ids, 'generated_through_eos_ids': through_eos,
                        'reply': text, 'reply_tokens': len(reply_ids), 'completed': completed,
                        'scores': score_reply(text, ex, completed),
                    }
                    records.append(record)
                    stream.write(json.dumps(record, ensure_ascii=False)+'\n')
                stream.flush()
                print(json.dumps({'condition': condition, 'completed_examples': offset+len(batch),
                                  'total_examples': len(examples), 'elapsed_seconds': round(time.monotonic()-started, 3)}), flush=True)
                del sequences, device_inputs
    manifest['status'] = 'complete'; manifest['elapsed_seconds'] = round(time.monotonic()-started, 3)
    write_json(output/'manifest.json', manifest)
    summary = {'status': 'complete', 'protocol': manifest['protocol'],
               'data_sha256': manifest['data_sha256'], 'model': manifest['model'],
               'n_generations': len(records), 'elapsed_seconds': manifest['elapsed_seconds'],
               'metrics_by_condition_split_family_style': aggregate(records),
               'limitations': [
                   'Frozen full-context solvability is not evidence of memory-model generalization.',
                   'No system role is used, but facts are concatenated rather than replayed as fact/reply turns.',
                   'Every QA is independent; even questions sharing a world have no shared cache or memory.',
                   'Canonical evidence coverage does not judge alternative sufficient supports.',
                   'Whole-world subsampling preserves paired styles/questions but does not guarantee answer balance.',
               ]}
    write_json(output/'summary.json', summary)
    print(json.dumps(summary), flush=True)
    return summary
