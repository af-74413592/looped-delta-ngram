"""Standalone frozen Qwen3-0.6B hop baselines; no memory module or training.

Input is a JSON object with an examples list. Each independent example has:
id, split, hop (1/2/3), world_id, facts (list[str]), question, answer, and
allowed_answers. Optional target_entity, required_fact_indices, and metadata
are scoring/provenance data only. The only model-visible example fields are
facts (full_context only) and question. Official dataset generation is external.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import time

MODEL_ID = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
MODEL_SHA256 = 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
SYSTEM_PROMPT = 'Use only the stated facts. Answer with one color word.'
CONDITIONS = ('full_context', 'query_only')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                          encoding='utf-8')


def normalized_answer(text):
    """Case/whitespace normalization only; punctuation still breaks exact match."""
    return ' '.join(text.strip().casefold().split())


def answer_words(text, allowed_answers):
    pattern = r'(?<!\w)(?:' + '|'.join(re.escape(word) for word in allowed_answers) + r')(?!\w)'
    return re.findall(pattern, text.casefold())


def score_reply(text, answer, allowed_answers, completed):
    found = answer_words(text, allowed_answers)
    unique = sorted(set(found))
    return {'unique_color_correct': len(unique) == 1 and unique[0] == answer,
            'strict_normalized_exact': normalized_answer(text) == normalized_answer(answer),
            'eos_complete': bool(completed), 'mentioned_colors': unique,
            'color_mentions': found}


def validate_dataset(document):
    if not isinstance(document, dict) or not isinstance(document.get('examples'), list):
        raise ValueError('Dataset must be an object containing examples: list')
    examples = document['examples']
    if not examples:
        raise ValueError('Dataset examples must be nonempty')
    seen_ids, world_facts = set(), {}
    counts = Counter()
    for example in examples:
        for key in ('id', 'split', 'world_id', 'question', 'answer'):
            if not isinstance(example.get(key), str) or not example[key].strip():
                raise ValueError('Example requires a nonempty string: ' + key)
        if example['id'] in seen_ids:
            raise ValueError('Duplicate example id: ' + example['id'])
        seen_ids.add(example['id'])
        if type(example.get('hop')) is not int or example['hop'] not in (1, 2, 3):
            raise ValueError('hop must be integer 1, 2, or 3')
        facts = example.get('facts')
        if (not isinstance(facts, list) or not facts or
                not all(isinstance(fact, str) and fact.strip() for fact in facts)):
            raise ValueError('facts must be a nonempty list of nonempty strings')
        if len(facts) != len(set(facts)):
            raise ValueError('Duplicate fact in ' + example['id'])
        choices = example.get('allowed_answers')
        if (not isinstance(choices, list) or len(choices) != 4 or
                not all(isinstance(choice, str) and re.fullmatch(r'[a-z]+', choice) for choice in choices) or
                len(set(choices)) != 4):
            raise ValueError('allowed_answers must have four unique lowercase color words')
        if example['answer'] not in choices:
            raise ValueError('answer must be one of allowed_answers')
        if answer_words(example['question'], choices):
            raise ValueError('A candidate color occurs in the question: ' + example['id'])
        indices = example.get('required_fact_indices')
        if indices is not None and (not isinstance(indices, list) or len(indices) != example['hop'] or
                                    len(set(indices)) != len(indices) or
                                    not all(type(index) is int and 0 <= index < len(facts) for index in indices)):
            raise ValueError('required_fact_indices must select exactly hop distinct valid facts')
        world_key = (example['split'], example['hop'], example['world_id'])
        signature = tuple(sorted(facts))
        if world_key in world_facts and signature != world_facts[world_key]:
            raise ValueError('The same world id has inconsistent facts')
        world_facts[world_key] = signature
        counts[(example['split'], example['hop'])] += 1
    return {'n_examples': len(examples), 'n_split_hop_worlds': len(world_facts),
            'split_hop_counts': [{'split': split, 'hop': hop, 'n': count}
                                 for (split, hop), count in sorted(counts.items())],
            'unique_ids': True, 'no_candidate_color_in_questions': True,
            'same_world_facts_consistent': True,
            'graph_semantics_and_split_disjointness': 'owned by the external dataset generator; not inferred from prose'}


def select_examples(examples, splits, max_per_split_hop=None):
    available = {example['split'] for example in examples}
    missing = set(splits) - available
    if missing:
        raise ValueError('Requested splits not found: ' + ', '.join(sorted(missing)))
    selected, counts = [], Counter()
    for example in sorted(examples, key=lambda item: (item['split'], item['hop'], item['id'])):
        key = (example['split'], example['hop'])
        if example['split'] not in splits:
            continue
        if max_per_split_hop is None or counts[key] < max_per_split_hop:
            selected.append(example)
            counts[key] += 1
    if not selected:
        raise ValueError('No selected examples')
    return selected


def build_messages(example, condition, include_system=True):
    if condition not in CONDITIONS:
        raise ValueError('Unknown baseline condition')
    content = example['question']
    if condition == 'full_context':
        content = 'Facts:\n' + '\n'.join(example['facts']) + '\n\n' + content
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}] if include_system else []
    return messages + [{'role': 'user', 'content': content}]


def extract_reply(sequence_ids, padded_prompt_width, eos_id):
    """HF decoder-only generate returns the entire padded input before new IDs."""
    generated = list(sequence_ids[padded_prompt_width:])
    if eos_id in generated:
        terminal = generated.index(eos_id)
        return generated[:terminal], True, generated[:terminal + 1]
    return generated, False, generated


def aggregate(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[(record['condition'], record['split'], record['hop'])].append(record)
    output = []
    for (condition, split, hop), rows in sorted(grouped.items()):
        worlds = defaultdict(list)
        for row in rows:
            worlds[row['world_id']].append(row)
        output.append({'condition': condition, 'split': split, 'hop': hop,
                       'n_questions': len(rows), 'n_worlds': len(worlds),
                       'unique_color_correct': sum(r['scores']['unique_color_correct'] for r in rows),
                       'unique_color_accuracy': sum(r['scores']['unique_color_correct'] for r in rows) / len(rows),
                       'strict_normalized_exact': sum(r['scores']['strict_normalized_exact'] for r in rows),
                       'strict_normalized_exact_accuracy': sum(r['scores']['strict_normalized_exact'] for r in rows) / len(rows),
                       'eos_complete': sum(r['scores']['eos_complete'] for r in rows),
                       'eos_completion_rate': sum(r['scores']['eos_complete'] for r in rows) / len(rows),
                       'world_all_questions_color_correct': sum(all(r['scores']['unique_color_correct'] for r in world)
                                                               for world in worlds.values()),
                       'answer_counts': dict(sorted(Counter(r['answer'] for r in rows).items()))})
    return output


def run(args):
    """Run with a validated options namespace supplied by the package adapter."""
    if args.batch_size <= 0 or args.max_new_tokens <= 0:
        raise ValueError('batch-size and max-new-tokens must be positive')
    if args.max_per_split_hop is not None and args.max_per_split_hop <= 0:
        raise ValueError('max-per-split-hop must be positive')
    if len(args.conditions) != len(set(args.conditions)) or len(args.splits) != len(set(args.splits)):
        raise ValueError('Duplicate conditions or splits')
    root, data_path, output = args.root.resolve(), args.data.resolve(), args.out.resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory')
    document = json.loads(data_path.read_text(encoding='utf-8'))
    validation = validate_dataset(document)
    examples = select_examples(document['examples'], args.splits, args.max_per_split_hop)
    manifest = {'protocol': 'frozen_qwen3_06b_hop_baseline_v1',
                'status': 'validated' if args.validate_only else 'starting',
                'root': str(root), 'data': str(data_path), 'data_sha256': file_sha256(data_path),
                'dataset_metadata': {key: value for key, value in document.items() if key not in ('examples', 'worlds')},
                'script_sha256': file_sha256(Path(__file__)), 'dataset_validation': validation,
                'selected_example_ids': [example['id'] for example in examples],
                'selected_count': len(examples), 'conditions': args.conditions,
                'selected_splits': args.splits, 'max_per_split_hop': args.max_per_split_hop,
                'expected_generations': len(examples) * len(args.conditions),
                'system_prompt': None if args.no_system_prompt else SYSTEM_PROMPT, 'thinking_enabled': False,
                'prompt_comparison_scope': 'task feasibility; not a strictly matched prompt comparison with the existing Pilot',
                'answer_used_in_model_prompt': False, 'teacher_targets_for_training': False,
                'training': False, 'memory_module_loaded': False,
                'decode': {'do_sample': False, 'batch_size': args.batch_size,
                           'max_new_tokens': args.max_new_tokens, 'seed': args.seed,
                           'padding_side': 'left', 'response_slice': 'after common padded prompt width'},
                'graph_and_split_validation_scope': validation['graph_semantics_and_split_disjointness']}
    output.mkdir(parents=True)
    write_json(output / 'manifest.json', manifest)
    if args.validate_only:
        # No torch/transformers import, model load, or device access on this path.
        print(json.dumps({'status': 'validated', 'selected_examples': len(examples),
                          'expected_generations': manifest['expected_generations'],
                          'model_loaded': False, 'out': str(output)}), flush=True)
        return {'status': 'validated', 'selected_examples': len(examples), 'expected_generations': manifest['expected_generations'], 'model_loaded': False, 'out': str(output)}

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    model_path = (args.model or root / 'models/Qwen3-0.6B').resolve()
    actual_sha = file_sha256(model_path / 'model.safetensors')
    if actual_sha != MODEL_SHA256:
        raise ValueError('Weights do not match the fixed SAME Qwen3-0.6B revision')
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
    manifest['model'] = {'id': MODEL_ID, 'revision': REVISION, 'path': str(model_path),
                         'weights_sha256': actual_sha, 'hidden_size': model.config.hidden_size,
                         'layers': model.config.num_hidden_layers, 'device': args.device,
                         'torch': torch.__version__, 'transformers': transformers.__version__,
                         'dtype': 'bfloat16', 'attn_implementation': 'sdpa',
                         'eos_token_id': tokenizer.eos_token_id, 'pad_token_id': tokenizer.pad_token_id,
                         'tokenizer_config_sha256': file_sha256(model_path / 'tokenizer_config.json'),
                         'tokenizer_json_sha256': file_sha256(model_path / 'tokenizer.json')}
    manifest['runtime'] = {'deterministic_algorithms': True, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                           'num_threads': 4, 'cuda_matmul_allow_tf32': True}
    write_json(output / 'manifest.json', manifest)
    generation_config = GenerationConfig(do_sample=False, max_new_tokens=args.max_new_tokens,
                                          eos_token_id=tokenizer.eos_token_id,
                                          pad_token_id=tokenizer.pad_token_id, use_cache=True)
    records, started = [], time.monotonic()
    with torch.inference_mode(), (output / 'predictions.jsonl').open('w', encoding='utf-8') as stream:
        for condition in args.conditions:
            for offset in range(0, len(examples), args.batch_size):
                batch = examples[offset:offset + args.batch_size]
                prompts = [tokenizer.apply_chat_template(build_messages(example, condition, not args.no_system_prompt), tokenize=False,
                                                         add_generation_prompt=True, enable_thinking=False)
                           for example in batch]
                inputs = tokenizer(prompts, return_tensors='pt', padding=True, truncation=False,
                                   add_special_tokens=False)
                prompt_width = inputs['input_ids'].shape[1]
                if prompt_width + args.max_new_tokens > model.config.max_position_embeddings:
                    raise ValueError('Prompt exceeds context limit; truncation is forbidden')
                prompt_ids = [row[mask.bool()].tolist() for row, mask in
                              zip(inputs['input_ids'], inputs['attention_mask'])]
                padded_input_ids = inputs['input_ids'].tolist()
                device_inputs = {key: value.to(args.device) for key, value in inputs.items()}
                sequences = model.generate(**device_inputs, generation_config=generation_config)
                sequence_ids = sequences.detach().cpu().tolist()
                for example, prompt, input_ids, padded_ids, sequence in zip(batch, prompts, prompt_ids,
                                                                           padded_input_ids, sequence_ids):
                    if sequence[:prompt_width] != padded_ids:
                        raise AssertionError('Generation did not preserve the exact padded input prefix')
                    reply_ids, completed, through_eos = extract_reply(sequence, prompt_width, tokenizer.eos_token_id)
                    text = tokenizer.decode(reply_ids, skip_special_tokens=True)
                    record = {'id': example['id'], 'split': example['split'], 'hop': example['hop'],
                              'world_id': example['world_id'], 'condition': condition,
                              'answer': example['answer'], 'allowed_answers': example['allowed_answers'],
                              'target_entity': example.get('target_entity'),
                              'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                              'prompt_token_ids': input_ids, 'prompt_tokens': len(input_ids),
                              'batch_padded_prompt_width': prompt_width, 'reply_token_ids': reply_ids,
                              'generated_through_eos_ids': through_eos, 'reply': text,
                              'reply_tokens': len(reply_ids), 'completed': completed,
                              'pad_tokens_generated_before_eos': reply_ids.count(tokenizer.pad_token_id),
                              'scores': score_reply(text, example['answer'], example['allowed_answers'], completed)}
                    records.append(record)
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                stream.flush()
                print(json.dumps({'condition': condition, 'completed_examples': offset + len(batch),
                                  'total_examples': len(examples), 'elapsed_seconds': round(time.monotonic() - started, 3)}),
                      flush=True)
                del sequences, device_inputs
    manifest['status'] = 'complete'
    manifest['elapsed_seconds'] = round(time.monotonic() - started, 3)
    write_json(output / 'manifest.json', manifest)
    summary = {'status': 'complete', 'protocol': manifest['protocol'], 'data_sha256': manifest['data_sha256'],
               'model': manifest['model'], 'n_generations': len(records), 'elapsed_seconds': manifest['elapsed_seconds'],
               'metrics_by_condition_split_hop': aggregate(records),
               'limitations': ['This is frozen-backbone task feasibility, not memory-model generalization.',
                               'The default system instruction is not matched to the existing Pilot; --no-system-prompt is available.',
                               'Each example is an independent prompt; there is no cross-example state.',
                               'Graph correctness and disjointness are established by the dataset generator.']}
    write_json(output / 'summary.json', summary)
    print(json.dumps(summary), flush=True)
    return summary
