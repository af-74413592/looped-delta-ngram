"""Deterministic offline native DEV preparation for zero-shot expert calibration."""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from ...common import text
from ...compat.native_inputs import read_frozen_bundle
from .calibration import load_expert_dev
from .prepare import (
    _immutable_bytes,
    _positive,
    canonical,
    dependency_groups,
    file_sha,
    load_evaluation_records,
    native_tokenizer_contract,
    read_prepared,
)


def _load_external_worlds(path):
    source = Path(path)
    raw = source.read_bytes()
    if source.name.endswith('.gz'):
        raw = gzip.decompress(raw)
    decoded = raw.decode('utf8')
    stripped = decoded.lstrip()
    if stripped.startswith('['):
        worlds = json.loads(decoded)
    else:
        worlds = [json.loads(line) for line in decoded.splitlines() if line.strip()]
    if not isinstance(worlds, list) or not worlds:
        raise ValueError('external expert DEV worlds file must contain at least one world')
    return worlds


def _resolve_tokenizer_sha256(config, prepared_manifest, tokenizer_binding):
    prepared_tok = prepared_manifest.get('tokenizer', {})
    for filename in ('tokenizer.json', 'tokenizer_config.json'):
        expected_file = prepared_tok.get('files', {}).get(filename)
        actual_file = tokenizer_binding.get('files', {}).get(filename)
        if expected_file is not None and actual_file is not None and expected_file != actual_file:
            raise ValueError(f'expert DEV {filename} differs from the prepared manifest')
    expected = prepared_tok.get('files', {}).get('tokenizer.json')
    actual = tokenizer_binding.get('files', {}).get('tokenizer.json')
    if expected is not None:
        return expected
    if actual is not None:
        return actual
    for field in ('tokenizer_path', 'model_path'):
        candidate = config.get(field)
        if candidate and (Path(candidate) / 'tokenizer.json').is_file():
            return file_sha(Path(candidate) / 'tokenizer.json')
    explicit = config.get('tokenizer_sha256')
    if isinstance(explicit, str) and len(explicit) == 64:
        return explicit
    return prepared_tok.get('identity_sha256') or tokenizer_binding['identity_sha256']


def _tokenize_world_blocks(tokenizer, raw_blocks):
    if not isinstance(raw_blocks, list) or not raw_blocks:
        raise ValueError('every expert DEV world requires at least one raw source block')
    chunks = []
    spans_by_raw = []
    max_int32 = int(np.iinfo(np.int32).max)
    for raw_block in raw_blocks:
        ids = list(tokenizer.encode(text.canonical_source_text(raw_block), add_special_tokens=False))
        if any(type(token) is not int or token < 0 or token > max_int32 for token in ids):
            raise ValueError('native expert DEV source tokens must fit nonnegative int32')
        spans = []
        for start in range(0, len(ids), 128):
            piece = ids[start:start + 128]
            spans.append((len(chunks), len(piece)))
            chunks.append(piece)
        spans_by_raw.append(tuple(spans))
    if not chunks or chunks != text.tokenize_source_blocks(tokenizer, raw_blocks, max_block_tokens=128):
        raise ValueError('expert DEV source chunking differed from canonical native source tokenization')
    return chunks, spans_by_raw


def _support_raw_indices(world, question, spans_by_raw):
    raw_blocks = world['blocks']
    kind = question.get('kind')
    if kind not in ('memory', 'absent', 'common'):
        raise ValueError('expert DEV question kind must be memory, absent or common')
    supplied = question.get('support_block_indices')
    if kind != 'memory':
        if supplied:
            raise ValueError('non-memory expert DEV question cannot declare supporting source blocks')
        return []
    if supplied is not None:
        if (not isinstance(supplied, list) or not supplied or len(set(supplied)) != len(supplied)
                or any(type(index) is not int or not 0 <= index < len(raw_blocks) for index in supplied)):
            raise ValueError('expert DEV memory question has invalid support_block_indices')
        indices = list(supplied)
    else:
        recall = question.get('recall')
        if not isinstance(recall, list) or not recall:
            raise ValueError('expert DEV memory question requires support_block_indices or recall text')
        canonical_blocks = [text.canonical_source_text(block) for block in raw_blocks]
        indices = []
        for line in recall:
            target = text.canonical_source_text(line)
            matches = [index for index, block in enumerate(canonical_blocks) if block == target]
            if len(matches) != 1:
                raise ValueError('expert DEV memory recall line does not uniquely match one source block')
            indices.append(matches[0])
        indices = sorted(set(indices))
    if any(not spans_by_raw[index] for index in indices):
        raise ValueError('expert DEV supporting raw block produced zero tokens')
    return sorted(indices)


def _select_stratified(records, max_records):
    total = len(records)
    if max_records == total:
        return list(records)
    by_stratum = defaultdict(list)
    for record in records:
        by_stratum[record['stratum']].append(record)
    strata = sorted(by_stratum)
    quotas = {}
    remainders = []
    allocated = 0
    for stratum in strata:
        exact = max_records * len(by_stratum[stratum]) / total
        base = min(len(by_stratum[stratum]), int(exact))
        quotas[stratum] = base
        allocated += base
        remainders.append((exact - base, canonical([17, 'expert-dev-stratum', stratum]), stratum))
    for _, _, stratum in sorted(remainders, reverse=True):
        if allocated >= max_records:
            break
        if quotas[stratum] < len(by_stratum[stratum]):
            quotas[stratum] += 1
            allocated += 1
    selected = []
    for stratum in strata:
        selected.extend(by_stratum[stratum][:quotas[stratum]])
    if len(selected) != max_records:
        raise RuntimeError('stratified expert DEV selection missed requested record count')
    return selected


def prepare_expert_dev(config, out, *, prepared=None, tokenizer=None, dev_worlds=None, max_records=None):
    """Build an isolated, natively tokenized expert DEV JSON verified by load_expert_dev."""
    config = dict(config)
    if config.get('seed', 17) != 17 or type(config.get('seed', 17)) is not int or config.get('arm', 'R') != 'R':
        raise ValueError('native expert DEV preparation requires the R arm and seed 17')
    if max_records is not None:
        _positive('max_records', max_records)
    prepared_root = Path(prepared or config['prepared']).resolve()
    prepared_manifest = read_prepared(prepared_root)
    tok_cfg = dict(config)
    if not tok_cfg.get('tokenizer_path') and tok_cfg.get('model_path'):
        tok_cfg['tokenizer_path'] = tok_cfg['model_path']
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tok_cfg['tokenizer_path'], local_files_only=True, trust_remote_code=False)
    tokenizer_binding = native_tokenizer_contract(tokenizer, tok_cfg)
    prepared_tok = prepared_manifest.get('tokenizer', {})
    if (prepared_tok.get('eos_token_id') != tokenizer_binding['eos_token_id']
            or prepared_tok.get('vocabulary_sha256') != tokenizer_binding['vocabulary_sha256']
            or prepared_tok.get('chat_template') != tokenizer_binding['chat_template']):
        raise ValueError('expert DEV tokenizer vocabulary, chat_template or EOS differs from prepared data')
    tokenizer_sha256 = _resolve_tokenizer_sha256(tok_cfg, prepared_manifest, tokenizer_binding)
    eos = tokenizer_binding['eos_token_id']

    protected = prepared_manifest['protected_groups']
    forbidden_groups = set(protected['train']) | set(protected['test'])
    excluded_pairs = set()
    if 'val.json.gz' in prepared_manifest.get('files', {}):
        for row in load_evaluation_records(prepared_root, 'val'):
            excluded_pairs.add((row['world_id'], row['question_id']))
    if 'test.json.gz' in prepared_manifest.get('files', {}):
        for row in load_evaluation_records(prepared_root, 'test'):
            excluded_pairs.add((row['world_id'], row['question_id']))

    external_path = dev_worlds or config.get('dev_worlds')
    if external_path is not None:
        candidate_worlds = _load_external_worlds(external_path)
        source_mode = 'external_dev_worlds'
        source_sha256 = file_sha(external_path)
    else:
        bundle = read_frozen_bundle(config)
        for item in bundle['validation_plan']['items']:
            excluded_pairs.add((item['world_id'], item['question_id']))
        for item in bundle['test_plan']['items']:
            excluded_pairs.add((item['world_id'], item['question_id']))
        for entry in bundle['qa_entries']:
            for ref in entry['questions']:
                excluded_pairs.add((ref['world_id'], ref['question_id']))
        candidate_worlds = [world for world in bundle['worlds'] if world.get('split') in ('dev', 'val')]
        source_mode = 'frozen_bundle_non_evaluation_holdout'
        source_sha256 = bundle['receipt']['dataset_sha256']

    seen_worlds = set()
    seen_ids = set()
    records = []
    for world in candidate_worlds:
        wid = world.get('id')
        if not isinstance(wid, str) or not wid or wid in seen_worlds:
            raise ValueError('expert DEV candidate world IDs must be unique strings')
        seen_worlds.add(wid)
        if world.get('split') not in ('dev', 'val'):
            raise ValueError('expert DEV candidate worlds must belong to dev or val split')
        groups = dependency_groups(world)
        if groups & forbidden_groups:
            raise ValueError('expert DEV candidate world leaks TRAIN or TEST dependency groups')
        questions = [q for q in world.get('questions', []) if (wid, q.get('id')) not in excluded_pairs]
        if not questions:
            continue
        chunks, spans_by_raw = _tokenize_world_blocks(tokenizer, world['blocks'])
        dep_groups = sorted(groups - {world['group_id']})
        for question in questions:
            qid = question.get('id')
            if not isinstance(qid, str) or not qid:
                raise ValueError('expert DEV question lacks an identifier')
            record_id = f'{wid}::{qid}'
            if record_id in seen_ids:
                raise ValueError('duplicate expert DEV record identifier: ' + record_id)
            seen_ids.add(record_id)
            raw_support = _support_raw_indices(world, question, spans_by_raw)
            supported_positions = [
                [chunk_index, position]
                for raw_index in raw_support
                for chunk_index, length in spans_by_raw[raw_index]
                for position in range(length)
            ]
            prompt_text = text.question_prompt(tokenizer, question['question'], arm='R')
            encoded = text.encode_target(
                tokenizer, prompt_text, text.target_text(question, arm='R'),
                arm='R', eos_token_id=eos,
            )
            prompt_ids = list(encoded['prompt_ids'])
            records.append({
                'id': record_id,
                'world_id': wid,
                'question_id': qid,
                'family': world['family'],
                'kind': question['kind'],
                'stratum': f"{world['family']}/{question['kind']}",
                'group_id': world['group_id'],
                'dependency_group_ids': dep_groups,
                'source_blocks': chunks,
                'prompt_ids': prompt_ids,
                'query_positions': list(range(len(prompt_ids))),
                'supported_source_positions': supported_positions,
                'unclear_source_positions': [],
                'support_raw_block_indices': raw_support,
            })

    if not records:
        raise ValueError('no eligible isolated expert DEV questions remained after excluding TRAIN/VAL/TEST occurrences')
    records.sort(key=lambda item: (
        item['stratum'],
        canonical([17, 'expert-dev-record', item['id']]),
        item['id'],
    ))
    total_eligible = len(records)
    if max_records is not None:
        if max_records > total_eligible:
            raise ValueError(f'requested max_records={max_records} exceeds {total_eligible} eligible DEV records')
        records = _select_stratified(records, max_records)

    strata_counts = Counter(item['stratum'] for item in records)
    kind_counts = Counter(item['kind'] for item in records)
    payload = {
        'schema': 'qwen38_native_expert_dev',
        'split': 'dev',
        'arm': 'R',
        'seed': 17,
        'tokenizer_sha256': tokenizer_sha256,
        'prepared_sha256': file_sha(prepared_root / 'prepared.json'),
        'source_mode': source_mode,
        'source_sha256': source_sha256,
        'isolation': {
            'train_group_overlap': 0,
            'test_group_overlap': 0,
            'val_evaluation_question_overlap': 0,
            'test_evaluation_question_overlap': 0,
        },
        'summary': {
            'eligible_records': total_eligible,
            'selected_records': len(records),
            'unique_worlds': len({item['world_id'] for item in records}),
            'unique_groups': len({item['group_id'] for item in records}),
            'total_source_blocks': sum(len(item['source_blocks']) for item in records),
            'counts_by_kind': dict(sorted(kind_counts.items())),
            'counts_by_stratum': dict(sorted(strata_counts.items())),
        },
        'records': records,
    }
    out_path = Path(out).resolve()
    encoded_bytes = (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'
    ).encode('utf8')
    _immutable_bytes(out_path, encoded_bytes)
    verified = load_expert_dev(out_path, prepared=prepared_root, tokenizer_sha256=tokenizer_sha256)
    if len(verified) != len(records):
        raise RuntimeError('verified expert DEV record count differed after publication')
    return payload
