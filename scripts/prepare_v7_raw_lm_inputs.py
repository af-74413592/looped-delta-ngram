"""Freeze contiguous original documents for V7 predict-before-write raw LM.

Admission comes from the verified old natural corpus document groups. Whole
source-file hashes are checked before reading. Sampled pool gaps are never
joined, and validation/test document groups cannot enter raw training.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from prepare_v7_natural_40m import EntityMatcher, group_split, TOKENIZER_JSON_SHA256, POOL_TOKENIZER_IDENTITY
from prepare_v7_formal_worlds import role_for_group

SCHEMA = 'v7_raw_lm_inputs_v1'
EPISODE_SCHEMA = 'v7_raw_lm_episode_v1'


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def record(path):
    path = Path(path)
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': file_sha(path)}


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def prepare(admission_path, sources, tokenizer, exclusions_path, out, *,
            episode_tokens=2048, max_windows_per_document=4, validation_episodes=24, seed=17,
            tokenizer_path=None):
    if seed != 17 or episode_tokens < 1024 or episode_tokens % 512 or max_windows_per_document < 1:
        raise ValueError('raw LM requires seed17 and at least two complete 512-token blocks')
    if validation_episodes < 1:
        raise ValueError('a held-out raw validation cohort is required')
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    tokenizer_file = None if tokenizer_path is None else record(Path(tokenizer_path) / 'tokenizer.json')
    if tokenizer_file is not None and tokenizer_file['sha256'] != TOKENIZER_JSON_SHA256:
        raise ValueError('raw source tokenizer differs from the frozen Qwen vocabulary')
    admission = json.loads(Path(admission_path).read_text(encoding='utf-8'))
    if (admission.get('schema') != 'v7_raw_full_document_admission_v1'
            or admission.get('original_pool_metadata_and_segments_verified') is not True
            or admission.get('original_document_index_verified') is not True
            or admission.get('tokenizer_identity') != POOL_TOKENIZER_IDENTITY
            or admission.get('validation_token_file_read') is not False):
        raise ValueError('verified original document admission is required')
    if set(sources) != set(admission['source_token_files']):
        raise ValueError('all original natural source files must be supplied')
    input_files = {}
    for source, path in sources.items():
        actual, expected = record(path), admission['source_token_files'][source]
        if any(actual[key] != expected[key] for key in ('sha256', 'bytes')):
            raise ValueError('original source bytes differ: ' + source)
        input_files[source] = actual
    exclusions = json.loads(Path(exclusions_path).read_text(encoding='utf-8'))
    entities = exclusions.get('entities')
    if not isinstance(entities, list) or not entities or canonical(entities) != exclusions.get('entities_sha256'):
        raise ValueError('protected-entity source schema is missing or changed')
    matcher = EntityMatcher(entities)
    documents, splits = admission['documents'], {'train': [], 'val': []}
    seen_documents, seen_windows, rejected = set(), set(), Counter()
    for source, path in sorted(sources.items()):
        with Path(path).open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                identifier = row['id']
                if identifier not in documents:
                    continue
                allowed = documents[identifier]
                if identifier in seen_documents:
                    raise ValueError('duplicate admitted original document')
                seen_documents.add(identifier)
                # The final cross-source dedup index replaces original source
                # group IDs. Use that frozen identity, exactly as the old pool.
                group = allowed['group_id']
                split = group_split(group, seed)
                if (row.get('source') != source or allowed['source'] != source
                        or row.get('split') != 'train'
                        or allowed['split'] != split or row.get('tokenizer_identity') != admission['tokenizer_identity']):
                    raise ValueError('document provenance or original TRAIN tokenizer differs')
                tokens = row['token_ids']
                if (not isinstance(tokens, list) or any(type(token) is not int or token < 0 for token in tokens)
                        or len(tokens) != allowed.get('tokens') or canonical(tokens) != allowed.get('token_sha256')):
                    raise ValueError('original document tokens differ from final index')
                if split == 'test':
                    rejected['test_group'] += 1
                    continue
                if split == 'val' and role_for_group('val', group) != 'checkpoint_selection':
                    rejected['softcal_group'] += 1
                    continue
                starts = range(0, len(tokens) - episode_tokens + 1, episode_tokens)
                starts = sorted(starts, key=lambda start: canonical(['raw-window', seed, identifier, start]))
                kept = 0
                for start in starts:
                    ids = tokens[start:start + episode_tokens]
                    if matcher.match(tokenizer.decode(ids, skip_special_tokens=False)) is not None:
                        rejected['protected_entity_window'] += 1
                        continue
                    token_sha = canonical(ids)
                    if token_sha in seen_windows:
                        rejected['exact_duplicate_window'] += 1
                        continue
                    seen_windows.add(token_sha)
                    identity = f'{identifier}:{start}:{start + episode_tokens}'
                    splits[split].append({'schema': EPISODE_SCHEMA, 'id': 'v7:raw:' + canonical(identity),
                        'group_id': group, 'split': split, 'kind': 'document', 'source': source,
                        'articles': [{'id': identity, 'token_ids': ids}],
                        'origin': {'document_id': identifier, 'document_token_start': start,
                            'document_token_end': start + episode_tokens, 'source_file_sha256': input_files[source]['sha256'],
                            'original_source_group_id': row['group_id'], 'final_document_group_id': group,
                            'original_document_tokens_sha256': canonical(tokens), 'window_tokens_sha256': token_sha},
                        'metadata': {'data_role': 'formal_training' if split == 'train' else 'raw_validation',
                            'evaluation_role': 'training' if split == 'train' else 'checkpoint_selection',
                            'source_group_split': split, 'tokenizer_identity': admission['tokenizer_identity'],
                            'contiguous_original_tokens': True, 'bridged_pool_gaps': False,
                            'source_only_selection': True, 'protected_entities_absent': True}})
                    kept += 1
                    if kept == max_windows_per_document or split == 'val':
                        break
                if not kept:
                    rejected['document_without_eligible_window'] += 1
    if seen_documents != set(documents):
        raise ValueError('not every admitted document was found in its original frozen source')
    for split in splits:
        splits[split].sort(key=lambda row: canonical(['raw-order', seed, split, row['id']]))
    # The small raw validation cohort is balanced round-robin across sources.
    candidates = {source: [row for row in splits['val'] if row['source'] == source] for source in sorted(sources)}
    selected = []
    while len(selected) < validation_episodes and any(candidates.values()):
        for source in candidates:
            if candidates[source] and len(selected) < validation_episodes:
                selected.append(candidates[source].pop(0))
    splits['val'] = selected
    if not splits['train'] or len(selected) != validation_episodes:
        raise ValueError('insufficient isolated raw TRAIN/validation documents')
    if {r['group_id'] for r in splits['train']} & {r['group_id'] for r in splits['val']}:
        raise ValueError('raw TRAIN and validation groups overlap')
    out.mkdir(parents=True)
    files = {}
    for split, rows in splits.items():
        path = out / (split + '.jsonl')
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
        files[path.name] = {'file': path.name, **{k: v for k, v in record(path).items() if k != 'path'}}
    manifest = {'schema': SCHEMA, 'status': 'complete', 'seed': seed,
        'tokenizer_identity': admission['tokenizer_identity'], 'episode_tokens': episode_tokens,
        'tokenizer_file': tokenizer_file, 'formal_tokenizer_verified': tokenizer_file is not None,
        'max_windows_per_document': max_windows_per_document,
        'training_objective': 'raw causal next-token prediction; predict each block using prior memory, then write; last block not written',
        'prediction_block_tokens': 512, 'prefix_tokens': 128, 'actual_source_write_chunk_tokens': 128,
        'special_qa_or_recall_target_prefix': False, 'raw_full_document_source': True,
        'natural40m_pool_tokens_only': False, 'new_network_source_downloads': False,
        'frequency_policy': 'unchanged original natural40M exact DF table; absent keys retain df=0 add-one smoothing; no task-specific recount',
        'admission': record(admission_path), 'entity_exclusions': record(exclusions_path),
        'document_index': admission['document_index'],
        'source_files': input_files, 'files': files, 'rejections': dict(rejected),
        'counts': {split: {'episodes': len(rows), 'groups': len({r['group_id'] for r in rows}),
            'input_tokens': sum(len(a['token_ids']) for r in rows for a in r['articles']),
            'target_tokens_per_epoch': len(rows) * (episode_tokens - 512),
            'by_source': dict(Counter(r['source'] for r in rows))} for split, rows in splits.items()},
        'isolation': {'train_val_group_overlap': 0, 'TRAIN_test_groups': 0,
            'raw_validation_uses_softcal': False, 'validation_token_file_read': False},
        'source_code_sha256': file_sha(__file__)}
    manifest['content_sha256'] = canonical(manifest)
    write(out / 'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admission', type=Path, required=True)
    parser.add_argument('--source', action='append', required=True, metavar='NAME=JSONL')
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--entity-exclusions', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--episode-tokens', type=int, default=2048)
    parser.add_argument('--max-windows-per-document', type=int, default=4)
    parser.add_argument('--validation-episodes', type=int, default=24)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    sources = dict(item.split('=', 1) for item in args.source)
    result = prepare(args.admission, sources, tokenizer, args.entity_exclusions, args.out,
        episode_tokens=args.episode_tokens, max_windows_per_document=args.max_windows_per_document,
        validation_episodes=args.validation_episodes, tokenizer_path=args.tokenizer)
    print(json.dumps({'status': result['status'], 'counts': result['counts'], 'rejections': result['rejections']}))


if __name__ == '__main__':
    main()
