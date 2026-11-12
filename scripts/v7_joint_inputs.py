"""Freeze and verify a joint stream of intact continuous QA and raw LM updates."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re

from prepare_v7_raw_lm_inputs import canonical, file_sha, record, write, EPISODE_SCHEMA
from prepare_v7_natural_40m import group_split, TOKENIZER_JSON_SHA256, POOL_TOKENIZER_IDENTITY
from prepare_v7_formal_worlds import role_for_group

SCHEMA = 'v7_joint_qa_raw_inputs_v1'
SCHEDULE_SCHEMA = 'v7_joint_qa_raw_schedule_v1'


def _content(value):
    result = dict(value)
    expected = result.pop('content_sha256', None)
    if expected != canonical(result):
        raise ValueError('manifest content digest differs')


def _bound(root, item):
    name = item.get('file')
    if not isinstance(name, str) or Path(name).name != name or name in ('', '.', '..'):
        raise ValueError('input file must have a safe local filename')
    path = Path(root) / name
    if path.stat().st_size != item.get('bytes') or file_sha(path) != item.get('sha256'):
        raise ValueError('frozen input bytes differ: ' + name)
    return path


def load_raw_inputs(manifest_path, expected_sha256, *, require_formal=True):
    manifest_path = Path(manifest_path)
    if file_sha(manifest_path) != expected_sha256:
        raise ValueError('raw input manifest digest differs')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    _content(manifest)
    length = manifest.get('episode_tokens')
    if (manifest.get('schema') != 'v7_raw_lm_inputs_v1' or manifest.get('status') != 'complete'
            or type(length) is not int or length < 1024 or length % 512
            or manifest.get('seed') != 17 or manifest.get('prediction_block_tokens') != 512
            or manifest.get('prefix_tokens') != 128 or manifest.get('actual_source_write_chunk_tokens') != 128
            or manifest.get('tokenizer_identity') != POOL_TOKENIZER_IDENTITY
            or (require_formal and (manifest.get('formal_tokenizer_verified') is not True
                or (manifest.get('tokenizer_file') or {}).get('sha256') != TOKENIZER_JSON_SHA256
                or manifest.get('episode_tokens') != 2048))):
        raise ValueError('formal raw predict-before-write contract differs')
    episodes, groups, token_hashes = {}, {}, {}
    for split in ('train', 'val'):
        rows, identities = [], set()
        path = _bound(manifest_path.parent, manifest['files'][split + '.jsonl'])
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                identifier = row.get('id')
                articles = row.get('articles')
                if (row.get('schema') != EPISODE_SCHEMA or row.get('split') != split
                        or row.get('kind') != 'document' or not isinstance(identifier, str)
                        or not identifier or identifier in identities or not row.get('group_id')
                        or not isinstance(articles, list) or len(articles) != 1):
                    raise ValueError('raw document episode identity differs')
                ids = articles[0].get('token_ids')
                if (not isinstance(ids, list) or len(ids) != manifest['episode_tokens']
                        or any(type(value) is not int or value < 0 for value in ids)):
                    raise ValueError('raw episode target/source tokens differ')
                meta, origin = row.get('metadata', {}), row.get('origin', {})
                start, end = origin.get('document_token_start'), origin.get('document_token_end')
                document = origin.get('document_id')
                original_sha = origin.get('original_document_tokens_sha256')
                if (type(start) is not int or type(end) is not int or start < 0 or end <= start
                        or start % len(ids) != 0 or end - start != len(ids)
                        or not isinstance(document, str) or not document
                        or not isinstance(original_sha, str) or not re.fullmatch(r'[0-9a-f]{64}', original_sha)
                        or not isinstance(origin.get('original_source_group_id'), str)
                        or not origin['original_source_group_id']
                        or articles[0].get('id') != f'{document}:{start}:{end}'
                        or identifier != 'v7:raw:' + canonical(f'{document}:{start}:{end}')):
                    raise ValueError('raw original document slice provenance differs')
                if (meta.get('contiguous_original_tokens') is not True or meta.get('bridged_pool_gaps') is not False
                        or meta.get('source_group_split') != split or meta.get('source_only_selection') is not True
                        or group_split(row['group_id'], 17) != split
                        or (split == 'val' and role_for_group('val', row['group_id']) != 'checkpoint_selection')
                        or meta.get('data_role') != ('formal_training' if split == 'train' else 'raw_validation')
                        or meta.get('evaluation_role') != ('training' if split == 'train' else 'checkpoint_selection')
                        or row.get('source') not in manifest.get('source_files', {})
                        or origin.get('source_file_sha256') != manifest['source_files'].get(row.get('source'), {}).get('sha256')
                        or origin.get('final_document_group_id') != row['group_id']
                        or meta.get('protected_entities_absent') is not True
                        or meta.get('tokenizer_identity') != manifest['tokenizer_identity']
                        or origin.get('window_tokens_sha256') != canonical(ids)):
                    raise ValueError('raw contiguous-source admission differs')
                identities.add(identifier)
                rows.append(row)
        if (not rows or len(rows) != manifest['counts'][split]['episodes']
                or len({r['group_id'] for r in rows}) != manifest['counts'][split]['groups']
                or sum(len(r['articles'][0]['token_ids']) - 512 for r in rows) != manifest['counts'][split]['target_tokens_per_epoch']):
            raise ValueError('raw input budget differs')
        episodes[split] = rows
        groups[split] = {r['group_id'] for r in rows}
        token_hashes[split] = {r['origin']['window_tokens_sha256'] for r in rows}
    if groups['train'] & groups['val'] or token_hashes['train'] & token_hashes['val']:
        raise ValueError('raw TRAIN and validation overlap')
    return episodes, manifest


def joint_schedule(qa, train_episodes, *, qa_per_raw=4, loss_weight=1.0):
    if (qa.get('schedule_mode') != 'continuous_mix' or len(qa['curriculum']['stages']) != 1
            or type(qa_per_raw) is not int or qa_per_raw < 1 or loss_weight != 1.0):
        raise ValueError('joint stream requires continuous QA and fixed unit raw loss weight')
    if not train_episodes or any(row['split'] != 'train' for row in train_episodes):
        raise ValueError('joint raw stream requires TRAIN episodes')
    ids = [row['id'] for row in train_episodes]
    if len(set(ids)) != len(ids):
        raise ValueError('raw episode IDs repeat')
    entries, raw_index, epoch_order = [], 0, []
    def raw_entry():
        nonlocal raw_index, epoch_order
        if raw_index % len(ids) == 0:
            epoch = raw_index // len(ids)
            epoch_order = sorted(ids, key=lambda identity: canonical(['raw-epoch', 17, epoch, identity]))
        identity = epoch_order[raw_index % len(ids)]
        raw_index += 1
        return {'update_kind': 'raw_lm', 'raw_ordinal': raw_index, 'episode_ids': [identity],
            'raw_loss_weight': loss_weight, 'questions': []}
    for index, item in enumerate(qa['entries'], 1):
        if item.get('step') != index or len(item.get('questions', [])) != 4:
            raise ValueError('QA stream is not an intact ordered four-question stream')
        entries.append({**copy.deepcopy(item), 'update_kind': 'qa', 'qa_step': index,
            'qa_entry_sha256': canonical(item)})
        if index % qa_per_raw == 0 or index == len(qa['entries']):
            entries.append(raw_entry())
    for step, item in enumerate(entries, 1):
        item.update(step=step, stage_index=0, stage='continuous_qa_raw', warmup=False)
    curriculum = copy.deepcopy(qa['curriculum'])
    stage = curriculum['stages'][0]
    stage.update(name='continuous_qa_raw', updates=len(entries), max_difficulty=7, warmup=False)
    stage['qa_updates'], stage['raw_updates'] = len(qa['entries']), raw_index
    by_id = {row['id']: row for row in train_episodes}
    raw_tokens = sum(len(by_id[item['episode_ids'][0]]['articles'][0]['token_ids']) - 512
        for item in entries if item['update_kind'] == 'raw_lm')
    return {'schema': SCHEDULE_SCHEMA, 'schedule_mode': 'continuous_qa_raw', 'seed': 17,
        'shared_by_arms': True, 'curriculum': curriculum, 'entries': entries, 'updates': len(entries),
        'qa_updates': len(qa['entries']), 'raw_updates': raw_index,
        'question_exposures': qa['question_exposures'], 'raw_target_token_exposures': raw_tokens,
        'qa_schedule_canonical_sha256': canonical(qa),
        'interleaving': {'qa_per_raw': qa_per_raw, 'raw_loss_weight': loss_weight,
            'actual_raw_update_fraction': raw_index / len(entries), 'qa_subsequence_preserved_exactly': True,
            'raw_epoch_order': 'seed17 content-addressed permutation without replacement per epoch'},
        'validation': {'cursor': 'joint_optimizer_attempt', 'qa_selection': 'full QA plan every1024 and final',
            'raw_validation': 'separate mean NLL; never selects QA checkpoint', 'early_role_diagnostic': 2000},
        'denominators': {'qa_long_fraction': 'QA substream only', 'raw_fraction': 'all optimizer attempts',
            'loss': 'QA or raw group target-token mean for its own update; no unequal token sums added'}}


def prepare(qa_schedule_path, raw_manifest_path, out, *, qa_per_raw=4, require_formal=True):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    raw, raw_manifest = load_raw_inputs(raw_manifest_path, file_sha(raw_manifest_path), require_formal=require_formal)
    qa = json.loads(Path(qa_schedule_path).read_text(encoding='utf-8'))
    stream = joint_schedule(qa, raw['train'], qa_per_raw=qa_per_raw)
    out.mkdir(parents=True)
    schedule_path = out / 'joint_schedule.json'
    write(schedule_path, stream)
    manifest = {'schema': SCHEMA, 'seed': 17, 'status': 'complete',
        'qa_schedule': record(qa_schedule_path), 'raw_manifest': record(raw_manifest_path),
        'files': {'joint_schedule.json': {'file': 'joint_schedule.json',
            **{key: value for key, value in record(schedule_path).items() if key != 'path'}}},
        'qa_per_raw': qa_per_raw, 'raw_loss_weight': 1.0,
        'updates': stream['updates'], 'qa_updates': stream['qa_updates'], 'raw_updates': stream['raw_updates'],
        'question_exposures': stream['question_exposures'], 'raw_target_token_exposures': stream['raw_target_token_exposures'],
        'raw_tokenizer_identity': raw_manifest['tokenizer_identity'], 'validation': stream['validation'],
        'source_code_sha256': file_sha(__file__)}
    manifest['content_sha256'] = canonical(manifest)
    write(out / 'manifest.json', manifest)
    return manifest


def load_joint_inputs(manifest_path, expected_sha256, qa, qa_schedule_path, *, raw_manifest_path=None, require_formal=True):
    manifest_path = Path(manifest_path)
    if file_sha(manifest_path) != expected_sha256:
        raise ValueError('joint input manifest SHA256 differs')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    _content(manifest)
    if manifest.get('schema') != SCHEMA or manifest.get('seed') != 17 or manifest.get('status') != 'complete':
        raise ValueError('invalid frozen joint inputs')
    if file_sha(qa_schedule_path) != manifest['qa_schedule']['sha256']:
        raise ValueError('joint QA schedule bytes differ')
    raw_path = Path(raw_manifest_path or manifest['raw_manifest']['path'])
    raw, raw_manifest = load_raw_inputs(raw_path, manifest['raw_manifest']['sha256'], require_formal=require_formal)
    actual = json.loads(_bound(manifest_path.parent, manifest['files']['joint_schedule.json']).read_text(encoding='utf-8'))
    expected = joint_schedule(qa, raw['train'], qa_per_raw=manifest['qa_per_raw'], loss_weight=manifest['raw_loss_weight'])
    if actual != expected:
        raise ValueError('joint update content/order differs from verified QA and raw inputs')
    for key in ('updates', 'qa_updates', 'raw_updates', 'question_exposures', 'raw_target_token_exposures'):
        if actual[key] != manifest[key]:
            raise ValueError('joint budget differs: ' + key)
    receipt = {'schema': SCHEMA, 'manifest_sha256': expected_sha256, 'joint_schedule_sha256': canonical(actual),
        'raw_manifest_sha256': manifest['raw_manifest']['sha256'], 'qa_schedule_sha256': manifest['qa_schedule']['sha256'],
        'updates': actual['updates'], 'qa_updates': actual['qa_updates'], 'raw_updates': actual['raw_updates'],
        'question_exposures': actual['question_exposures'], 'raw_target_token_exposures': actual['raw_target_token_exposures'],
        'validation': actual['validation'], 'denominators': actual['denominators'],
        'raw_objective': raw_manifest['training_objective'], 'resampled': False}
    return actual, raw, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qa-schedule', type=Path, required=True)
    parser.add_argument('--raw-manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--qa-per-raw', type=int, default=4)
    args = parser.parse_args()
    manifest = prepare(args.qa_schedule, args.raw_manifest, args.out, qa_per_raw=args.qa_per_raw)
    print(json.dumps({key: manifest[key] for key in ('updates', 'qa_updates', 'raw_updates', 'question_exposures', 'raw_target_token_exposures')}))


if __name__ == '__main__':
    main()
