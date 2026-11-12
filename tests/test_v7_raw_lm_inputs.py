"""CPU provenance and isolation checks for contiguous original raw LM."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_v7_raw_lm_inputs as raw
import prepare_v7_natural_40m as natural
import v7_joint_inputs as joint


class TinyTokenizer:
    def __init__(self):
        self.decoded = []

    def decode(self, ids, **_):
        self.decoded.append(list(ids))
        return ' '.join('Mira' if token == 42 else 'word' + str(token) for token in ids)


def group_for(split, role=None, label='fixture'):
    for index in range(10000):
        value = f'{label}:{index}'
        if raw.group_split(value, 17) == split and (role is None or raw.role_for_group(split, value) == role):
            return value
    raise AssertionError('cannot construct deterministic isolated fixture group')


def jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def seal(path, value):
    value.pop('content_sha256', None)
    value['content_sha256'] = raw.canonical(value)
    raw.write(path, value)
    return raw.file_sha(path)


@pytest.fixture
def raw_inputs(tmp_path, monkeypatch):
    tokenizer_dir = tmp_path / 'tokenizer'
    tokenizer_dir.mkdir()
    (tokenizer_dir / 'tokenizer.json').write_text('{"fixture":true}', encoding='utf-8')
    digest = raw.file_sha(tokenizer_dir / 'tokenizer.json')
    monkeypatch.setattr(raw, 'TOKENIZER_JSON_SHA256', digest)
    monkeypatch.setattr(natural, 'TOKENIZER_JSON_SHA256', digest)
    monkeypatch.setattr(joint, 'TOKENIZER_JSON_SHA256', digest, raising=False)
    docs = []
    def add(identifier, source, split, tokens, role=None):
        final_group = group_for(split, role, identifier)
        row = {'id': identifier, 'source': source, 'split': 'train',
            'group_id': 'original-source-group:' + identifier,
            'tokenizer_identity': natural.POOL_TOKENIZER_IDENTITY, 'token_ids': tokens}
        docs.append((row, {'source': source, 'group_id': final_group, 'split': split,
            'tokens': len(tokens), 'token_sha256': raw.canonical(tokens),
            'pool_token_ranges': [[0, 512], [4096, 4608]]}))
    add('train-a', 'source_a', 'train', list(range(10000, 16144)))
    add('train-duplicate', 'source_a', 'train', list(range(10000, 12048)))
    add('train-entity', 'source_a', 'train', [42] * 2048 + list(range(30000, 32048)))
    add('train-short', 'source_a', 'train', list(range(80000, 81024)))
    add('val-a', 'source_a', 'val', list(range(40000, 44096)), 'checkpoint_selection')
    add('softcal', 'source_a', 'val', list(range(60000, 62048)), 'soft_read_calibration')
    add('test', 'source_a', 'test', list(range(70000, 72048)))
    add('train-b', 'source_b', 'train', list(range(20000, 24096)))
    add('val-b', 'source_b', 'val', list(range(50000, 52048)), 'checkpoint_selection')
    add('val-duplicate', 'source_b', 'val', list(range(10000, 12048)), 'checkpoint_selection')
    sources = {}
    for source in ('source_a', 'source_b'):
        path = tmp_path / (source + '.jsonl')
        jsonl(path, [row for row, _ in docs if row['source'] == source])
        sources[source] = path
    index_path = tmp_path / 'document_index.json'
    index = {row['id']: allowed for row, allowed in docs}
    raw.write(index_path, index)
    admission = {'schema': 'v7_raw_full_document_admission_v1',
        'original_pool_metadata_and_segments_verified': True,
        'original_document_index_verified': True, 'document_index': raw.record(index_path),
        'validation_token_file_read': False, 'tokenizer_identity': natural.POOL_TOKENIZER_IDENTITY,
        'source_token_files': {name: raw.record(path) for name, path in sources.items()}, 'documents': index}
    admission_path = tmp_path / 'admission.json'
    raw.write(admission_path, admission)
    exclusions_path = tmp_path / 'entities.json'
    raw.write(exclusions_path, {'entities': ['Mira', 'Nora'], 'entities_sha256': raw.canonical(['Mira', 'Nora'])})
    return {'root': tmp_path, 'admission': admission_path, 'sources': sources,
        'tokenizer': TinyTokenizer(), 'tokenizer_path': tokenizer_dir, 'exclusions': exclusions_path,
        'documents': {row['id']: row for row, _ in docs}, 'allowed': index}


def prepare_fixture(inputs, name='raw'):
    out = inputs['root'] / name
    manifest = raw.prepare(inputs['admission'], inputs['sources'], inputs['tokenizer'], inputs['exclusions'], out,
        tokenizer_path=inputs['tokenizer_path'], episode_tokens=2048, validation_episodes=2)
    return out, manifest


@pytest.fixture
def raw_bundle(raw_inputs):
    out, manifest = prepare_fixture(raw_inputs)
    return raw_inputs, out, manifest


def rewrite_raw(bundle, split, mutate):
    _, out, _ = bundle
    manifest_path = out / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    path = out / (split + '.jsonl')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    mutate(rows, manifest)
    jsonl(path, rows)
    manifest['files'][path.name].update(bytes=path.stat().st_size, sha256=raw.file_sha(path))
    return seal(manifest_path, manifest)


def test_original_contiguous_windows_final_groups_and_isolation(raw_bundle):
    inputs, out, manifest = raw_bundle
    episodes, loaded = joint.load_raw_inputs(out / 'manifest.json', raw.file_sha(out / 'manifest.json'))
    assert loaded == manifest and manifest['formal_tokenizer_verified']
    assert manifest['rejections']['test_group'] == manifest['rejections']['softcal_group'] == 1
    assert manifest['rejections']['protected_entity_window'] == 1
    assert manifest['rejections']['exact_duplicate_window'] == 2
    assert {row['source'] for row in episodes['val']} == {'source_a', 'source_b'}
    assert len(episodes['val']) == 2
    for split, rows in episodes.items():
        for row in rows:
            origin = row['origin']
            source = inputs['documents'][origin['document_id']]
            start, end = origin['document_token_start'], origin['document_token_end']
            assert end - start == 2048 and start % 2048 == 0
            assert row['articles'][0]['token_ids'] == source['token_ids'][start:end]
            assert origin['original_source_group_id'] == source['group_id']
            assert origin['final_document_group_id'] == row['group_id'] == inputs['allowed'][source['id']]['group_id']
            assert raw.group_split(row['group_id'], 17) == split
            assert raw.role_for_group(split, row['group_id']) != 'soft_read_calibration'
            assert 42 not in row['articles'][0]['token_ids']
            assert origin['source_file_sha256'] == manifest['source_files'][row['source']]['sha256']
    # This window crosses the old pool's unsampled gap; it remains exactly the
    # original document slice, never a concatenation of admitted pool segments.
    middle = [r for r in episodes['train'] if r['origin']['document_id'] == 'train-a'
              and r['origin']['document_token_start'] == 2048]
    assert len(middle) == 1 and middle[0]['articles'][0]['token_ids'] == list(range(12048, 14096))
    assert not any(ids and ids[0] in (60000, 70000) for ids in inputs['tokenizer'].decoded)


@pytest.mark.parametrize('change', ['source_bytes', 'tokenizer_bytes', 'entity_receipt', 'document_tokens'])
def test_preparation_rejects_changed_source_evidence(raw_inputs, change):
    if change == 'source_bytes':
        path = raw_inputs['sources']['source_a']
        path.write_bytes(path.read_bytes() + b' ')
    elif change == 'tokenizer_bytes':
        (raw_inputs['tokenizer_path'] / 'tokenizer.json').write_text('different vocabulary')
    elif change == 'entity_receipt':
        raw.write(raw_inputs['exclusions'], {'entities': ['Changed'], 'entities_sha256': '0' * 64})
    else:
        admission = json.loads(raw_inputs['admission'].read_text())
        admission['documents']['train-a']['token_sha256'] = '0' * 64
        raw.write(raw_inputs['admission'], admission)
    with pytest.raises(ValueError):
        prepare_fixture(raw_inputs)


def test_loader_rejects_changed_manifest_bytes(raw_bundle):
    _, out, _ = raw_bundle
    path = out / 'manifest.json'
    expected = raw.file_sha(path)
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='manifest digest'):
        joint.load_raw_inputs(path, expected)


@pytest.mark.parametrize('field', ['missing_tokenizer', 'wrong_tokenizer', 'source_hash', 'source_name',
    'test_group', 'softcal_group', 'gapped_flag', 'training_role', 'evaluation_role', 'final_group',
    'protected_entity', 'window_hash', 'window_length', 'negative_offset', 'boolean_offset',
    'empty_document', 'document_hash', 'boolean_token'])
def test_loader_rejects_resealed_semantic_admission_corruption(raw_bundle, field):
    _, out, _ = raw_bundle
    split = 'val' if field == 'softcal_group' else 'train'
    def change(rows, manifest):
        row = rows[0]
        if field == 'missing_tokenizer':
            manifest.update(formal_tokenizer_verified=True, tokenizer_file=None)
        elif field == 'wrong_tokenizer':
            manifest['tokenizer_file']['sha256'] = '0' * 64
        elif field == 'source_hash':
            row['origin']['source_file_sha256'] = '0' * 64
        elif field == 'source_name':
            row['source'] = 'not-an-admitted-source'
        elif field == 'test_group':
            row['group_id'] = group_for('test', label='forged-test')
            row['origin']['final_document_group_id'] = row['group_id']
        elif field == 'softcal_group':
            row['group_id'] = group_for('val', 'soft_read_calibration', 'forged-softcal')
            row['origin']['final_document_group_id'] = row['group_id']
        elif field == 'gapped_flag':
            row['metadata']['bridged_pool_gaps'] = True
        elif field == 'training_role':
            row['metadata']['data_role'] = 'checkpoint_selection'
        elif field == 'evaluation_role':
            row['metadata']['evaluation_role'] = 'checkpoint_selection'
        elif field == 'final_group':
            row['origin']['final_document_group_id'] = 'other-final-group'
        elif field == 'protected_entity':
            row['metadata']['protected_entities_absent'] = False
        elif field == 'window_hash':
            row['origin']['window_tokens_sha256'] = '0' * 64
        elif field == 'window_length':
            row['origin']['document_token_end'] += 1
        elif field == 'negative_offset':
            row['origin'].update(document_token_start=-2048, document_token_end=0)
        elif field == 'boolean_offset':
            row['origin'].update(document_token_start=False, document_token_end=2048)
        elif field == 'empty_document':
            row['origin']['document_id'] = ''
        elif field == 'document_hash':
            row['origin']['original_document_tokens_sha256'] = 'not-a-token-digest'
        elif field == 'boolean_token':
            row['articles'][0]['token_ids'][0] = True
            row['origin']['window_tokens_sha256'] = raw.canonical(row['articles'][0]['token_ids'])
        if field in ('window_length', 'negative_offset', 'boolean_offset', 'empty_document'):
            # Reseal derived identity too, so the slice contract itself must
            # reject this corruption rather than an incidental ID mismatch.
            origin = row['origin']
            identity = f"{origin['document_id']}:{origin['document_token_start']}:{origin['document_token_end']}"
            row['articles'][0]['id'] = identity
            row['id'] = 'v7:raw:' + raw.canonical(identity)
    digest = rewrite_raw(raw_bundle, split, change)
    with pytest.raises(ValueError):
        joint.load_raw_inputs(out / 'manifest.json', digest)
