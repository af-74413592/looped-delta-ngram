"""Preparation identities cover shared dependencies without binding checkpoint loads."""
from looped_delta_ngram.qwen8b.bucket_delta.training import source_identity


def test_source_identity_binds_common_and_compat_and_ignores_cache(tmp_path):
    paths = ['common/budget.py', 'compat/priors.py', 'qwen8b/bucket_delta/memory.py',
             'qwen38/mean_slot/writer.py']
    for name in paths:
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('VALUE = 1\n', encoding='utf8')
    cache = tmp_path/'common/__pycache__/unrelated.py'
    cache.parent.mkdir()
    cache.write_text('not part of package sources', encoding='utf8')
    before = source_identity(tmp_path)
    assert set(before) == set(paths)
    (tmp_path/'common/budget.py').write_text('VALUE = 2\n', encoding='utf8')
    after = source_identity(tmp_path)
    assert before['common/budget.py'] != after['common/budget.py']
    assert all(before[name] == after[name] for name in paths if name != 'common/budget.py')


def test_default_source_identity_is_relative_and_covers_shared_package():
    result = source_identity()
    assert 'common/budget.py' in result and 'compat/priors.py' in result
    assert 'qwen8b/bucket_delta/training.py' in result
    assert all(not key.startswith('/') and '\\' not in key for key in result)
