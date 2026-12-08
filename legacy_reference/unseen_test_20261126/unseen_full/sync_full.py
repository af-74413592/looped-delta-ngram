"""Fetch only full_R/full_X, then verify rows against the frozen sample and scorer."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import control_full as full

sys.path.insert(0, str(full.HERE.parent/'unseen6_20261126'))
import sync_results as transport
transport.control = SimpleNamespace(root=full.ROOT, remote=full.remote, ops=full.control.ops)
transport.OUT = full.OUT


def sync(group):
    assert group in ('full_R', 'full_X')
    folder = full.OUT/'groups'/group
    items = transport.read(full.OUT/'sample.json')['items']
    arm = group[-1]
    manifest = transport.inventory(group)
    expected = {f'groups/{group}/rows/{v["ordinal"]:06}.json' for v in items}
    expected |= {f'groups/{group}/protocol.json', f'groups/{group}/complete.json'}
    assert set(manifest) == expected
    transport.export(manifest)
    protocol = transport.read(folder/'protocol.json')
    complete = transport.read(folder/'complete.json')
    assert protocol['group'] == complete['group'] == group
    assert protocol['sample_sha256'] == complete['sample_sha256'] == transport.SAMPLE
    assert protocol['policy_sha256'] == complete['policy'] == transport.POLICY
    assert protocol['backend_sha256'] == complete['backend_sha256']
    assert complete['n'] == 3095
    backend = protocol['backend']
    assert backend['generation_mode'] == 'greedy_search' and backend['max_new_tokens'] == 256
    assert backend['dtype'] == 'bfloat16' and backend['attn_implementation'] == 'sdpa' and backend['truncate'] is False
    assert protocol['prompt_source']['prompt_source_sha256'] == transport.checksum(full.PROMPT)
    spec = importlib.util.spec_from_file_location('frozen_score', full.SCORER)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    assert scorer.policy_sha256() == transport.POLICY
    for item in items:
        path = folder/'rows'/f"{item['ordinal']:06}.json"
        row = transport.read(path)
        assert all(row[k] == v for k, v in item.items()), path
        assert row['group'] == group and row['id'] == item['world_id']+'::'+item['question_id']
        assert row['readout_arm'] == arm and row['checkpoint_sha256'] is None
        assert row['sample_sha256'] == transport.SAMPLE and row['scorer_sha256'] == transport.POLICY
        assert row['reference'] == transport.read(full.OUT/'groups'/'closed_R'/'rows'/path.name)['reference']
        assert type(row['generation']['completed']) is bool and isinstance(row['generation']['text'], str)
        assert 0 <= row['n_generated'] <= 256 and (row['generation']['completed'] or row['n_generated'] == 256)
        assert 0 < row['prompt_tokens'] <= protocol['prompt_tokens']['max']
        scores = scorer.score_row(row, arm=arm)
        assert row['score'] == {k:scores[k] for k in ('strict_answer_correct','lenient_answer_correct','normalized_em')}
    for name, record in manifest.items():
        assert transport.checksum(full.OUT/name) == record['sha256']
    transport.atomic_create(full.HERE/('sync_'+group+'.json'),
        (json.dumps(dict(remote_root=full.ROOT, group=group, verified_files=len(manifest), files=manifest), indent=2)+'\n').encode())
    print('verified', group, len(items), 'questions', len(manifest), 'files', flush=True)


if __name__ == '__main__':
    for group in sys.argv[1:] or ['full_R', 'full_X']:
        sync(group)
