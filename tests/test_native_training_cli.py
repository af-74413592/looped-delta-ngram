"""Explicit endpoint and sparse-monitoring admission at the public boundary."""
import pytest
import json

from looped_delta_ngram.qwen38.mean_slot.cli import parser, load_config
from looped_delta_ngram.qwen38.mean_slot.training import training_config, validation_steps


def test_sparse_steps_union_periodic_observations_and_arbitrary_endpoint():
    config = training_config(dict(planned_endpoint_updates=23, val_steps='2,9,2', val_every=10))
    assert config['val_steps'] == [2, 9]
    assert validation_steps(config) == [2, 9, 10, 20, 23]
    assert validation_steps(training_config(dict(planned_endpoint_updates=90001))) == [90001]


@pytest.mark.parametrize('field,value', [('planned_endpoint_updates', None), ('planned_endpoint_updates', True),
    ('planned_endpoint_updates', 0), ('planned_endpoint_updates', 2.5), ('val_steps', [0]),
    ('val_steps', [True]), ('val_steps', [6]), ('val_every', True), ('val_every', 0), ('seed', 18)])
def test_training_policy_rejects_invalid_boundaries(field, value):
    config = dict(planned_endpoint_updates=5)
    config[field] = value
    with pytest.raises(ValueError):
        training_config(config)


@pytest.mark.parametrize('command', ['prepare', 'prepare-expert-dev', 'calibrate', 'calibrate-expert', 'train', 'evaluate', 'evaluate-drift'])
def test_all_native_commands_are_available_without_native_stack(command):
    args = parser().parse_args([command, '--config', 'config.json', '--out', 'result'])
    assert args.command == command


def test_cli_relocation_resolves_native_paths_and_source_mappings(tmp_path):
    path = tmp_path/'config.json'
    path.write_text(json.dumps(dict(raw_sources=dict(books='books.jsonl'), raw_text_sources=dict(books='selected.jsonl.gz'), archived_tokenizer='old',
        drift_worlds='worlds.jsonl', expert_dev='dev.json', expert_spec='expert_sidecar', dev_worlds='extra_dev.jsonl',
        test_sample='sample.json', drift_fixture='drift.json.gz')), encoding='utf8')
    config = load_config(path)
    assert config['raw_sources']['books'] == str(tmp_path/'books.jsonl')
    assert config['raw_text_sources']['books'] == str(tmp_path/'selected.jsonl.gz')
    assert config['archived_tokenizer'] == str(tmp_path/'old')
    assert config['expert_dev'] == str(tmp_path/'dev.json')
    assert config['expert_spec'] == str(tmp_path/'expert_sidecar')
    assert config['dev_worlds'] == str(tmp_path/'extra_dev.jsonl')
    assert config['drift_worlds'] == str(tmp_path/'worlds.jsonl')
    assert config['test_sample'] == str(tmp_path/'sample.json')
    assert config['drift_fixture'] == str(tmp_path/'drift.json.gz')
