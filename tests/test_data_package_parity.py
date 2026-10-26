"""Package migration parity against the immutable pre-package reference sources."""
import ast
from collections import defaultdict
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import subprocess
import sys

import pytest

from looped_delta_ngram.data import hops, mixed, worlds
from looped_delta_ngram.data.schema import (group_hop_examples, load_episodes,
                                           load_hop_episodes, normalize_document,
                                           normalize_episode)
from looped_delta_ngram.eval import scoring

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'tmp/legacy_reference'
MANIFEST = json.loads((REFERENCE / 'manifest.json').read_text(encoding='utf-8'))['files']


def frozen_source(name):
    raw = (REFERENCE / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == MANIFEST[name]
    return raw.decode('utf-8')


def old_module(name):
    frozen_source(name)
    spec = importlib.util.spec_from_file_location('_frozen_' + Path(name).stem, REFERENCE / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def legacy():
    # Extract only pure functions instead of importing the legacy GPU runtime.
    namespace = {'random': random, 're': re, 'copy': copy, 'json': json,
                 'Path': Path, 'defaultdict': defaultdict}
    selection = {
        'runner.py': {'NAMES', 'COLORS', 'dataset', 'controlled_dataset',
                      'aggregate_token_metrics', 'aggregate_retrieval', 'score'},
        'hop_memory.py': {'normalized_answer', 'parse_final_answer', 'group_hop_examples',
                          'load_hop_episodes', 'score_hop_questions', '_mean', '_summarize'},
    }
    for filename, names in selection.items():
        tree = ast.parse(frozen_source(filename))
        body = []
        for node in tree.body:
            name = (node.name if isinstance(node, ast.FunctionDef) else
                    node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
            if name in names:
                body.append(node)
        exec(compile(ast.Module(body=body, type_ignores=[]), str(REFERENCE / filename), 'exec'), namespace)
    return namespace


def test_legacy_world_and_curriculum_generation_are_exact(legacy):
    assert worlds.NAMES == legacy['NAMES'] and worlds.COLORS == legacy['COLORS']
    for seed in (17, 1729):
        actual = worlds.dataset(seed, counts=(5, 3, 4))
        expected = legacy['dataset'](seed, counts=(5, 3, 4))
        assert actual == expected
        assert json.dumps(actual) == json.dumps(expected)
        assert worlds.controlled_dataset(seed) == legacy['controlled_dataset'](seed)
    curriculum = old_module('make_curriculum_data.py')
    parent = worlds.controlled_dataset(17)
    actual, expected = worlds.expand(parent, 10, 2718), curriculum.expand(parent, 10, 2718)
    assert actual == expected and json.dumps(actual) == json.dumps(expected)
    assert worlds.world_key(actual['train'][0]) == curriculum.world_key(expected['train'][0])


def test_hop_generator_and_audit_are_exact():
    old = old_module('make_hop_data.py')
    actual, expected = hops.build(314159, 4, 4), old.build(314159, 4, 4)
    assert actual == expected
    assert json.dumps(actual) == json.dumps(expected)
    assert hops.validate(actual) == old.validate(expected)


def test_mixed_generator_and_audit_are_exact():
    old = old_module('make_mixed_reasoning_data.py')
    counts = dict(train=8, validation=4, test=4, test_entities=4, test_templates=4)
    actual, expected = mixed.build_dataset(1729, counts), old.build_dataset(1729, counts)
    assert actual == expected
    assert json.dumps(actual) == json.dumps(expected)
    assert mixed.validate_dataset(actual) == old.validate_dataset(expected)


def test_generic_legacy_group_and_loader_stay_exact(legacy, tmp_path):
    document = hops.build(314159, 4, 4)
    actual = group_hop_examples(document, ['validation'])
    assert actual == legacy['group_hop_examples'](document, ['validation'])
    path = tmp_path / 'hop.json'
    path.write_text(json.dumps(document), encoding='utf-8')
    assert load_hop_episodes(path, ['validation']) == legacy['load_hop_episodes'](path, ['validation'])
    assert load_episodes(path, ['validation']) == normalize_document(document, ['validation'])


def test_legacy_normalization_preserves_text_order_entity_provenance_and_is_idempotent():
    source = worlds.controlled_dataset(17)['train'][0]
    source['metadata'] = {'note': 'keep exact \r\n whitespace', 'index': [3, 0, 2]}
    original = copy.deepcopy(source)
    episode = normalize_episode(source, split='train')
    assert source == original
    assert episode['episode_format'] == 'legacy_color'
    assert episode['id'] == episode['episode_id'] == source['id']
    assert episode['facts'] == source['facts'] and episode['world'] == source['world']
    assert episode['metadata'] == source['metadata']
    assert [q['question'] for q in episode['questions']] == [q['question'] for q in source['questions']]
    assert [q['target'] for q in episode['questions']] == [q['target'] for q in source['questions']]
    assert [q['entity'] for q in episode['questions']] == [q['entity'] for q in source['questions']]
    assert episode['entity_sources'] == {fact.split(' ', 1)[0]: f'fact-{i}' for i, fact in enumerate(source['facts'])}
    assert normalize_episode(episode) == episode
    episode['metadata']['index'].append(9)
    assert source == original


def test_generic_normalization_retains_all_source_fields_without_sorting_questions():
    document = mixed.build_dataset(17, dict(train=4, validation=4, test=4, test_entities=4, test_templates=4))
    # Input order, not qa_index, is the legacy grouping order. Preserve both.
    document['examples'][0], document['examples'][1] = document['examples'][1], document['examples'][0]
    document['examples'][0]['custom_annotation'] = {'verbatim': ' \t keep this\n'}
    original = copy.deepcopy(document)
    episodes = normalize_document(document, ['train'])
    assert document == original
    by_id = {example['id']: example for example in document['examples']}
    first = episodes[0]
    assert [q['qa_index'] for q in first['questions']] == [1, 0]
    assert first['episode_format'] == 'generic'
    assert 'entity_sources' not in first
    assert first['questions'][0]['custom_annotation'] == document['examples'][0]['custom_annotation']
    for episode in episodes:
        assert normalize_episode(episode) == episode
        for question in episode['questions']:
            raw = by_id[question['id']]
            assert question['source_example'] == raw
            assert question['question'] == raw['question'] and question['target'] == raw['target']
            assert question['metadata'] == raw['metadata']
            assert question['supporting_fact_indices'] == raw['supporting_fact_indices']
        assert episode['dataset_metadata']['seed'] == document['seed']
        assert episode['source_world']['world_id'] == episode['world_id']


def test_normalized_fact_only_diagnostics_remain_representable():
    episode = normalize_episode({'id': 'fact-only', 'facts': [''], 'questions': []})
    assert episode['facts'] == [''] and episode['questions'] == []


@pytest.mark.parametrize('text,prefix', [
    ('Answer: red', 'Answer:'), ('Evidence:\nKey K1 is blue.\nAnswer: red\n\n', 'Answer:'),
    ('Answer: red\nAnswer: red', 'Answer:'), ('Answer: red\nextra', 'Answer:'),
    ('ANSWER:\t P1  ', 'Answer:'), ('Answer:\nred', 'Answer:'), ('Answer: red.', 'Answer:'),
    ('The answer is red', 'Answer:'), ('Answer: \t', 'Answer:'), ('Result = YES', 'Result ='),
])
def test_final_answer_parsing_preserves_strict_legacy_policy(legacy, text, prefix):
    assert scoring.parse_final_answer(text, prefix) == legacy['parse_final_answer'](text, prefix)


def test_legacy_and_generic_scores_preserve_numeric_results(legacy):
    old_rows = [
        {'text': 'Mira has a red key.', 'target': 'Mira has a red key.', 'color': 'red', 'completed': True},
        {'text': 'blue or red', 'target': 'Lena has a blue key.', 'color': 'blue', 'completed': False},
        {'text': '', 'target': 'Nora has a green key.', 'color': 'green', 'completed': False},
        {'text': ' yellow ', 'target': 'Tara has a yellow key.', 'color': 'yellow', 'completed': True},
    ]
    assert scoring.score(old_rows) == legacy['score'](old_rows)
    assert scoring.score([]) == legacy['score']([])
    rows = [
        {'text': 'Evidence:\nblue\nAnswer: red', 'target': 'Answer: red', 'answer': 'red',
         'allowed_answers': worlds.COLORS, 'final_answer_prefix': 'Answer:', 'completed': True, 'question_index': 0},
        {'text': 'Answer: p1', 'target': 'Answer: P1', 'answer': 'P1', 'allowed_answers': ['P1', 'P2'],
         'final_answer_prefix': 'Answer:', 'completed': True, 'question_index': 1},
        {'text': 'yes.', 'target': 'yes', 'answer': 'yes', 'allowed_answers': ['yes', 'no'],
         'completed': False, 'question_index': 1},
    ]
    assert scoring.score_hop_questions(rows) == legacy['score_hop_questions'](rows)
    assert scoring.score_hop_questions([]) == legacy['score_hop_questions']([])
    with pytest.raises(ValueError):
        scoring.score_hop_questions([{'text': 'Answer: red', 'target': 'Answer: red', 'answer': 'red',
                                      'allowed_answers': worlds.COLORS, 'completed': True}])


def test_aggregators_preserve_selection_and_arithmetic(legacy):
    rows = [
        {'turn_type': 'fact', 'token_metrics': {'color_ce': 2.0, 'other_ce': 1.0},
         'retrieval': {'candidate_count': 999, 'max_weight': 1.0}},
        {'turn_type': 'question', 'token_metrics': {'color_ce': 4.0, 'color_rank': 2.0},
         'retrieval': {'candidate_count': 4, 'max_weight': .5, 'entropy_nats': 1.5,
                       'provenance': {'hit_at_k': 1.0, 'relevant_best_rank': 2, 'random_hit_at_k': None}}},
        {'turn_type': 'question', 'token_metrics': {'other_ce': 3.0},
         'retrieval': {'candidate_count': 8, 'max_weight': None, 'entropy_nats': 2.0,
                       'provenance': {'hit_at_k': 0.0, 'relevant_best_rank': 8, 'random_hit_at_k': .25}}},
    ]
    for name in ('aggregate_token_metrics', 'aggregate_retrieval'):
        assert getattr(scoring, name)(rows) == legacy[name](rows)
        assert getattr(scoring, name)([]) == legacy[name]([])


def test_data_and_scoring_import_without_runtime_model_or_torch(tmp_path):
    source = ('import sys; sys.path.insert(0, ' + repr(str(ROOT / 'src')) + '); '
              'import looped_delta_ngram.eval.scoring; import looped_delta_ngram.data; '
              'print("torch" in sys.modules, "transformers" in sys.modules)')
    result = subprocess.run([sys.executable, '-B', '-c', source], cwd=tmp_path,
                            capture_output=True, text=True, check=True)
    assert result.stdout.strip() == 'False False'
    for module in (worlds, hops, mixed):
        assert not hasattr(module, 'main')
