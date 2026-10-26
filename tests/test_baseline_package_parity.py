"""Historical prompt/selection/alias parity and CPU-only baseline adapters."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

from looped_delta_ngram.data import hops, mixed, run_data, worlds
from looped_delta_ngram.eval import _hop_baseline, _mixed_baseline, baselines

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'tmp/legacy_reference'
MANIFEST = json.loads((REFERENCE / 'manifest.json').read_text(encoding='utf-8'))['files']


def old_module(filename, module_name):
    path = REFERENCE / filename
    assert hashlib.sha256(path.read_bytes()).hexdigest() == MANIFEST[filename]
    spec = importlib.util.spec_from_file_location(module_name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture(scope='module')
def old_hops():
    return old_module('probe_hop_baseline.py', '_archived_hop_baseline')


@pytest.fixture(scope='module')
def old_mixed(old_hops):
    prior = sys.modules.get('probe_hop_baseline')
    sys.modules['probe_hop_baseline'] = old_hops
    try:
        return old_module('probe_mixed_baseline.py', '_archived_mixed_baseline')
    finally:
        if prior is None:
            sys.modules.pop('probe_hop_baseline', None)
        else:
            sys.modules['probe_hop_baseline'] = prior


def test_hop_helpers_keep_selection_prompts_scoring_and_token_slices(old_hops):
    document = hops.build(17, 4, 4)
    assert _hop_baseline.validate_dataset(document) == old_hops.validate_dataset(document)
    selected = _hop_baseline.select_examples(document['examples'], ['validation'], 3)
    assert selected == old_hops.select_examples(document['examples'], ['validation'], 3)
    for example in selected:
        for condition in ('full_context', 'query_only'):
            for system in (True, False):
                assert _hop_baseline.build_messages(example, condition, system) == old_hops.build_messages(example, condition, system)
        for text in (example['answer'], example['answer'] + '.', 'red or blue', ''):
            args = (text, example['answer'], example['allowed_answers'], True)
            before, after = old_hops.score_reply(*args), _hop_baseline.score_reply(*args)
            assert {key: after[key] for key in before} == before
            assert after['final_answer_correct'] == before['strict_normalized_exact']
    for ids, width, eos in (([0, 0, 2, 7, 99, 0], 3, 99), ([2, 7, 8], 1, 99), ([2, 99, 0], 1, 99)):
        assert _hop_baseline.extract_reply(ids, width, eos) == old_hops.extract_reply(ids, width, eos)


def test_mixed_helpers_keep_typed_answer_and_evidence_metrics(old_mixed):
    document = mixed.build_dataset(17, dict(train=4, validation=4, test=4, test_entities=4, test_templates=4))
    assert _mixed_baseline.validate_dataset(document) == old_mixed.validate_dataset(document)
    selected = _mixed_baseline.select_examples(document['examples'], ['validation'], 2)
    assert selected == old_mixed.select_examples(document['examples'], ['validation'], 2)
    rows = []
    for example in selected:
        for condition in ('full_context', 'query_only'):
            assert _mixed_baseline.build_messages(example, condition) == old_mixed.build_messages(example, condition)
        for text in (example['target'], example['target'] + '\nAnswer: wrong', 'Answer: ' + example['answer'] + '.', ''):
            before = old_mixed.score_reply(text, example, True)
            after = _mixed_baseline.score_reply(text, example, True)
            # Canonical parsing returns the normalized value; old artifacts
            # retained its raw case. Correctness and copy diagnostics remain.
            if before['parsed_final_answer'] is not None:
                before['parsed_final_answer'] = _mixed_baseline.normalize_value(before['parsed_final_answer'])
            assert {key: after[key] for key in before} == before
        rows.append({**example, 'condition': 'full_context', 'scores': _mixed_baseline.score_reply(example['target'], example, True)})
    before, after = old_mixed.aggregate(rows), _mixed_baseline.aggregate(rows)
    assert [{key: new[key] for key in old} for old, new in zip(before, after)] == before


def test_legacy_full_context_preserves_generate_arguments_and_metrics():
    import torch

    source = (REFERENCE / 'runner.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('score', 'full_context_baseline')]
    namespace = {'torch': torch, 're': re}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(REFERENCE / 'runner.py'), 'exec'), namespace)

    class Tokenizer:
        def __init__(self):
            self.prompts = []
        def apply_chat_template(self, messages, **kwargs):
            self.prompts.append((messages, kwargs))
            return messages[0]['content']
        def decode(self, tokens, **kwargs):
            return {1: 'Mira has a red key.', 2: 'Lena has a blue key.'}[tokens[0]]

    class Base:
        def __init__(self):
            self.calls = []
        def generate(self, ids, **kwargs):
            self.calls.append({'ids': ids.tolist(), 'kwargs': {key: value.tolist() if hasattr(value, 'tolist') else value for key, value in kwargs.items()},
                               'grad_enabled': torch.is_grad_enabled()})
            return torch.cat((ids, torch.tensor([[len(self.calls), 99]])), dim=1)

    def pilot():
        return SimpleNamespace(tokenizer=Tokenizer(), base=Base(), device='cpu', eos=99,
                               ids=lambda text: [len(text), 3, 4])
    samples = [{'facts': ['Mira has a red key.', 'Lena has a blue key.'],
                'questions': [{'question': "What color is Mira's key?", 'target': 'Mira has a red key.', 'color': 'red', 'entity': 'Mira'},
                              {'question': "What color is Lena's key?", 'target': 'Lena has a blue key.', 'color': 'blue', 'entity': 'Lena'}]}]
    old, new = pilot(), pilot()
    assert baselines.full_context_baseline(new, samples) == namespace['full_context_baseline'](old, samples)
    assert new.base.calls == old.base.calls
    assert new.tokenizer.prompts == old.tokenizer.prompts


@pytest.mark.parametrize('kind', ['controlled', 'random', 'curriculum', 'hops', 'mixed'])
def test_data_configuration_adapter_keeps_raw_generator_output(kind, tmp_path):
    config = {'dataset': kind, 'out': str(tmp_path / (kind + '.json')), 'seed': 17}
    if kind == 'controlled':
        expected = worlds.controlled_dataset(17)
    elif kind == 'random':
        config['counts'] = [2, 1, 1]
        expected = worlds.dataset(17, (2, 1, 1))
    elif kind == 'curriculum':
        parent = worlds.controlled_dataset(17)
        parent_path = tmp_path / 'parent.json'; parent_path.write_text(json.dumps(parent), encoding='utf-8')
        config.update(data=str(parent_path), worlds=9)
        expected = worlds.expand(parent, 9, 17)
    elif kind == 'hops':
        config.update(train_worlds=4, eval_worlds=4)
        expected = hops.build(17, 4, 4)
    else:
        config['counts'] = dict(train=4, validation=4, test=4, test_entities=4, test_templates=4)
        expected = mixed.build_dataset(17, config['counts'])
    receipt = run_data(config)
    assert json.loads(Path(receipt['out']).read_text(encoding='utf-8')) == json.loads(json.dumps(expected))
    assert receipt['sha256'] == hashlib.sha256(Path(receipt['out']).read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        run_data(config)


@pytest.mark.parametrize('kind', ['legacy_full_context', 'hops', 'mixed'])
def test_baseline_validate_only_accepts_resolved_paths_without_loading_model(kind, tmp_path):
    if kind == 'legacy_full_context':
        document = worlds.controlled_dataset(17)
    elif kind == 'hops':
        document = hops.build(17, 4, 4)
    else:
        document = mixed.build_dataset(17, dict(train=4, validation=4, test=4, test_entities=4, test_templates=4))
    data_path = tmp_path / 'input.json'; data_path.write_text(json.dumps(document), encoding='utf-8')
    config = {'baseline': kind, 'data': str(data_path), 'out': str(tmp_path / 'output'), 'validate_only': True}
    receipt = baselines.run_baseline(config)
    assert receipt['model_loaded'] is False
    manifest = json.loads((tmp_path / 'output/manifest.json').read_text(encoding='utf-8'))
    assert manifest['status'] == 'validated'
    assert not (tmp_path / 'output/predictions.jsonl').exists()
    if kind == 'mixed':
        assert manifest['system_prompt'] is None
        assert (tmp_path / 'output/source_snapshot/_mixed_baseline.py').exists()


def test_config_rejects_silently_unused_or_conflicting_options(tmp_path):
    with pytest.raises(ValueError, match='not used'):
        run_data({'dataset': 'controlled', 'out': str(tmp_path / 'x.json'), 'worlds': 4})
    with pytest.raises(ValueError, match='disagree'):
        baselines.run_baseline({'baseline': 'hops', 'data': 'none', 'out': 'none', 'validate_only': True,
                                'max_tokens': 10, 'max_new_tokens': 11})
    with pytest.raises(ValueError, match='historical 18'):
        baselines.run_baseline({'baseline': 'legacy_full_context', 'data': 'none', 'out': 'none',
                                'validate_only': True, 'max_tokens': 32})


def test_packaged_baseline_import_is_pure_and_has_no_argparse_main(tmp_path):
    source = ('import sys; sys.path.insert(0, ' + repr(str(ROOT / 'src')) + '); '
              'from looped_delta_ngram.eval import baselines, _hop_baseline, _mixed_baseline; '
              'print("torch" in sys.modules, "transformers" in sys.modules)')
    result = subprocess.run([sys.executable, '-B', '-c', source], cwd=tmp_path, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == 'False False'
    assert not hasattr(_hop_baseline, 'main') and not hasattr(_mixed_baseline, 'main')
