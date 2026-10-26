"""Canonical answer contracts and the shared baseline runner, entirely on CPU."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from looped_delta_ngram.data.schema import group_hop_examples
from looped_delta_ngram.eval import _hop_baseline, _mixed_baseline, baselines, scoring

COLORS = ['red', 'blue', 'green', 'yellow']


def example(answer='red', *, identifier='x', labeled=True):
    value = {'id': identifier, 'world_id': 'world-' + identifier, 'split': 'validation',
             'family': 'lookup', 'output_style': 'answer_only', 'hop': 1,
             'facts': [f'K1 has a {answer} key.'], 'question': 'What color is the key for K1?',
             'answer': answer, 'allowed_answers': COLORS, 'required_fact_indices': [0]}
    if labeled:
        value.update(target='Answer: ' + answer, final_answer_prefix='Answer:')
    return value


@pytest.mark.parametrize('text,correct', [
    ('\u00a0Answer: red', False),
    ('Answer:\u00a0red', True),
    ('\u00a0Answer: blue\nAnswer: red', True),
    ('Answer: blue\nAnswer: red', False),
    ('  Answer: RED\t', True),
    ('Answer: red\nextra', False),
    ('Answer: red.', False),
    ('', False),
    ('Evidence:\nK2 has a blue key.\nAnswer: red', True),
])
def test_mixed_and_memory_share_existing_parser_semantics(text, correct):
    question = example()
    baseline = _mixed_baseline.score_reply(text, question, False)
    memory = scoring.score_hop_questions([{**question, 'text': text, 'completed': False}])
    assert baseline['final_answer_correct'] is correct
    assert bool(memory['final_answer_accuracy']) is correct
    assert baseline['parsed_final_answer'] == scoring.parse_final_answer(text, 'Answer:')
    assert baseline['scoring_version'] == scoring.SCORING_VERSION
    # EOS remains a separate diagnostic, exactly as in memory evaluation.
    assert baseline['eos_complete'] is False


def test_missing_target_and_prefix_use_schema_bare_answer_defaults():
    document = {'examples': [example(labeled=False)]}
    _mixed_baseline.validate_dataset(document)
    _hop_baseline.validate_dataset(document)
    canonical = baselines.normalize_examples(document)[0]
    memory_question = group_hop_examples(document)[0]['questions'][0]
    assert canonical['target'] == memory_question['target'] == 'red'
    assert canonical['final_answer_prefix'] is memory_question['final_answer_prefix'] is None
    for text, expected in [('red', True), ('RED\t', True), ('Answer: red', False)]:
        raw = _mixed_baseline.score_reply(text, document['examples'][0], True)
        normalized = _mixed_baseline.score_reply(text, canonical, True)
        memory = scoring.score_hop_questions([{**memory_question, 'text': text, 'completed': True}])
        assert raw['final_answer_correct'] is normalized['final_answer_correct'] is expected
        assert bool(memory['final_answer_accuracy']) is expected
        assert raw['answer_contract'] == 'normalized_full_reply'


def test_hop_unique_color_is_auxiliary_not_final_accuracy():
    result = _hop_baseline.score_reply('red.', 'red', COLORS, True)
    assert result['unique_color_correct'] is True
    assert result['final_answer_correct'] is False
    assert result['strict_normalized_exact'] is False
    rows = [{**example(labeled=False), 'condition': 'full_context', 'scores': result}]
    metrics = _hop_baseline.aggregate(rows)[0]
    assert metrics['unique_color_accuracy'] == 1.0
    assert metrics['final_answer_accuracy'] == metrics['strict_normalized_exact_accuracy'] == 0.0


def test_shared_aggregation_matches_memory_metrics_for_typed_and_color_answers():
    inputs = [
        (example(identifier='a'), 'Answer: RED', True),
        (example(identifier='b', labeled=False), 'red.', False),
        ({**example(identifier='c'), 'answer': 'P2', 'allowed_answers': ['P1', 'P2'],
          'target': 'Answer: P2'}, 'Answer: p2', True),
    ]
    predictions, records = [], []
    for index, (question, text, completed) in enumerate(inputs):
        prediction = {**question, 'target': question.get('target', question['answer']),
                      'text': text, 'completed': completed, 'question_index': index % 2}
        predictions.append(prediction)
        records.append({**question, 'reply': text, 'completed': completed,
                        'condition': 'full_context', 'question_index': index % 2,
                        'scores': scoring.score_baseline_reply(text, question, completed)})
    expected = scoring.score_hop_questions(predictions)
    actual = baselines.aggregate_records(records, ('condition',))[0]
    for key in ('n_questions', 'n_color_questions', 'color_accuracy', 'final_answer_accuracy',
                'whole_reply_unique_color_accuracy_legacy', 'full_reply_exact_match',
                'strict_normalized_exact_match', 'eos_completion', 'question_position_accuracy'):
        assert actual[key] == expected[key]


def test_existing_160_mixed_generations_keep_final_correctness():
    path = Path(__file__).parent / 'fixtures/mixed_baseline_scoring_160_v1.json'
    fixture = json.loads(path.read_text(encoding='utf-8'))
    assert len(fixture['rows']) == 160
    correct = 0
    for row in fixture['rows']:
        baseline = _mixed_baseline.score_reply(row['reply'], row['question'], row['completed'])
        memory = scoring.score_hop_questions([{**row['question'], 'text': row['reply'], 'completed': row['completed']}])
        assert baseline['final_answer_correct'] == row['legacy_final_answer_correct']
        assert bool(memory['final_answer_accuracy']) == row['legacy_final_answer_correct']
        correct += baseline['final_answer_correct']
    assert correct == 37


class FakeTokenizer:
    eos_token_id = 151645
    pad_token_id = 151643

    def __init__(self, labeled):
        self.labeled = labeled
        self.messages = []
        self.tokenize_calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.messages.append((messages, kwargs))
        return json.dumps(messages)

    def __call__(self, prompts, **kwargs):
        import torch
        self.tokenize_calls.append(kwargs)
        assert len(prompts) == 2
        return {'input_ids': torch.tensor([[31, 32, 33], [self.pad_token_id, self.pad_token_id, 41]]),
                'attention_mask': torch.tensor([[1, 1, 1], [0, 0, 1]])}

    def decode(self, ids, **kwargs):
        assert kwargs == {'skip_special_tokens': True}
        answer = 'RED' if ids == [501] else 'blue.'
        return ('Answer: ' if self.labeled else '') + answer


class FakeModel:
    def __init__(self, *, corrupt_prefix=False, context=128):
        self.config = SimpleNamespace(max_position_embeddings=context)
        self.generation_config = SimpleNamespace(do_sample=True, num_beams=4)
        self.corrupt_prefix = corrupt_prefix
        self.calls = []

    def generate(self, **kwargs):
        import torch
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        assert kwargs['input_ids'].device.type == 'cpu'
        self.calls.append(kwargs)
        # Deliberately hostile model defaults must not choose sampling/beam search.
        assert kwargs['do_sample'] is False and kwargs['num_beams'] == 1
        assert kwargs['num_return_sequences'] == 1
        assert 'generation_config' not in kwargs
        suffix = torch.tensor([[501, 151645, 151643], [502, 503, 151645]])
        result = torch.cat((kwargs['input_ids'], suffix), dim=1)
        if self.corrupt_prefix:
            result[0, 0] = 999
        return result


def run_fake_probe(kind, tmp_path, monkeypatch, *, corrupt_prefix=False, context=128):
    document = {'examples': [example('red', identifier='a', labeled=kind == 'mixed'),
                              example('blue', identifier='b', labeled=kind == 'mixed')]}
    data = tmp_path / 'input.json'
    data.write_text(json.dumps(document), encoding='utf-8')
    tokenizer, model = FakeTokenizer(kind == 'mixed'), FakeModel(corrupt_prefix=corrupt_prefix, context=context)
    loads = []

    def load(args, manifest):
        loads.append(args)
        manifest['model'] = {'cpu_test_stub': True}
        return model, tokenizer

    monkeypatch.setattr(baselines, '_load_frozen_backbone', load)
    result = baselines.run_baseline({'baseline': kind, 'data': str(data), 'out': str(tmp_path / 'out'),
                                    'model': str(tmp_path / 'unused-model'), 'device': 'cpu',
                                    'splits': ['validation'], 'conditions': ['full_context', 'query_only'],
                                    'batch_size': 2, 'max_new_tokens': 8})
    return result, model, tokenizer, loads, document


@pytest.mark.parametrize('kind', ['hops', 'mixed'])
def test_one_runner_generates_versions_and_preserves_task_prompts(kind, tmp_path, monkeypatch):
    result, model, tokenizer, loads, document = run_fake_probe(kind, tmp_path, monkeypatch)
    assert len(loads) == 1 and len(model.calls) == 2
    manifest = json.loads((tmp_path / 'out/manifest.json').read_text())
    rows = [json.loads(line) for line in (tmp_path / 'out/predictions.jsonl').read_text().splitlines()]
    assert manifest['status'] == result['status'] == 'complete'
    assert len(rows) == manifest['expected_generations'] == result['n_generations'] == 4
    assert manifest['scoring_version'] == result['scoring_version'] == scoring.SCORING_VERSION
    assert manifest['generation_protocol_version'] == baselines.GENERATION_PROTOCOL_VERSION
    assert manifest['decode']['do_sample'] is False
    assert manifest['selected_example_ids'] == ['a', 'b']
    assert manifest['selected_episode_ids'] == ['world-a', 'world-b']
    assert manifest['independent_examples_no_cross_question_history'] is True
    assert manifest['answer_contracts'] == ['final_labeled_line' if kind == 'mixed' else 'normalized_full_reply']
    assert [row['prompt_token_ids'] for row in rows[:2]] == [[31, 32, 33], [41]]
    assert [row['reply_token_ids'] for row in rows[:2]] == [[501], [502, 503]]
    assert [row['generated_through_eos_ids'] for row in rows[:2]] == [[501, 151645], [502, 503, 151645]]
    assert all(row['batch_padded_prompt_width'] == 3 and row['completed'] for row in rows)
    assert all(row['pad_tokens_generated_before_eos'] == 0 for row in rows)
    assert all(metric['final_answer_accuracy'] == 0.5 for metric in result['metrics_by_condition'])
    for index, (messages, kwargs) in enumerate(tokenizer.messages):
        condition = 'full_context' if index < 2 else 'query_only'
        adapter = _hop_baseline if kind == 'hops' else _mixed_baseline
        assert messages == adapter.build_messages(document['examples'][index % 2], condition)
        assert [message['role'] for message in messages] == (['system', 'user'] if kind == 'hops' else ['user'])
        assert kwargs == {'tokenize': False, 'add_generation_prompt': True, 'enable_thinking': False}
    for kwargs in tokenizer.tokenize_calls:
        assert kwargs['padding'] is True and kwargs['truncation'] is False and kwargs['add_special_tokens'] is False
    for name, digest in manifest['source_sha256'].items():
        assert hashlib.sha256((tmp_path / 'out/source_snapshot' / name).read_bytes()).hexdigest() == digest
    assert json.loads((tmp_path / 'input.json').read_text()) == document


@pytest.mark.parametrize('kind', ['hops', 'mixed'])
def test_shared_generation_rejects_changed_input_prefix(kind, tmp_path, monkeypatch):
    with pytest.raises(AssertionError, match='exact padded input prefix'):
        run_fake_probe(kind, tmp_path, monkeypatch, corrupt_prefix=True)


@pytest.mark.parametrize('kind', ['hops', 'mixed'])
def test_shared_generation_refuses_truncation(kind, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='truncation is forbidden'):
        run_fake_probe(kind, tmp_path, monkeypatch, context=4)
