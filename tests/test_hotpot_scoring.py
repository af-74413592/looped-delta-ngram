"""Hotpot answer contracts, canonical baseline integration, and weighted CE."""
import json
from types import SimpleNamespace

import pytest

from looped_delta_ngram.eval import baselines, scoring


def question(answer='Beatles', identifier='q'):
    return {'id': identifier, 'question': 'Which band? Give only the short answer.',
            'answer': answer, 'target': answer, 'allowed_answers': [answer],
            'final_answer_prefix': None, 'scoring_profile': 'hotpot_answer_v1',
            'family': 'hotpot_bridge', 'output_style': 'answer_only', 'hop': 2}


@pytest.mark.parametrize('prediction,answer,em,f1', [
    ('The BEATLES!', 'Beatles', True, 1.0),
    ('red blue blue', 'red red blue', False, 2 / 3),
    ('red blue green', 'blue', False, 0.5),
    ('yes indeed', 'yes', False, 0.0),
    ('no', 'no answer', False, 0.0),
    ('no answer', 'noanswer', False, 0.0),
    ('No!', 'no', True, 1.0),
    ('the', '', True, 0.0),
    ('', 'Beatles', False, 0.0),
    ('Answer: Beatles', 'Beatles', False, 2 / 3),
    ('Straße', 'STRASSE', False, 0.0),
])
def test_official_hotpot_normalization_multiset_and_special_answer_rules(prediction, answer, em, f1):
    result = scoring.hotpot_answer_scores(prediction, answer)
    assert result['exact_match'] is em
    assert result['f1'] == pytest.approx(f1)
    assert 0 <= result['precision'] <= 1 and 0 <= result['recall'] <= 1


def test_hotpot_profile_is_shared_but_strict_auxiliary_is_not_redefined():
    qa = question()
    text = 'The BEATLES!'
    memory = scoring.score_questions([{**qa, 'text': text, 'completed': True}])
    baseline = scoring.score_baseline_reply(text, qa, True)
    assert memory['final_answer_accuracy'] == 1.0 and baseline['final_answer_correct']
    assert memory['answer_f1'] == baseline['answer_f1'] == 1.0
    assert memory['strict_normalized_exact_match'] == 0.0
    assert baseline['strict_normalized_exact'] is False
    assert memory['scoring_version'] == baseline['scoring_version'] == scoring.HOTPOT_SCORING_VERSION
    assert memory['scoring_profile'] == baseline['scoring_profile'] == 'hotpot_answer_v1'
    assert baseline['answer_contract'] == 'hotpot_normalized_full_reply'
    ordinary = {key: value for key, value in qa.items() if key != 'scoring_profile'}
    original = scoring.score_baseline_reply(text, ordinary, True)
    assert original['final_answer_correct'] is False
    assert original['scoring_version'] == scoring.SCORING_VERSION
    assert 'answer_f1' not in original and 'scoring_profile' not in original


@pytest.mark.parametrize('change', [
    {'scoring_profile': 'unknown'}, {'target': 'Answer: Beatles'},
    {'final_answer_prefix': 'Answer:'}, {'answer_aliases': ['Fab Four']},
])
def test_hotpot_profile_refuses_silent_contract_changes(change):
    with pytest.raises(ValueError):
        scoring.score_baseline_reply('Beatles', {**question(), **change}, True)


def episode(identifier='e', answer='Beatles', split='validation'):
    return {'id': identifier, 'episode_format': 'generic', 'split': split,
            'facts': ['Title: Band\nComplete material.\nACK_SENTINEL'],
            'baseline_facts': ['Title: Band\nComplete material.'],
            'questions': [question(answer, identifier + '-q')],
            'metadata': {'supporting_fact': 'SECRET_SUPPORT'}}


def test_generic_projection_preserves_order_all_paragraphs_and_profile():
    samples = [episode('z'), episode('a')]
    samples[0]['facts'].append('Other paragraph. ACK_SENTINEL')
    samples[0]['baseline_facts'].append('Other paragraph.')
    samples[0]['questions'].append(question('another', 'z-q2'))
    jobs = baselines.normalize_examples(samples)
    assert [job['id'] for job in jobs] == ['z-q', 'z-q2', 'a-q']
    assert jobs[0]['facts'] == samples[0]['baseline_facts']
    assert jobs[0]['scoring_profile'] == 'hotpot_answer_v1'
    selected = baselines._GenericEpisodeAdapter.select_examples(jobs, ['validation'], 1)
    assert [job['id'] for job in selected] == ['z-q', 'z-q2']
    full = baselines._GenericEpisodeAdapter.build_messages(jobs[0], 'full_context')
    query = baselines._GenericEpisodeAdapter.build_messages(jobs[0], 'query_only')
    assert 'Title: Band\nComplete material.\nOther paragraph.' in full[0]['content']
    assert 'ACK_SENTINEL' not in str(full) and 'SECRET_SUPPORT' not in str(full)
    assert query == [{'role': 'user', 'content': samples[0]['questions'][0]['question']}]


def test_generic_projection_rejects_dropped_paragraphs_and_duplicate_questions():
    sample = episode()
    sample['baseline_facts'] = []
    with pytest.raises(ValueError, match='complete ordered paragraph count'):
        baselines.normalize_examples([sample])
    with pytest.raises(ValueError, match='duplicate baseline question id'):
        baselines.normalize_examples([episode(), episode()])


class FakeTokenizer:
    eos_token_id, pad_token_id = 151645, 151643

    def __init__(self):
        self.messages = []

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {'tokenize': False, 'add_generation_prompt': True, 'enable_thinking': False}
        self.messages.append(messages)
        return json.dumps(messages)

    def __call__(self, prompts, **kwargs):
        import torch
        assert kwargs['truncation'] is False
        assert len(prompts) == 2
        return {'input_ids': torch.tensor([[1, 2], [3, 4]]), 'attention_mask': torch.ones(2, 2, dtype=torch.long)}

    def decode(self, ids, **kwargs):
        return 'The Beatles!' if ids == [501] else 'no indeed'


class FakeModel:
    config = SimpleNamespace(max_position_embeddings=128)

    def __init__(self):
        self.calls = 0

    def generate(self, **kwargs):
        import torch
        self.calls += 1
        assert kwargs['do_sample'] is False and kwargs['num_beams'] == 1
        return torch.cat([kwargs['input_ids'], torch.tensor([[501, 151645], [502, 151645]])], dim=1)


def test_generic_hotpot_uses_shared_runner_and_profiled_artifacts(tmp_path, monkeypatch):
    data = tmp_path / 'data.json'
    data.write_text(json.dumps([episode('z'), episode('a', 'no')]), encoding='utf-8')
    model, tokenizer, calls = FakeModel(), FakeTokenizer(), []

    def load(args, manifest):
        calls.append(args)
        manifest['model'] = {'cpu_stub': True}
        return model, tokenizer

    monkeypatch.setattr(baselines, '_load_frozen_backbone', load)
    result = baselines.run_baseline({'baseline': 'generic', 'data': str(data), 'out': str(tmp_path / 'out'),
                                    'model': str(tmp_path / 'unused-model'), 'device': 'cpu', 'batch_size': 2,
                                    'max_new_tokens': 8, 'splits': ['validation']})
    manifest = json.loads((tmp_path / 'out/manifest.json').read_text())
    rows = [json.loads(line) for line in (tmp_path / 'out/predictions.jsonl').read_text().splitlines()]
    assert len(calls) == 1 and model.calls == 2
    assert manifest['selected_example_ids'] == ['z-q', 'a-q']
    assert manifest['scoring_version'] == result['scoring_version'] == scoring.HOTPOT_SCORING_VERSION
    assert manifest['answer_contracts'] == ['hotpot_normalized_full_reply']
    assert len(rows) == 4 and all(row['scoring_profile'] == 'hotpot_answer_v1' for row in rows)
    assert all(row['scores']['scoring_version'] == scoring.HOTPOT_SCORING_VERSION for row in rows)
    for metric in result['metrics_by_condition']:
        assert metric['final_answer_accuracy'] == metric['answer_f1'] == 0.5
        assert metric['strict_normalized_exact_match'] == 0.0
        assert metric['n_answer_f1_questions'] == 2
    assert 'ACK_SENTINEL' not in str(tokenizer.messages) and 'SECRET_SUPPORT' not in str(tokenizer.messages)


def test_generic_validate_only_never_loads_a_model(tmp_path, monkeypatch):
    data = tmp_path / 'data.json'
    data.write_text(json.dumps([episode('e1'), episode('e2')]), encoding='utf-8')

    def forbidden_load(*args):
        raise AssertionError('validate_only must not load the model')

    monkeypatch.setattr(baselines, '_load_frozen_backbone', forbidden_load)
    result = baselines.run_baseline({'baseline': 'generic', 'data': str(data), 'out': str(tmp_path / 'out'),
                                    'validate_only': True, 'eval_size': 1})
    assert result['selected_examples'] == 1 and result['model_loaded'] is False
    assert result['scoring_profile'] == 'hotpot_answer_v1'


def loss_record(identifier, fact_losses, question_losses, policy='balanced_turn_types'):
    tf, free = [], []
    for kind, losses in [('fact', fact_losses), ('question', question_losses)]:
        for index, value in enumerate(losses):
            pred = {'episode': identifier, 'split': 'validation', 'turn_type': kind,
                    'text': 'Beatles', 'target': 'Beatles', 'completed': True,
                    'gate_probability': 0.8, 'gate_hard': True, 'gate_executed': True,
                    'teacher_forced_ce': value}
            if kind == 'question':
                pred.update(question(identifier=identifier + '-q' + str(index)),
                            question_index=index, family='selected' if index == 0 else 'other')
            tf.append(pred)
            free.append({key: item for key, item in pred.items() if key != 'teacher_forced_ce'})
    return {'episode': identifier, 'predictions': free, 'teacher_forced_predictions': tf,
            'memory': {'registered_rows': 3}, 'loss_aggregation': policy}


def test_balanced_summary_recomputes_selected_question_objective_per_episode():
    records = [loss_record('e1', [2, 4], [10, 100]), loss_record('e2', [8], [2])]
    result = scoring.summarize_episodes(records, family='selected')
    # Episode means are ((2+4)/2+10)/2=6.5 and (8+2)/2=5; then mean episodes.
    assert result['teacher_forced_ce'] == 5.75
    assert result['teacher_forced_ce_unweighted_turn_mean'] == 26 / 5
    assert result['ce_aggregation'] == 'mean_of_episode_balanced_turn_type_CE_including_EOS'
    assert result['teacher_forced_ce_by_turn_type'] == {'fact': 14 / 3, 'question': 6.0}
    assert result['final_answer_accuracy'] == result['answer_f1'] == 1.0


def test_original_per_turn_summary_has_no_new_loss_fields():
    record = loss_record('e', [2, 4], [10], 'per_turn_mean')
    result = scoring.summarize_episodes([record])
    assert result['teacher_forced_ce'] == 16 / 3
    assert result['ce_aggregation'] == 'mean_of_turn_mean_token_CE_including_EOS'
    assert 'teacher_forced_ce_unweighted_turn_mean' not in result and 'loss_aggregations' not in result


def test_mixed_scoring_summary_versions_and_f1_denominator_are_explicit():
    hotpot = {**question(), 'text': 'The Beatles!', 'completed': True}
    ordinary = {**question('red'), 'text': 'red', 'completed': True}
    ordinary.pop('scoring_profile')
    result = scoring.score_questions([hotpot, ordinary])
    assert result['final_answer_accuracy'] == result['answer_f1'] == 1.0
    assert result['n_answer_f1_questions'] == 1
    assert result['scoring_profile'] == 'mixed'
    assert result['scoring_profiles'] == [scoring.SCORING_VERSION, 'hotpot_answer_v1']
