"""CPU checks for explicit fact replies and balanced episodic CE.

The tiny backbone tests exercise the real writers and causal decode path. They
check protocol mechanics, not Hotpot performance or real-model tokenization.
"""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from helpers_cpu import tiny_pilot
from looped_delta_ngram.data.schema import normalize_document, normalize_episode
from looped_delta_ngram.memory.state import MemoryState
from looped_delta_ngram.model.episode import model_turns, run_episode


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def sample(*, explicit=True):
    result = {
        'id': 'public-title-episode', 'episode_format': 'generic', 'split': 'train',
        'facts': ['Title: Orion\nOrion was born in Aster Grove.',
                  'Title: Aster Grove\nAster Grove is in Norland.'],
        'questions': [{'question': 'In which country was Orion born?',
                       'target': 'Norland', 'answer': 'Norland'}],
    }
    if explicit:
        result.update(fact_targets=['Noted: Orion.', 'Noted: Aster Grove.'],
                      loss_aggregation='balanced_turn_types')
        result['questions'][0]['scoring_profile'] = 'hotpot_answer_v1'
    return result


def prewarm(pilot, turns):
    # ToyTokenizer grows a vocabulary; establish it before comparisons so the
    # order of test instrumentation cannot change IDs.
    for turn in turns:
        pilot.ids(pilot.tokenizer.apply_chat_template([{'role': 'user', 'content': turn['question']}]))
        pilot.ids(turn['target'])


def assert_state_exact(left, right):
    assert left.owner == right.owner
    assert left.counts == right.counts
    assert left.commits == right.commits
    assert left.events == right.events
    assert set(left.delta) == set(right.delta)
    for row in left.delta:
        torch.testing.assert_close(left.delta[row], right.delta[row], rtol=0, atol=0)
    for stage in left.beta_values:
        assert len(left.beta_values[stage]) == len(right.beta_values[stage])
        for a, b in zip(left.beta_values[stage], right.beta_values[stage]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_optional_fields_are_lossless_and_do_not_construct_user_inputs():
    source = sample()
    source['fact_targets'] = ['  OUTPUT_ONLY_A\n', 'OUTPUT_ONLY_B']
    original = deepcopy(source)
    episode = normalize_document([source])[0]
    assert source == original
    assert normalize_episode(episode) == episode
    turns = model_turns(episode)
    assert [t['question'] for t in turns] == source['facts'] + [source['questions'][0]['question']]
    assert [t['target'] for t in turns[:2]] == source['fact_targets']
    assert all('OUTPUT_ONLY' not in t['question'] for t in turns)
    assert all('scoring_profile' not in t for t in turns)
    episode['fact_targets'][0] = 'changed'
    assert source == original


@pytest.mark.parametrize('targets', [None, 'reply', ['one'], ['one', 'two', 'three'],
                                    ['', 'two'], [' \t\n', 'two'], ['one', 3]])
def test_invalid_fact_targets_fail_before_model_execution(targets):
    source = sample()
    source['fact_targets'] = targets
    with pytest.raises(ValueError, match='fact_targets'):
        run_episode(SimpleNamespace(), source, True, 'dense', 0.0, False, 'correct', None)


@pytest.mark.parametrize('policy', [None, '', 'token_mean', ['balanced_turn_types'], 1])
def test_unknown_loss_policy_fails_before_model_execution(policy):
    source = sample()
    source['loss_aggregation'] = policy
    with pytest.raises(ValueError, match='loss_aggregation'):
        run_episode(SimpleNamespace(), source, True, 'dense', 0.0, False, 'correct', None)


@pytest.mark.parametrize('mode', ['recompose', 'hidden_feedback'])
def test_default_matches_historical_turn_targets_mean_memory_and_gradients(mode):
    source = sample(explicit=False)
    # Independent reference: the pre-extension protocol was fact copying,
    # followed by QA, and an unweighted mean of the returned turn losses.
    old_turns = [{'question': fact, 'target': 'Noted. ' + fact, 'turn_type': 'fact'}
                 for fact in source['facts']]
    old_turns += [{**source['questions'][0], 'turn_type': 'question'}]
    pilot = tiny_pilot(mode, retrieval_space='full_table')
    prewarm(pilot, old_turns)
    reference = deepcopy(pilot)
    loss, predictions, state = pilot.episode(source, training=True, retrieval_mode='dense', alpha=0)
    old_state = reference.mem.empty(source['id'])
    old_losses = []
    for turn in old_turns:
        old_state, turn_loss, _ = reference.answer(old_state, turn, True, 'dense', 0)
        old_losses.append(turn_loss)
    old_loss = torch.stack(old_losses).mean()
    torch.testing.assert_close(loss, old_loss, rtol=0, atol=0)
    assert_state_exact(state, old_state)
    assert [p['target'] for p in predictions] == [t['target'] for t in old_turns]
    assert pilot.last_loss_aggregation == 'per_turn_mean'
    assert all('episode_loss_aggregation' not in p and 'scoring_profile' not in p for p in predictions)
    loss.backward()
    old_loss.backward()
    for (name, actual), (_, expected) in zip(pilot.named_parameters(), reference.named_parameters()):
        if expected.grad is None:
            assert actual.grad is None, name
        else:
            torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0, msg=name)


class ScalarLossPilot:
    """Inject independent differentiable turn losses to audit reduction weights."""
    def __init__(self, losses):
        self.mem = SimpleNamespace(empty=lambda owner: MemoryState(owner))
        self.losses = losses
        self.cursor = 0
        self.last_reply_ids = ()
        self.diagnostics = False

    def answer(self, state, qa, training, *args, **kwargs):
        loss = self.losses[self.cursor]
        self.cursor += 1
        return state, loss, {'text': '', 'completed': True, 'tokens': 0, 'token_metrics': {}}


@pytest.mark.parametrize('fact_count,question_count,policy', [
    (20, 1, 'balanced_turn_types'), (20, 1, 'per_turn_mean'),
    (3, 0, 'balanced_turn_types'), (0, 3, 'balanced_turn_types'),
])
def test_reduction_has_correct_value_and_per_turn_gradient(fact_count, question_count, policy):
    values = torch.arange(1, fact_count + question_count + 1, dtype=torch.float64, requires_grad=True)
    source = {'id': 'weights', 'episode_format': 'generic',
              'facts': [f'fact {i}' for i in range(fact_count)],
              'questions': [{'question': f'question {i}', 'target': 'answer', 'answer': 'answer'}
                            for i in range(question_count)], 'loss_aggregation': policy}
    pilot = ScalarLossPilot(values)
    loss, predictions, _ = run_episode(pilot, source, True, 'dense', 0, False, 'correct', None)
    if policy == 'balanced_turn_types' and fact_count and question_count:
        expected_weights = [0.5 / fact_count] * fact_count + [0.5 / question_count] * question_count
    else:
        expected_weights = [1 / len(values)] * len(values)
    expected_weights = torch.tensor(expected_weights, dtype=values.dtype)
    torch.testing.assert_close(loss, (values.detach() * expected_weights).sum(), rtol=1e-15, atol=1e-15)
    loss.backward()
    torch.testing.assert_close(values.grad, expected_weights, rtol=0, atol=0)
    assert pilot.last_loss_aggregation == policy
    assert all(p['episode_loss_aggregation'] == policy for p in predictions)
    if fact_count:
        assert pilot.last_loss_breakdown['fact'] == float(values[:fact_count].detach().mean())
    if question_count:
        assert pilot.last_loss_breakdown['question'] == float(values[fact_count:].detach().mean())


@pytest.mark.parametrize('mode', ['recompose', 'hidden_feedback'])
def test_free_generation_never_tokenizes_targets_and_starts_after_tf_with_empty_memory(mode):
    source = sample()
    source['fact_targets'] = ['OUTPUT_ONLY_ALPHA', 'OUTPUT_ONLY_BETA']
    source['questions'][0].update(target='OUTPUT_ONLY_GAMMA', answer='OUTPUT_ONLY_GAMMA')
    pilot = tiny_pilot(mode, retrieval_space='full_table')
    turns = model_turns(normalize_episode(source))
    prewarm(pilot, turns)
    free_ids = pilot.ids('An actual generated reply.')
    original_answer, original_ids = pilot.answer, pilot.ids
    starts, user_inputs = [], []

    def observe_answer(state, qa, training, *args, **kwargs):
        if not user_inputs or len(user_inputs) == len(turns):
            starts.append((state, dict(state.commits), len(state.delta)))
        user_inputs.append(qa['question'])
        return original_answer(state, qa, training, *args, **kwargs)

    pilot.answer = observe_answer
    with torch.no_grad():
        _, _, tf_state = pilot.episode(source, training=True, retrieval_mode='dense', alpha=0)
    tf_snapshot = deepcopy(tf_state)
    targets = {turn['target'] for turn in turns}

    def forbid_target_ids(text):
        assert text not in targets, 'free generation attempted to tokenize a target'
        return original_ids(text)

    pending = iter((free_ids + [pilot.eos]) * len(turns))

    def actual_generated_logits(hidden):
        logits = hidden.new_full((pilot.base.config.vocab_size,), -1000)
        logits[next(pending)] = 1000
        return logits

    pilot.ids = forbid_target_ids
    pilot.logit = actual_generated_logits
    with torch.no_grad():
        loss, predictions, state = pilot.episode(source, training=False, retrieval_mode='dense', alpha=0,
                                                max_tokens=len(free_ids) + 1)
    assert loss is None
    assert user_inputs[:len(turns)] == user_inputs[len(turns):] == [t['question'] for t in turns]
    assert len(starts) == 2 and starts[0][0] is not starts[1][0]
    assert all(not any(counts.values()) and rows == 0 for _, counts, rows in starts)
    assert_state_exact(tf_snapshot, tf_state)
    assert state.commits['D3'] == len(turns)
    assert all(p['generated_token_ids'] == free_ids for p in predictions)
    assert predictions[-1]['scoring_profile'] == 'hotpot_answer_v1'
    assert all('scoring_profile' not in p for p in predictions[:-1])


@pytest.mark.parametrize('mode', ['recompose', 'hidden_feedback'])
def test_balanced_objective_keeps_future_qa_gradient_to_fact_w3(mode):
    source = sample()
    pilot = tiny_pilot(mode, retrieval_space='full_table')
    prewarm(pilot, model_turns(normalize_episode(source)))
    answer, turn_losses = pilot.answer, []

    def capture(*args, **kwargs):
        state, loss, prediction = answer(*args, **kwargs)
        turn_losses.append(loss)
        return state, loss, prediction

    pilot.answer = capture
    objective, predictions, state = pilot.episode(source, training=True, retrieval_mode='dense', alpha=0)
    parameters = tuple(pilot.mem.W3.parameters())
    own_grads = torch.autograd.grad(turn_losses[0], parameters, retain_graph=True, allow_unused=True)
    assert all(value is None for value in own_grads)
    qa_grads = torch.autograd.grad(turn_losses[-1], parameters, retain_graph=True, allow_unused=True)
    assert sum(float(value.abs().sum()) for value in qa_grads if value is not None) > 0
    expected = (torch.stack(turn_losses[:-1]).mean() + turn_losses[-1]) / 2
    expected_grads = torch.autograd.grad(expected, parameters, retain_graph=True, allow_unused=True)
    objective.backward()
    for parameter, expected_grad in zip(parameters, expected_grads):
        if expected_grad is None:
            assert parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, expected_grad, rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in pilot.base.parameters())
    assert state.commits['D3'] == 3
    assert [p['target'] for p in predictions[:2]] == source['fact_targets']
