"""One registry for training evaluations, standalone evaluation, and episodes."""
from contextlib import contextmanager
from dataclasses import dataclass
import re

COLORS = ['red', 'blue', 'green', 'yellow']


@dataclass(frozen=True)
class Condition:
    name: str
    zero_history: bool = False
    mismatch: bool = False
    disabled_flag: str | None = None

    def facts(self, facts):
        if not self.mismatch:
            return facts
        translation = dict(zip(COLORS, COLORS[1:] + COLORS[:1]))
        return [re.sub(r'\b(red|blue|green|yellow)\b', lambda m: translation[m[0]], x) for x in facts]

    def before_questions(self, state):
        if not self.zero_history:
            return state, None
        import torch
        before = state.metadata()
        state = state.fork()
        state.delta = {row: torch.zeros_like(value) for row, value in state.delta.items()}
        return state, {'before_first_question': True, 'before': before, 'after': state.metadata(),
                       'later_question_D1_and_reply_D3_remain_enabled': True}

    @contextmanager
    def apply(self, pilot):
        # A correct/zero/mismatch condition leaves separately requested ablations intact.
        previous = getattr(pilot, self.disabled_flag) if self.disabled_flag else None
        if self.disabled_flag:
            setattr(pilot, self.disabled_flag, True)
        try:
            yield
        finally:
            if self.disabled_flag:
                setattr(pilot, self.disabled_flag, previous)


REGISTRY = {c.name: c for c in (
    Condition('correct'), Condition('zero', zero_history=True),
    Condition('mismatch', mismatch=True), Condition('no_recall', disabled_flag='no_recall'),
    Condition('no_d2', disabled_flag='no_d2'), Condition('no_d3', disabled_flag='no_d3'))}
CONDITIONS = tuple(REGISTRY)
ALIASES = {'zero_historical_delta': 'zero', 'mismatched_world': 'mismatch',
           'no-d2': 'no_d2', 'no-d3': 'no_d3', 'no-recall': 'no_recall'}


def get_condition(name='correct'):
    name = ALIASES.get(name, name)
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(f'unknown condition {name!r}; expected one of {CONDITIONS}') from None


def counterfactual_samples(samples):
    """Evaluation-only copied worlds, with both facts and targets consistently changed."""
    translation = dict(zip(('red', 'blue', 'green', 'yellow'), ('blue', 'green', 'yellow', 'red')))
    replace = lambda text: re.sub(r'\b(red|blue|green|yellow)\b', lambda match: translation[match[0]], text)
    result = []
    for sample in samples:
        transformed = {**sample, 'facts': [replace(fact) for fact in sample['facts']],
                       'questions': [{**qa, 'target': replace(qa['target']),
                                      'color': translation[qa['color']]} for qa in sample['questions']]}
        if 'world' in sample:
            transformed['world'] = [[name, translation[color]] for name, color in sample['world']]
        result.append(transformed)
    return result


def paired_changes(original, counterfactual):
    first = [p for p in original['predictions'] if p['turn_type'] == 'question']
    second = [p for p in counterfactual['predictions'] if p['turn_type'] == 'question']
    if len(first) != len(second):
        raise ValueError('paired evaluation question counts differ')
    def correct(prediction):
        colors = re.findall(r'\b(red|blue|green|yellow)\b', prediction['text'].lower())
        return len(set(colors)) == 1 and colors[0] == prediction['color']
    for a, b in zip(first, second):
        if (a['episode'], a['entity']) != (b['episode'], b['entity']):
            raise ValueError('counterfactual evaluation pairs are misaligned')
    return {'questions': len(first),
            'reply_change_rate': sum(a['text'] != b['text'] for a, b in zip(first, second))/max(len(first), 1),
            'both_assignments_correct_rate': sum(correct(a) and correct(b) for a, b in zip(first, second))/max(len(first), 1)}
