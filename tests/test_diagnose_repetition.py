"""Lifecycle tests for full-turn repetition using a frozen tiny CPU Qwen3."""
import copy
import unittest
from unittest.mock import patch

import torch

from looped_delta_ngram.eval.conditions import counterfactual_samples
from looped_delta_ngram.diagnostics.repetition import (assert_original_cycle_parity, cycle_turns,
                                 repeated_trajectory, run_cycle, select_samples, states_equal)
from looped_delta_ngram.data.worlds import controlled_dataset
from helpers_cpu import tiny_pilot


def sample():
    return {'id': 'repeat-test',
            'world': [['Mira', 'red'], ['Lena', 'blue'], ['Nora', 'green'], ['Tara', 'yellow']],
            'facts': ['Mira has a red key.', 'Lena has a blue key.',
                      'Nora has a green key.', 'Tara has a yellow key.'],
            'questions': [{'question': "What color is Mira's key?", 'target': 'Mira has a red key.',
                           'color': 'red', 'entity': 'Mira'},
                          {'question': "What color is Lena's key?", 'target': 'Lena has a blue key.',
                           'color': 'blue', 'entity': 'Lena'}]}


class RepetitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def pilot(self, mode='recompose'):
        pilot = tiny_pilot(mode, score_mode='cosine', temperature=0.2,
                           gate_policy='question_only', diagnostics=False)
        pilot.requires_grad_(False)
        return pilot

    def immediate_eos(self, pilot):
        def logit(hidden):
            value = hidden.new_full((256,), -50.0)
            value[pilot.eos] = 50.0
            return value
        return logit

    @torch.no_grad()
    def test_n1_matches_original_episode_and_fresh_reset_exactly(self):
        for mode in ('recompose', 'hidden_feedback'):
            for training in (False, True):
                with self.subTest(mode=mode, training=training):
                    pilot = self.pilot(mode)
                    with patch.object(pilot, 'logit', self.immediate_eos(pilot)):
                        state, loss, predictions = run_cycle(pilot, pilot.mem.empty(sample()['id']),
                                                             sample(), training=training)
                        parity = assert_original_cycle_parity(pilot, sample(), training,
                                                               state, loss, predictions)
                    self.assertTrue(parity['predictions_and_token_ids_exact'])
                    self.assertTrue(parity['mean_ce_exact'])
                    self.assertTrue(parity['delta_counts_commits_events_beta_values_exact'])
                    self.assertEqual(state.commits, {'D1': 6, 'D2': 2, 'D3': 6})

    @torch.no_grad()
    def test_memory_continues_across_cycles_with_cumulative_commits(self):
        pilot = self.pilot()
        with patch.object(pilot, 'episode', side_effect=AssertionError('must not reset through episode')):
            records, parity = repeated_trajectory(pilot, sample(), 4, training=True, check_parity=False)
        self.assertIsNone(parity)
        for cycle, record in enumerate(records, start=1):
            self.assertEqual(record['begin_commits'], {'D1': 6*(cycle-1), 'D2': 2*(cycle-1), 'D3': 6*(cycle-1)})
            self.assertEqual(record['end_commits'], {'D1': 6*cycle, 'D2': 2*cycle, 'D3': 6*cycle})
            self.assertEqual(record['cycle_commits'], {'D1': 6, 'D2': 2, 'D3': 6})
            self.assertEqual(len(record['predictions']), 6)
            self.assertEqual([p['turn_type'] for p in record['predictions']], ['fact']*4+['question']*2)

    @torch.no_grad()
    def test_each_turn_starts_fresh_kv_even_when_memory_continues(self):
        pilot = self.pilot()
        run_base = pilot.run_base
        first_prefix_cache = []

        def spy(*args, **kwargs):
            if kwargs.get('capture_entry') is not None:
                cache = kwargs.get('cache', args[1] if len(args) > 1 else None)
                first_prefix_cache.append(cache)
            return run_base(*args, **kwargs)

        with patch.object(pilot, 'run_base', spy):
            repeated_trajectory(pilot, sample(), 2, training=True, check_parity=False)
        self.assertEqual(len(first_prefix_cache), 12)
        self.assertTrue(all(cache is None for cache in first_prefix_cache))

    @torch.no_grad()
    def test_teacher_forced_state_cannot_contaminate_free_trajectory(self):
        pilot = self.pilot()
        with patch.object(pilot, 'logit', self.immediate_eos(pilot)):
            free_before, _ = repeated_trajectory(pilot, sample(), 2, training=False, check_parity=False)
            repeated_trajectory(pilot, sample(), 2, training=True, check_parity=False)
            free_after, _ = repeated_trajectory(pilot, sample(), 2, training=False, check_parity=False)
        self.assertEqual(free_before, free_after)
        self.assertEqual(free_after[0]['begin_commits'], {'D1': 0, 'D2': 0, 'D3': 0})

    @torch.no_grad()
    def test_free_trajectory_ignores_question_gold_targets(self):
        pilot = self.pilot()
        changed = copy.deepcopy(sample())
        for qa in changed['questions']:
            qa['target'] = 'UNOBSERVED TARGET SHOULD NOT BE WRITTEN'
            qa['color'] = 'yellow'
        with patch.object(pilot, 'logit', self.immediate_eos(pilot)):
            first, _, preds_a = run_cycle(pilot, pilot.mem.empty(sample()['id']), sample(), training=False)
            second, _, preds_b = run_cycle(pilot, pilot.mem.empty(sample()['id']), changed, training=False)
        self.assertTrue(states_equal(first, second))
        self.assertEqual([p['generated_token_ids'] for p in preds_a], [p['generated_token_ids'] for p in preds_b])

    def test_default_selection_covers_eight_worlds_before_alternate_questions(self):
        data = controlled_dataset()
        selected = select_samples(data['train'])
        worlds = {tuple(sorted(tuple(pair) for pair in s['world'])) for s in selected}
        self.assertEqual(len(selected), 8)
        self.assertEqual(len(worlds), 8)
        self.assertEqual(len(select_samples(data['train'], 0)), 16)
        self.assertEqual(len(select_samples(data['train'], 4)), 4)

    def test_counterfactual_whole_cycle_labels_are_aligned_without_mutation(self):
        original = sample()
        before = copy.deepcopy(original)
        cf = counterfactual_samples([original])[0]
        turns = cycle_turns(cf)
        self.assertEqual(original, before)
        self.assertEqual(turns[0]['question'], 'Mira has a blue key.')
        self.assertEqual(turns[0]['target'], 'Noted. Mira has a blue key.')
        self.assertEqual(turns[4]['target'], 'Mira has a blue key.')
        self.assertEqual(turns[4]['color'], 'blue')


if __name__ == '__main__':
    unittest.main(verbosity=2)
