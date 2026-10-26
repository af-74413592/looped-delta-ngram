"""CPU checks for the actual-Pilot gate graph diagnostic (no optimizer)."""
import unittest

import torch

from looped_delta_ngram.diagnostics.gate_path import (addon_fingerprint, diagnose_episode, diagnostic_turns,
                                gradient_summary)
from test_diagnose_repetition import sample
from helpers_cpu import tiny_pilot


class GatePathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def pilot(self):
        pilot = tiny_pilot('recompose', score_mode='cosine', temperature=0.2,
                           gate_policy='question_only', diagnostics=True)
        with torch.no_grad():
            pilot.mem.memory_gate.weight.zero_()
            pilot.mem.memory_gate.bias.fill_(2.0)
        return pilot

    def test_none_is_not_reported_as_numeric_zero(self):
        missing = gradient_summary(None)
        zero = gradient_summary(torch.tensor(0.0))
        self.assertFalse(missing['connected'])
        self.assertIsNone(missing['abs_sum'])
        self.assertEqual(missing['status'], 'unused_in_loss_graph')
        self.assertTrue(zero['connected'])
        self.assertEqual(zero['abs_sum'], 0)
        self.assertEqual(zero['status'], 'numerically_zero')

    def test_turn_whitelist_excludes_timing_supervision(self):
        turns = diagnostic_turns(sample())
        self.assertEqual([t['turn_type'] for t in turns], ['fact'] * 4 + ['question'] * 2)
        self.assertTrue(all(set(t) == {'question', 'target', 'color', 'turn_type'} for t in turns))

    def test_full_trajectory_and_same_state_pairs_preserve_parameters(self):
        pilot = self.pilot()
        before = addon_fingerprint(pilot)
        requires = {name: p.requires_grad for name, p in pilot.named_parameters()}
        progress = []
        report = diagnose_episode(pilot, sample(), progress=progress.append)
        self.assertEqual(len(progress), 6)
        self.assertTrue(report['parameters_unchanged'])
        self.assertEqual(report['addons_before_sha256'], before)
        self.assertEqual(addon_fingerprint(pilot), before)
        self.assertFalse(report['original_G_requires_grad']['mem.memory_gate.weight'])
        self.assertFalse(report['historical_question_only_constructor_G_requires_grad'])
        self.assertTrue(report['trajectory_backward_gradients']['G_weight']['connected'])
        self.assertGreater(report['trajectory_backward_gradients']['G_weight']['abs_sum'], 0)
        self.assertEqual(report['memory']['commits'], {'D1': 6, 'D2': 6, 'D3': 6})
        for row in report['turns']:
            trajectory = row['learned_trajectory']
            self.assertEqual(trajectory['gate_reason'], 'learned_st')
            self.assertTrue(trajectory['gate_executed'])
            self.assertTrue(trajectory['gradients']['current_gate_probability']['connected'])
            pairs = row['local_pairs']['conditions']
            self.assertEqual(len({p['incoming_memory_sha256'] for p in pairs.values()}), 1)
            self.assertEqual(len({p['target'] for p in pairs.values()}), 1)
            self.assertEqual(pairs['learned']['generated_token_ids'], trajectory['generated_token_ids'])
            control = pairs['question_only_structural']
            self.assertTrue(control['G_weight_requires_grad'])
            self.assertTrue(control['gate_probability_requires_grad'])
            for name in ('current_gate_probability', 'G_weight', 'G_bias'):
                self.assertFalse(control['gradients'][name]['connected'])
                self.assertIsNone(control['gradients'][name]['abs_sum'])
            self.assertEqual(control['gate_hard'], row['turn_type'] == 'question')
            self.assertEqual(pairs['forced_0']['gate_reason'], 'override')
            self.assertFalse(pairs['forced_0']['gate_hard'])
            self.assertTrue(pairs['forced_1']['gate_hard'])
            self.assertAlmostEqual(row['local_pairs']['forced_CE_1_minus_0'],
                                   pairs['forced_1']['assistant_ce'] - pairs['forced_0']['assistant_ce'])
        self.assertEqual(pilot.gate_policy, 'question_only')
        self.assertEqual({name: p.requires_grad for name, p in pilot.named_parameters()}, requires)
        self.assertTrue(all(p.grad is None for p in pilot.parameters()))

    def test_without_forced_pairs_and_closed_learned_gate_still_has_gradient_path(self):
        pilot = self.pilot()
        with torch.no_grad():
            pilot.mem.memory_gate.weight.zero_()
            pilot.mem.memory_gate.bias.fill_(-0.2)
        report = diagnose_episode(pilot, sample(), include_forced=False)
        self.assertEqual(report['memory']['commits']['D2'], 0)
        for row in report['turns']:
            trajectory = row['learned_trajectory']
            self.assertFalse(trajectory['gate_hard'])
            self.assertTrue(trajectory['gate_executed'])
            self.assertTrue(trajectory['gradients']['current_gate_probability']['connected'])
            self.assertEqual(set(row['local_pairs']['conditions']), {'learned', 'question_only_structural'})
            self.assertIsNone(row['local_pairs']['forced_CE_1_minus_0'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
