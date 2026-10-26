"""No-recall control boundaries using the unchanged tiny CPU Qwen runner."""
import ast
from contextlib import ExitStack
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from looped_delta_ngram.diagnostics.no_recall import evaluate_control
from looped_delta_ngram.eval.conditions import get_condition
from looped_delta_ngram.eval.evaluate import evaluate
from test_diagnose_repetition import sample
from helpers_cpu import tiny_pilot


class NoRecallControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def pilot(self):
        pilot = tiny_pilot(score_mode='cosine', temperature=0.2,
                           gate_policy='question_only', diagnostics=True)
        pilot.requires_grad_(False).eval()
        return pilot

    def test_control_skips_new_loop_but_preserves_native_D1_reply_and_D3(self):
        pilot = self.pilot()
        def eos_logits(hidden):
            value = hidden.new_full((256,), -50.)
            value[pilot.eos] = 50.
            return value
        frozen = Path(__file__).resolve().parents[1] / 'tmp' / 'legacy_reference' / 'evaluate_no_recall.py'
        tree = ast.parse(frozen.read_text(encoding='utf-8'))
        original = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == 'evaluate_control')
        namespace = {'torch': torch, 'ExitStack': ExitStack, 'patch': patch}
        exec(compile(ast.Module(body=[original], type_ignores=[]), str(frozen), 'exec'), namespace)
        with patch.object(pilot, 'logit', eos_logits), patch(
                'looped_delta_ngram.diagnostics.no_recall.get_condition', wraps=get_condition) as registry:
            result = evaluate_control(pilot, [sample()], evaluate)
            original_result = namespace['evaluate_control'](pilot, [sample()], evaluate)
        registry.assert_called_once_with('no_recall')
        self.assertEqual(result, original_result)
        audit = result['no_recall_audit']
        self.assertEqual(audit['association_calls'], 0)
        self.assertEqual(audit['F2_calls'], 0)
        self.assertEqual(audit['D2_commits'], 0)
        self.assertEqual(audit['fresh_turn_prefills'], 12)
        self.assertEqual(audit['D1_commits'], 12)
        self.assertEqual(audit['D3_commits'], 12)
        self.assertGreater(audit['native_read_calls'], 12)
        self.assertEqual(len(result['predictions']), 6)
        self.assertIn('color_ce', result['teacher_forced_token_metrics']['question'])
        self.assertTrue(all(not p['gate_executed'] for p in result['predictions']))
        self.assertFalse(pilot.no_recall)

    def test_unexpected_association_is_rejected_and_pilot_restored(self):
        pilot = self.pilot()
        retrieve = pilot.mem.retrieve
        def invalid_evaluation(current, samples):
            current.mem.retrieve(None, None)
        for previous in (False, True):
            with self.subTest(previous=previous):
                pilot.no_recall = previous
                with self.assertRaisesRegex(AssertionError, 'association executed'):
                    evaluate_control(pilot, [sample()], invalid_evaluation)
                self.assertEqual(pilot.no_recall, previous)
                self.assertEqual(pilot.mem.retrieve, retrieve)


if __name__ == '__main__':
    unittest.main(verbosity=2)
