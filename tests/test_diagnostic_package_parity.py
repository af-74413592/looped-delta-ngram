"""Diagnostic import/dispatch boundaries and unchanged mathematical helpers."""
import ast
import contextlib
import copy
import importlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from looped_delta_ngram.diagnostics import DIAGNOSTICS, run_diagnostic

ROOT = Path(__file__).resolve().parents[1]


def definitions(path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    return {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}


def normalized_helper(node):
    result = copy.deepcopy(node)
    for child in ast.walk(result):
        if isinstance(child, ast.ImportFrom) and child.module == 'runner':
            child.module = 'looped_delta_ngram.eval.scoring'
    return ast.dump(result, include_attributes=False)


class DiagnosticPackageParityTests(unittest.TestCase):
    def test_mathematical_helpers_match_frozen_source(self):
        files = {
            'diagnose_gate_path.py': ('gate_path', {'main'}),
            'diagnose_repetition.py': ('repetition', {'main'}),
            'diagnose_distribution_gap.py': ('distribution_gap', {'main'}),
            'diagnose_rollout_shift.py': ('rollout_shift', {'main'}),
            'diagnose_readout.py': ('readout', {'main', 'diagnose'}),
            # The control now delegates its flag lifetime to the shared condition
            # registry; numerical/audit parity is checked in test_evaluate_no_recall.
            'evaluate_no_recall.py': ('no_recall', {'main', 'evaluate_control'}),
            'analysis_audit.py': ('audit', set()),
            'analyze_distribution_comparison.py': ('distribution_comparison', {'main'}),
            'retrieval_gradient_probe.py': ('retrieval_gradients', set()),
            'provenance_diagnostics.py': ('provenance', set()),
            'validate_m1_compat.py': ('m1_compat', {'main'}),
        }
        for original, (module, excluded) in files.items():
            old = definitions(ROOT / 'tmp' / 'legacy_reference' / original)
            new = definitions(ROOT / 'src' / 'looped_delta_ngram' / 'diagnostics' / (module + '.py'))
            for name, definition in old.items():
                if name in excluded:
                    continue
                with self.subTest(module=module, helper=name):
                    self.assertIn(name, new)
                    self.assertEqual(normalized_helper(definition), normalized_helper(new[name]))

    def test_unified_dispatch_is_thin_nonmutating_and_lazy(self):
        config = {'diagnostic': 'gate-path', 'checkpoint': Path('saved.pt'), 'out': 'new-result',
                  'episode_index': 2, 'skip_forced_pairs': True, 'device': None, 'unused': False}
        before = copy.deepcopy(config)
        calls = []
        fake = SimpleNamespace(main=lambda argv: calls.append(argv) or 'done')
        with patch('looped_delta_ngram.diagnostics.import_module', return_value=fake) as imported:
            self.assertEqual(run_diagnostic(config), 'done')
        imported.assert_called_once_with('looped_delta_ngram.diagnostics.gate_path')
        self.assertEqual(config, before)
        self.assertEqual(calls, [['--checkpoint', 'saved.pt', '--out', 'new-result',
                                 '--episode-index', '2', '--skip-forced-pairs']])
        with patch('looped_delta_ngram.diagnostics.import_module', return_value=fake):
            run_diagnostic({'diagnostic': 'retrieval_gradients', 'out': 'probe.json'})
        self.assertEqual(calls[-1], ['--output', 'probe.json'])
        with patch('looped_delta_ngram.diagnostics.import_module', return_value=fake):
            run_diagnostic({'diagnostic': 'm1_compat', 'writer_bundle': 'release-bundle'})
        self.assertEqual(calls[-1], ['--bundle', 'release-bundle'])

    def test_unknown_or_nested_config_cannot_silently_dispatch(self):
        for config in ({}, {'diagnostic': 'missing'}, {'diagnostic': 'gate_path', 'runtime': {}},
                       {'diagnostic': 'repetition', 'splits': []}):
            with self.subTest(config=config), self.assertRaises((ValueError, TypeError)):
                run_diagnostic(config)

    def test_all_main_adapters_accept_argv_help_without_loading_a_checkpoint(self):
        with patch('torch.load', side_effect=AssertionError('help loaded a checkpoint')):
            for kind, module in DIAGNOSTICS.items():
                with self.subTest(kind=kind), contextlib.redirect_stdout(io.StringIO()):
                    imported = importlib.import_module('looped_delta_ngram.diagnostics.' + module)
                    with self.assertRaises(SystemExit) as result:
                        imported.main(['--help'])
                    self.assertEqual(result.exception.code, 0)

    def test_diagnostics_do_not_import_flat_scripts_or_inject_legacy_paths(self):
        folder = ROOT / 'src' / 'looped_delta_ngram' / 'diagnostics'
        for path in folder.glob('*.py'):
            text = path.read_text(encoding='utf-8')
            if path.name == 'm1_compat.py':
                # Explicit published-runtime comparison: ZIP is checksum-verified
                # by load_m1 before this sole allowed historical import path.
                self.assertIn('receipt = memory.load_m1(bundle)', text)
                self.assertIn('sys.path.insert(0, str(archive) + "/src")', text)
                self.assertLess(text.index('receipt = memory.load_m1(bundle)'), text.index('sys.path.insert'))
            else:
                self.assertNotIn('sys.path', text, path.name)
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.Import):
                    self.assertFalse(any(alias.name in ('runner', 'memory', 'continue_training') for alias in node.names), path.name)
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(node.module, ('runner', 'memory', 'continue_training'), path.name)


if __name__ == '__main__':
    unittest.main(verbosity=2)
