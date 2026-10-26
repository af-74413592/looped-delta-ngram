"""Bit-exact CPU comparisons to the separately imported frozen memory module."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from looped_delta_ngram import memory as packaged


def reference_module():
    """Dataclasses need a module entry; never alias it as public `memory`."""
    name = '_looped_delta_ngram_frozen_memory_parity_reference'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / 'tmp' / 'legacy_reference' / 'memory.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def settings(**overrides):
    return {'hidden_size': 16, 'row_dim': 16, 'num_heads': 2, 'buckets': 7,
            'writer_width': 12, 'key_dim': 8, 'head_dim': 4, 'right_window': 4,
            'delta_cap': 3.0, 'seed': 23, **overrides}


def model_pair(**overrides):
    old = reference_module()
    config = settings(**overrides)
    torch.manual_seed(934)
    before = torch.get_rng_state().clone()
    legacy = old.LoopedMemory(old.MemoryConfig(**config))
    old_rng = torch.get_rng_state().clone()
    torch.set_rng_state(before)
    new = packaged.LoopedMemory(packaged.MemoryConfig(**config, retrieval_space='registered'))
    new_rng = torch.get_rng_state().clone()
    return legacy, new, old_rng, new_rng


def tensor_digest(tensors):
    digest = hashlib.sha256()
    for name in sorted(tensors):
        value = tensors[name].contiguous()
        metadata = {'name': name, 'dtype': str(value.dtype), 'shape': list(value.shape)}
        digest.update(json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode())
        digest.update(b'\0')
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        digest.update(b'\0')
    return digest.hexdigest()


class MemoryPackageParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def assert_state_exact(self, first, second):
        self.assertEqual(first.owner, second.owner)
        self.assertEqual(first.counts, second.counts)
        self.assertEqual(first.commits, second.commits)
        self.assertEqual(first.events, second.events)
        self.assertEqual(list(first.delta), list(second.delta))
        for row in first.delta:
            self.assertTrue(torch.equal(first.delta[row], second.delta[row]), row)
        for stage in first.beta_values:
            self.assertEqual(len(first.beta_values[stage]), len(second.beta_values[stage]))
            for a, b in zip(first.beta_values[stage], second.beta_values[stage]):
                self.assertTrue(torch.equal(a, b), stage)
        self.assertEqual(first.metadata(), second.metadata())

    def assert_read_exact(self, first, second):
        for name in ('rows', 'candidates', 'temperature', 'score_mode'):
            self.assertEqual(getattr(first, name), getattr(second, name), name)
        for name in ('value', 'weights', 'scores', 'all_weights', 'indices', 'null_weight'):
            self.assertTrue(torch.equal(getattr(first, name), getattr(second, name)), name)
        self.assertEqual(first.summary(), second.summary())

    def test_only_full_table_extension_methods_differ_from_original_source(self):
        old = reference_module()
        changed = set()
        for class_name in ('MemoryConfig', 'MemoryState', 'ReadResult', 'RowWriter', 'LoopedMemory'):
            original = getattr(old, class_name)
            moved = getattr(packaged, class_name)
            for name, value in original.__dict__.items():
                if isinstance(value, property):
                    value, counterpart = value.fget, getattr(moved, name).fget
                elif inspect.isfunction(value) and value.__code__.co_filename.endswith('memory.py'):
                    counterpart = getattr(moved, name)
                else:
                    continue
                with self.subTest(owner=class_name, method=name):
                    if inspect.getsource(value) != inspect.getsource(counterpart):
                        changed.add((class_name, name))
        self.assertEqual(changed, {('MemoryConfig', '__post_init__'), ('ReadResult', 'summary'),
                                  ('LoopedMemory', 'total_rows'), ('LoopedMemory', 'retrieve'),
                                  ('LoopedMemory', '_apply_rows'), ('LoopedMemory', '_apply_block_mean')})

    def test_initial_values_registration_order_and_rng_are_exact(self):
        for heads in (2, 4):
            with self.subTest(heads=heads):
                old, new, old_rng, new_rng = model_pair(num_heads=heads)
                self.assertEqual({**asdict(old.config), 'retrieval_space': 'registered'}, asdict(new.config))
                self.assertEqual(list(old.state_dict()), list(new.state_dict()))
                self.assertEqual([n for n, _ in old.named_parameters()], [n for n, _ in new.named_parameters()])
                self.assertEqual([n for n, _ in old.named_modules()], [n for n, _ in new.named_modules()])
                for name, value in old.state_dict().items():
                    self.assertTrue(torch.equal(value, new.state_dict()[name]), name)
                self.assertTrue(torch.equal(old_rng, new_rng))
                result = new.load_state_dict(old.state_dict(), strict=True)
                self.assertEqual(result.missing_keys, [])
                self.assertEqual(result.unexpected_keys, [])
                result = old.load_state_dict(new.state_dict(), strict=True)
                self.assertEqual(result.missing_keys, [])
                self.assertEqual(result.unexpected_keys, [])

    def run_graph(self, model, *, mode, null_key, active):
        torch.manual_seed(756)
        ids = [3, 5, 7, 3, 5, 7, 3, 5, 11, 13]
        hidden = torch.randn(len(ids), 16, requires_grad=True)
        observed = torch.randn(len(ids), 16, requires_grad=True)
        query = torch.randn(16, requires_grad=True)
        gate = torch.tensor(0.37 if active else 0.0, requires_grad=True)
        initial = model.empty('owner')
        first = model.write(initial, 'D1', ids, hidden, observed)
        read = model.retrieve(first, query, mode=mode, alpha=0.4, temperature=0.2, null_key=null_key)
        second = model.write_row(first, 'D2', read.rows[0], query, read.value[:16], gate=gate, active=active)
        reply_ids = [5, 7, 3, 5, 7]
        reply_hidden = torch.randn(len(reply_ids), 16, requires_grad=True)
        reply_observed = torch.randn(len(reply_ids), 16, requires_grad=True)
        final = model.write(second, 'D3', reply_ids, reply_hidden, reply_observed)
        after = model.retrieve(final, query * 0.7, mode=mode, alpha=0.4, temperature=0.2, null_key=null_key)
        native = model.native(final, ids)
        loss = read.value.square().mean() + after.value.square().mean() + native.square().mean()
        loss = loss + torch.stack(list(final.delta.values())).square().sum() / 100
        loss.backward()
        return {'states': [initial, first, second, final], 'reads': [read, after],
                'native': native, 'loss': loss,
                'leaf_grads': [v.grad for v in (hidden, observed, query, gate, reply_hidden, reply_observed)]}

    def test_collision_writes_reads_and_all_parameter_gradients_are_exact(self):
        for update in ('legacy_mean', 'sequential'):
            for score in ('scaled_dot', 'cosine'):
                for mode in ('hard', 'dense', 'mixed'):
                    with self.subTest(update=update, score=score, mode=mode):
                        old, new, _, _ = model_pair(update_mode=update, score_mode=score)
                        first = self.run_graph(old, mode=mode, null_key=mode != 'dense', active=True)
                        second = self.run_graph(new, mode=mode, null_key=mode != 'dense', active=True)
                        for a, b in zip(first['states'], second['states']):
                            self.assert_state_exact(a, b)
                        for a, b in zip(first['reads'], second['reads']):
                            self.assert_read_exact(a, b)
                        self.assertTrue(torch.equal(first['native'], second['native']))
                        self.assertTrue(torch.equal(first['loss'], second['loss']))
                        for a, b in zip(first['leaf_grads'], second['leaf_grads']):
                            self.assertEqual(a is None, b is None)
                            if a is not None:
                                self.assertTrue(torch.equal(a, b))
                        for (name, a), (other, b) in zip(old.named_parameters(), new.named_parameters()):
                            self.assertEqual(name, other)
                            self.assertEqual(a.grad is None, b.grad is None, name)
                            if a.grad is not None:
                                self.assertTrue(torch.equal(a.grad, b.grad), name)

    def test_zero_gate_identity_and_nonzero_gate_derivative_are_exact(self):
        old, new, _, _ = model_pair(score_mode='cosine')
        first = self.run_graph(old, mode='hard', null_key=True, active=False)
        second = self.run_graph(new, mode='hard', null_key=True, active=False)
        for result in (first, second):
            self.assert_state_exact(result['states'][1], result['states'][2])
            self.assertIsNotNone(result['leaf_grads'][3])
            self.assertGreater(float(result['leaf_grads'][3].abs()), 0)
        self.assertTrue(torch.equal(first['leaf_grads'][3], second['leaf_grads'][3]))
        self.assert_state_exact(first['states'][-1], second['states'][-1])

    def test_empty_hash_native_and_stable_tie_reads_are_exact(self):
        old, new, _, _ = model_pair()
        for head in range(2):
            for ids in ([0, 1, 2], [8, 8, 8, 8], [100000, -1, 3, 0]):
                self.assertEqual(old.hash_row(ids, head), new.hash_row(ids, head))
                self.assertEqual(old.events_for(ids), new.events_for(ids))
        self.assert_read_exact(old.retrieve(old.empty('empty'), torch.zeros(16)),
                               new.retrieve(new.empty('empty'), torch.zeros(16)))
        self.assertTrue(torch.equal(old.native(old.empty('empty'), [], start=0),
                                    new.native(new.empty('empty'), [], start=0)))
        states = []
        for model in (old, new):
            state = model.empty('ties')
            state.delta = {(head, row): torch.ones(16) for head in (1, 0) for row in range(6, -1, -1)}
            with torch.no_grad():
                model.query_net.weight.zero_()
            states.append(state)
        self.assert_read_exact(old.retrieve(states[0], torch.ones(16)), new.retrieve(states[1], torch.ones(16)))

    def test_strict_m1_bundle_loading_and_rejection_are_exact(self):
        old, new, _, _ = model_pair(head_dim=12)
        scratch_root = ROOT / 'tmp'
        scratch_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='memory-m1-parity-', dir=scratch_root) as directory:
            bundle = Path(directory).resolve()
            self.assertTrue(bundle.is_relative_to(scratch_root.resolve()))
            tensors = {name: value.detach().cpu().clone() for name, value in old.W1.state_dict().items()}
            save_file(tensors, str(bundle / 'writer.safetensors'))
            config = {'writer': {'width': 16, 'hidden_dim': 12, 'right_window': 4},
                      'reader': {'orders': [2, 3], 'buckets': 7},
                      'model': {'name_or_path': 'Qwen/Qwen3-0.6B',
                                'revision': 'c1899de289a04d12100db370d81485cdf75e47ca', 'smoke': False},
                      'method': {'operator': 'D1', 'frozen_rows': False},
                      'weights': {'writer_tensor_sha256': tensor_digest(tensors)},
                      'checkpoint': {'purpose': 'tiny-exact-parity-fixture'}}
            (bundle / 'writer_config.json').write_text(json.dumps(config), encoding='utf-8')
            (bundle / 'runtime_m1_d0dec9f.zip').write_bytes(b'tiny-checksummed-unused-runtime-fixture')
            files = {path.name: {'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                     for path in bundle.iterdir()}
            (bundle / 'bundle_manifest.json').write_text(json.dumps({
                'format': 'delta_ngram_m1_inference_bundle_v1', 'files': files}), encoding='utf-8')
            rng = torch.get_rng_state().clone()
            self.assertEqual(old.load_m1(bundle), new.load_m1(bundle))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for model in (old, new):
                for name in tensors:
                    values = [writer.state_dict()[name] for writer in (model.W1, model.W2, model.W3)]
                    self.assertTrue(all(torch.equal(value, tensors[name]) for value in values))
                    self.assertEqual(len({value.data_ptr() for value in values}), 3)
            with (bundle / 'writer_config.json').open('ab') as stream:
                stream.write(b' ')
            errors = []
            for model in (old, new):
                with self.assertRaises(ValueError) as captured:
                    model.load_m1(bundle)
                errors.append(str(captured.exception))
            self.assertEqual(errors[0], errors[1])
            self.assertIn('bundle checksum mismatch', errors[0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
