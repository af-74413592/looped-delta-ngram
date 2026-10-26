"""CPU checkpoint contracts, including historical-state and sampler compatibility."""
import copy
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import torch
from torch import nn
from torch.nn import functional as F

from looped_delta_ngram.utils.rng import (capture_rng, preserved_rng, reconstruct_sampler,
                                          restore_rng, restore_sampler, sample_index)
from looped_delta_ngram.train.checkpoint import (REVISION, add_on_state, checkpoint_payload,
    legacy_addon_shapes, load_addons_strict, load_checkpoint, migrate_optimizer_for_unfrozen_gate,
    optimizer_for, restore_optimizer, sha256)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(4, 4, bias=False).requires_grad_(False)
        self.addon = nn.Linear(4, 1)

    def forward(self, x):
        return self.addon(F.dropout(self.base(x), p=0.25, training=True))

def optimizer(model):
    return torch.optim.AdamW([{'params': [model.addon.weight], 'lr': 0.003},
                             {'params': [model.addon.bias], 'lr': 0.001}], weight_decay=0.01)

def steps(model, opt, rng, order, begin, end):
    selected = []
    for step in range(begin, end):
        index = sample_index(rng, order, step)
        selected.append(index)
        x = torch.randn(3, 4)
        loss = (model(x) - index/16).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.addon.parameters(), 1.0)
        opt.step()
    return selected

class ResumeTests(unittest.TestCase):
    def test_sampler_replay_excludes_the_upcoming_epoch_boundary(self):
        for saved_step in (0, 1, 15, 16, 17, 31, 32, 80):
            with self.subTest(saved_step=saved_step):
                rng = random.Random(17)
                order = list(range(16))
                rng.shuffle(order)
                for step in range(saved_step):
                    sample_index(rng, order, step)
                resumed, reconstructed = reconstruct_sampler(17, 16, saved_step, rng.getstate())
                self.assertEqual(reconstructed, order)
                expected = [sample_index(rng, order, step) for step in range(saved_step, saved_step+40)]
                actual = [sample_index(resumed, reconstructed, step) for step in range(saved_step, saved_step+40)]
                self.assertEqual(expected, actual)

    def test_sampler_rejects_wrong_rng_or_saved_order(self):
        rng = random.Random(17)
        order = list(range(16))
        rng.shuffle(order)
        with self.assertRaises(ValueError):
            reconstruct_sampler(18, 16, 1, rng.getstate())
        with self.assertRaises(ValueError):
            reconstruct_sampler(17, 16, 1, rng.getstate(), list(reversed(order)))

    def test_missing_or_extra_addons_are_rejected(self):
        model = TinyModel()
        addons = {name: value for name, value in model.state_dict().items() if not name.startswith('base.')}
        load_addons_strict(model, addons)
        with self.assertRaises(ValueError):
            load_addons_strict(model, {'addon.weight': addons['addon.weight']})
        with self.assertRaises(ValueError):
            load_addons_strict(model, {**addons, 'base.weight': model.base.weight})

    def test_evaluation_guard_restores_all_cpu_rng_even_on_error(self):
        torch.manual_seed(91)
        random.seed(19)
        rng = random.Random(17)
        before = capture_rng(rng)
        with self.assertRaises(RuntimeError):
            with preserved_rng(rng):
                torch.randn(50)
                random.random()
                rng.random()
                raise RuntimeError('evaluation failed')
        after = capture_rng(rng)
        self.assertEqual(before['python_rng'], after['python_rng'])
        self.assertEqual(before['global_python_rng'], after['global_python_rng'])
        self.assertTrue(torch.equal(before['torch_rng'], after['torch_rng']))

    def test_adamw_rng_and_sample_trajectory_resume_exactly(self):
        torch.manual_seed(33)
        reference = TinyModel()
        initial = copy.deepcopy(reference.state_dict())
        initial_torch_rng = torch.get_rng_state().clone()
        ref_rng = random.Random(17)
        ref_order = list(range(16))
        ref_rng.shuffle(ref_order)
        ref_opt = optimizer(reference)
        reference_samples = steps(reference, ref_opt, ref_rng, ref_order, 0, 40)
        final_torch_rng = torch.get_rng_state().clone()
        names = [['addon.weight'], ['addon.bias']]
        for cut in (15, 16, 17, 32):
            with self.subTest(cut=cut):
                prefix = TinyModel()
                prefix.load_state_dict(initial)
                opt = optimizer(prefix)
                torch.set_rng_state(initial_torch_rng)
                rng = random.Random(17)
                order = list(range(16))
                rng.shuffle(order)
                first = steps(prefix, opt, rng, order, 0, cut)
                checkpoint = {'addons': {k: v for k, v in prefix.state_dict().items() if not k.startswith('base.')},
                              'optimizer': opt.state_dict(), **capture_rng(rng)}
                stream = io.BytesIO()
                torch.save(checkpoint, stream)
                stream.seek(0)
                saved = torch.load(stream, weights_only=True)
                resumed = TinyModel()
                resumed.load_state_dict(initial)
                resumed_opt = optimizer(resumed)
                load_addons_strict(resumed, saved['addons'])
                restore_optimizer(resumed_opt, saved['optimizer'], names, names)
                resumed_rng, resumed_order = reconstruct_sampler(17, 16, cut, saved['python_rng'])
                restore_rng(saved, resumed_rng)
                # Evaluation deliberately consumes all RNG types, then restores.
                with preserved_rng(resumed_rng):
                    torch.randn(73)
                    random.random()
                    resumed_rng.random()
                second = steps(resumed, resumed_opt, resumed_rng, resumed_order, cut, 40)
                self.assertEqual(first+second, reference_samples)
                self.assertEqual(resumed_order, ref_order)
                self.assertEqual(resumed_rng.getstate(), ref_rng.getstate())
                self.assertTrue(torch.equal(torch.get_rng_state(), final_torch_rng))
                for name, value in reference.state_dict().items():
                    torch.testing.assert_close(resumed.state_dict()[name], value, rtol=0, atol=0)
                self.assertEqual(resumed_opt.state_dict()['param_groups'], ref_opt.state_dict()['param_groups'])
                for index, values in ref_opt.state_dict()['state'].items():
                    for key, value in values.items():
                        torch.testing.assert_close(resumed_opt.state_dict()['state'][index][key], value, rtol=0, atol=0)

    def test_optimizer_rejects_group_reordering_or_lr_change(self):
        model = TinyModel()
        opt = optimizer(model)
        saved = copy.deepcopy(opt.state_dict())
        with self.assertRaises(ValueError):
            restore_optimizer(opt, saved, [['addon.weight'], ['addon.bias']], [['addon.bias'], ['addon.weight']])
        saved['param_groups'][0]['lr'] *= 2
        with self.assertRaises(ValueError):
            restore_optimizer(opt, saved)


class TinyAddons(nn.Module):
    def __init__(self, gate_trainable):
        super().__init__()
        self.mem = nn.Module()
        self.mem.W1 = nn.Linear(3, 3)
        self.mem.W2 = nn.Linear(3, 3)
        self.mem.W3 = nn.Linear(3, 3)
        self.mem.query_net = nn.Linear(3, 2, bias=False)
        self.mem.memory_gate = nn.Linear(3, 1)
        self.mem.memory_gate.requires_grad_(gate_trainable)
        self.recall_projection = nn.Linear(3, 3, bias=False)

def prepared_models():
    torch.manual_seed(23)
    old = TinyAddons(False)
    old_opt, _, old_names = optimizer_for(old, {'writer_lr': 0.003, 'lr': 0.002})
    for group in old_opt.param_groups:
        group.update(betas=(0.83, 0.97), eps=2e-7, weight_decay=0.037, amsgrad=True)
    for _ in range(3):
        old_opt.zero_grad(set_to_none=True)
        sum(parameter.square().sum() for parameter in old.parameters() if parameter.requires_grad).backward()
        old_opt.step()
    new = TinyAddons(True)
    new.load_state_dict(old.state_dict())
    # Deliberately different defaults: saved group hyperparameters must win.
    new_opt, _, new_names = optimizer_for(new, {'writer_lr': 0.1, 'lr': 0.2})
    return old, old_opt, old_names, new, new_opt, new_names

class OptimizerMigrationTests(unittest.TestCase):
    def assert_same_state(self, first, second):
        self.assertEqual(first.keys(), second.keys())
        for key, value in first.items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(value, second[key]), key)
                self.assertEqual(value.dtype, second[key].dtype)
            else:
                self.assertEqual(value, second[key])

    def test_existing_states_hyperparameters_weights_exact_and_gate_initially_has_no_state(self):
        old, old_opt, old_names, new, new_opt, new_names = prepared_models()
        before_weights = copy.deepcopy(new.state_dict())
        saved = copy.deepcopy(old_opt.state_dict())
        receipt = migrate_optimizer_for_unfrozen_gate(new_opt, saved, new_names, old_names)
        old_parameters, new_parameters = dict(old.named_parameters()), dict(new.named_parameters())
        for names in old_names:
            for name in names:
                self.assert_same_state(old_opt.state[old_parameters[name]], new_opt.state[new_parameters[name]])
        for group_before, group_after in zip(saved['param_groups'], new_opt.state_dict()['param_groups']):
            self.assertEqual({k: v for k, v in group_before.items() if k != 'params'},
                             {k: v for k, v in group_after.items() if k != 'params'})
        for name in receipt['new_parameters']:
            self.assertNotIn(new_parameters[name], new_opt.state)
        for name, tensor in before_weights.items():
            self.assertTrue(torch.equal(tensor, new.state_dict()[name]))
        self.assertEqual(receipt['parent_group_sizes'], [6, 2])
        self.assertEqual(receipt['new_group_sizes'], [6, 4])
        self.assertTrue(receipt['existing_states_bit_exact'])

    def test_first_update_preserves_existing_trajectory_and_initializes_gate_at_step_one(self):
        old, old_opt, old_names, new, new_opt, new_names = prepared_models()
        migrate_optimizer_for_unfrozen_gate(new_opt, copy.deepcopy(old_opt.state_dict()), new_names, old_names)
        old_parameters, new_parameters = dict(old.named_parameters()), dict(new.named_parameters())
        old_opt.zero_grad(set_to_none=True); new_opt.zero_grad(set_to_none=True)
        for index, (name, parameter) in enumerate(new_parameters.items()):
            parameter.grad = torch.full_like(parameter, (index+1)/100)
            if old_parameters[name].requires_grad:
                old_parameters[name].grad = parameter.grad.clone()
        old_opt.step(); new_opt.step()
        for names in old_names:
            for name in names:
                self.assertTrue(torch.equal(old_parameters[name], new_parameters[name]), name)
                self.assert_same_state(old_opt.state[old_parameters[name]], new_opt.state[new_parameters[name]])
                self.assertEqual(float(new_opt.state[new_parameters[name]]['step']), 4.0)
        for name in ('mem.memory_gate.weight', 'mem.memory_gate.bias'):
            self.assertEqual(float(new_opt.state[new_parameters[name]]['step']), 1.0)

    def test_unknown_new_or_removed_old_parameter_is_rejected(self):
        for case in ('unknown', 'removed'):
            _, old_opt, old_names, _, new_opt, new_names = prepared_models()
            new_names = copy.deepcopy(new_names)
            if case == 'unknown':
                index = new_names[1].index('mem.memory_gate.weight')
                new_names[1][index] = 'unexpected.new_weight'
            else:
                index = new_names[1].index('mem.query_net.weight')
                new_names[1].pop(index)
                new_opt.param_groups[1]['params'].pop(index)
            with self.subTest(case=case), self.assertRaises(ValueError):
                migrate_optimizer_for_unfrozen_gate(new_opt, old_opt.state_dict(), new_names, old_names)

    def test_old_parameter_without_adamw_state_remains_without_state(self):
        _, old_opt, old_names, new, new_opt, new_names = prepared_models()
        saved = copy.deepcopy(old_opt.state_dict())
        old_id = saved['param_groups'][0]['params'][0]
        name = old_names[0][0]
        del saved['state'][old_id]
        receipt = migrate_optimizer_for_unfrozen_gate(new_opt, saved, new_names, old_names)
        self.assertEqual(receipt['existing_parameters_without_state'], [name])
        self.assertNotIn(dict(new.named_parameters())[name], new_opt.state)

    def test_existing_parameter_cannot_silently_change_learning_rate_group(self):
        _, old_opt, old_names, _, new_opt, new_names = prepared_models()
        new_names[1].append(new_names[0].pop())
        new_opt.param_groups[1]['params'].append(new_opt.param_groups[0]['params'].pop())
        with self.assertRaisesRegex(ValueError, 'changed optimizer group'):
            migrate_optimizer_for_unfrozen_gate(new_opt, old_opt.state_dict(), new_names, old_names)

    def test_missing_names_unknown_state_or_partial_gate_addition_is_rejected(self):
        for case in ('names', 'unknown_state', 'partial_gate'):
            _, old_opt, old_names, _, new_opt, new_names = prepared_models()
            saved = copy.deepcopy(old_opt.state_dict())
            if case == 'names':
                old_names = None
            elif case == 'unknown_state':
                saved['state'][9999] = {'step': torch.tensor(3.)}
            else:
                index = new_names[1].index('mem.memory_gate.bias')
                new_names[1].pop(index); new_opt.param_groups[1]['params'].pop(index)
            with self.subTest(case=case), self.assertRaises(ValueError):
                migrate_optimizer_for_unfrozen_gate(new_opt, saved, new_names, old_names)


class PackageCheckpointTests(unittest.TestCase):
    def settings(self):
        return {'input_mode': 'recompose', 'seed': 17, 'gate_policy': 'question_only',
                'score_mode': 'cosine', 'temperature': .2, 'dataset': 'controlled',
                'lr': .001, 'writer_lr': .0003}

    def make_package(self, root):
        model = TinyAddons(False)
        opt, _, names = optimizer_for(model, self.settings())
        rng = random.Random(17); order = list(range(4)); rng.shuffle(order)
        payload = checkpoint_payload(model, opt, rng, order, 0, self.settings(), names, {})
        path = root / 'final_addons.pt'; torch.save(payload, path)
        return path, model, payload

    def test_new_package_roundtrip_and_hash_change_is_not_silently_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, model, payload = self.make_package(Path(tmp))
            restored, receipt = load_checkpoint(path, model=model, purpose='resume')
            self.assertEqual(receipt['compatibility'], 'package_strict')
            self.assertTrue(receipt['addons_loaded_bit_exact'])
            self.assertFalse(receipt['execution_parity_claimed'])
            self.assertEqual(restored['step'], 0)
            payload['package_source_sha256']['changed.py'] = 'bad'
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, 'package source manifest'):
                load_checkpoint(path, model=model)
            with self.assertRaisesRegex(ValueError, 'relabeled'):
                load_checkpoint(path, model=model, compatibility='legacy_verified')

    def test_partial_wrong_dtype_or_shape_addons_leave_model_unchanged(self):
        model = TinyAddons(False)
        original = copy.deepcopy(model.state_dict())
        for kind in ('dtype', 'shape', 'key'):
            addons = copy.deepcopy(original)
            key = next(iter(addons))
            if kind == 'dtype': addons[key] = addons[key].double()
            if kind == 'shape': addons[key] = addons[key].reshape(-1)
            if kind == 'key': del addons[key]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                load_addons_strict(model, addons)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, original[name]))

    def historical_fixture(self, root):
        snapshot = root / 'source_snapshot'; snapshot.mkdir()
        (snapshot / 'runner.py').write_text("REVISION = '"+REVISION+"'\n", encoding='utf-8')
        (snapshot / 'memory.py').write_text('# immutable test reference\n', encoding='utf-8')
        hashes = {name: sha256(snapshot / name) for name in ('runner.py', 'memory.py')}
        settings = self.settings()
        settings.pop('gate_policy'); settings.pop('score_mode'); settings.pop('temperature'); settings.pop('dataset')
        config = {**settings, 'model_revision': REVISION, 'source_sha256': hashes}
        (root / 'config.json').write_text(json.dumps(config), encoding='utf-8')
        addons = {name: torch.zeros(shape) for name, shape in legacy_addon_shapes().items()}
        names = list(addons)[1:]
        optimizer = {'state': {}, 'param_groups': [{'params': list(range(30)), 'lr': .0003},
                                                 {'params': list(range(30, 38)), 'lr': .001}]}
        payload = {'addons': addons, 'args': settings, 'step': 80, 'optimizer': optimizer,
                   'python_rng': random.Random(17).getstate(), 'torch_rng': torch.get_rng_state(), 'cuda_rng': []}
        path = root / 'final_addons.pt'; torch.save(payload, path)
        return path, payload, hashes

    def test_historical_source_is_checked_separately_and_v1_defaults_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, payload, hashes = self.historical_fixture(Path(tmp))
            with mock.patch.dict('looped_delta_ngram.train.checkpoint.LEGACY_PROFILES',
                                 {(hashes['runner.py'], hashes['memory.py']): 'p1_v1'}):
                result, receipt = load_checkpoint(path, purpose='resume')
                self.assertEqual(receipt['historical_source_sha256'], hashes)
                self.assertEqual(receipt['effective_args']['gate_policy'], 'learned')
                self.assertEqual(receipt['optimizer_parameter_count'], 38)
                self.assertNotIn('gate_policy', result['args'])
                self.assertFalse(receipt['global_python_rng_available'])
                self.assertNotEqual(receipt['current_package_source_sha256'], hashes)
                (Path(tmp) / 'source_snapshot' / 'memory.py').write_text('# changed\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'historical source snapshot hash'):
                    load_checkpoint(path)

    def test_bare_initial_tensors_can_load_weights_but_cannot_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, payload, hashes = self.historical_fixture(Path(tmp))
            torch.save(payload['addons'], path)
            with mock.patch.dict('looped_delta_ngram.train.checkpoint.LEGACY_PROFILES',
                                 {(hashes['runner.py'], hashes['memory.py']): 'p1_v1'}):
                _, receipt = load_checkpoint(path)
                self.assertTrue(receipt['bare_addons'])
                self.assertFalse(receipt['resume_state_available'])
                with self.assertRaisesRegex(ValueError, 'resume state'):
                    load_checkpoint(path, purpose='resume')

    def test_revision_and_data_lineage_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); path, model, payload = self.make_package(root)
            with self.assertRaisesRegex(ValueError, 'revision'):
                load_checkpoint(path, model=model, expected_revision='another-revision')
            (root / 'data.json').write_text('{}', encoding='utf-8')
            payload['lineage']['data_sha256'] = 'different'; torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, 'run data differs'):
                load_checkpoint(path, model=model)

    def test_stage_sampler_resumes_local_counter_not_global_counter(self):
        rng = random.Random(271828); order = list(range(64)); rng.shuffle(order)
        for step in range(128): sample_index(rng, order, step)
        payload = {'step': 528, 'sampler_step': 128, 'sampler_origin_global_step': 400,
                   'args': {'seed': 17}, 'lineage': {'stage_seed': 271828},
                   'python_rng': rng.getstate(), 'sampler_order': list(order)}
        resumed, actual, receipt = restore_sampler(payload, 64)
        self.assertEqual(receipt['sampler_step'], 128)
        self.assertEqual([sample_index(rng, order, s) for s in range(128, 256)],
                         [sample_index(resumed, actual, s) for s in range(128, 256)])
        payload['sampler_origin_global_step'] = 401
        with self.assertRaisesRegex(ValueError, 'origin'):
            restore_sampler(payload, 64)


class StagePolicyTests(unittest.TestCase):
    def parent(self, step=80):
        args = {'model': '/model', 'writer_bundle': '/writers', 'out': '/old',
                'seed': 17, 'input_mode': 'recompose', 'gate_policy': 'question_only',
                'score_mode': 'cosine', 'temperature': .2, 'dataset': 'controlled',
                'retrieval': 'anneal', 'steps': 80, 'lr': .001, 'writer_lr': .0003}
        return {'step': step, 'args': args}, {'effective_args': args}

    def test_fresh_keeps_original_eighty_step_schedule_and_twenty_warmup_updates(self):
        from looped_delta_ngram.train.stages import make_stage_plan
        from looped_delta_ngram.train.schedule import schedule, gate_warmup
        plan = make_stage_plan({'model': '/model', 'writer_bundle': '/writers', 'out': '/new'})
        self.assertEqual((plan.start, plan.end, plan.settings['dataset']), (0, 80, 'random'))
        modes = [schedule('anneal', step, plan.schedule_updates)[0] for step in range(80)]
        self.assertEqual([modes.count(name) for name in ('dense', 'mixed', 'hard')], [20, 20, 40])
        self.assertEqual(sum(gate_warmup('learned', step, 80) for step in range(80)), 20)
        self.assertEqual(schedule('anneal', 1, 2), ('hard', 1.0))

    def test_continuation_does_not_reanneal_over_longer_endpoint(self):
        from looped_delta_ngram.train.stages import make_stage_plan
        from looped_delta_ngram.train.schedule import schedule
        payload, receipt = self.parent()
        plan = make_stage_plan({'stage': 'continue', 'out': '/new', 'steps': 400}, payload, receipt)
        self.assertEqual((plan.start, plan.end, plan.schedule_updates), (80, 400, 80))
        self.assertFalse(plan.new_sampler)
        self.assertTrue(all(schedule(plan.settings['retrieval'], step, plan.schedule_updates) == ('hard', 1.0)
                            for step in range(plan.start, plan.end)))

    def test_continue_after_curriculum_keeps_local_sampler_origin_and_seed(self):
        from looped_delta_ngram.train.stages import make_stage_plan
        payload, receipt = self.parent(528)
        payload.update(sampler_step=128, sampler_origin_global_step=400,
                       lineage={'stage_seed': 271828})
        payload['args'].update(retrieval='hard', steps=528, dataset='expanded')
        plan = make_stage_plan({'stage': 'continue', 'out': '/new', 'steps': 600}, payload, receipt)
        self.assertEqual((plan.sampler_origin, plan.sampler_seed), (400, 271828))
        self.assertFalse(plan.warmup_enabled)

    def test_new_stage_uses_new_sampler_and_no_warmup_but_retains_existing_weights(self):
        from looped_delta_ngram.train.stages import make_stage_plan
        payload, receipt = self.parent(528)
        plan = make_stage_plan({'stage': 'mixed', 'out': '/new'}, payload, receipt)
        self.assertEqual((plan.start, plan.end, plan.sampler_origin, plan.sampler_seed), (528, 688, 528, 271828))
        self.assertTrue(plan.new_sampler)
        self.assertFalse(plan.warmup_enabled)
        self.assertEqual(plan.settings['gate_policy'], 'learned')
        self.assertEqual(plan.settings['retrieval'], 'hard')
        self.assertEqual(plan.settings['writer_lr'], receipt['effective_args']['writer_lr'])

    def test_curriculum_defaults_match_original_128_updates_seed17(self):
        from looped_delta_ngram.train.stages import make_stage_plan
        payload, receipt = self.parent(400)
        plan = make_stage_plan({'stage': 'curriculum', 'out': '/new'}, payload, receipt)
        self.assertEqual((plan.end, plan.sampler_seed, plan.settings['eval_interval']), (528, 17, 0))
        self.assertEqual(plan.settings['dataset'], 'expanded')

    def test_continue_rejects_silent_protocol_changes_and_stage_requires_checkpoint(self):
        from looped_delta_ngram.train.stages import make_stage_plan
        payload, receipt = self.parent()
        for key, value in [('gate_policy', 'learned'), ('retrieval', 'hard'), ('lr', .02)]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'inherited protocol'):
                make_stage_plan({'stage': 'continue', 'out': '/new', key: value}, payload, receipt)
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            make_stage_plan({'stage': 'mixed', 'model': '/model', 'writer_bundle': '/writers', 'out': '/new'})


if __name__ == '__main__':
    unittest.main(verbosity=2)
