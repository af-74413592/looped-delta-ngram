"""CPU-only causal tests for the relational adapter, using the actual Pilot."""
import copy
import inspect
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from looped_delta_ngram.train.checkpoint import load_addons_strict, add_on_state
from looped_delta_ngram.diagnostics.repetition import states_equal
from looped_delta_ngram.model.pilot import Pilot
from looped_delta_ngram.model.episode import model_turns, run_episode
from looped_delta_ngram.data.schema import group_hop_examples, normalize_episode
from looped_delta_ngram.eval.evaluate import evaluate_hops
from looped_delta_ngram.eval.scoring import score_hop_questions
from helpers_cpu import tiny_pilot


def document():
    facts = ['Mira holds key K1.', 'Key K1 is red.', 'Lena holds key K2.',
             'Key K2 is blue.', 'K1 is near K2.']
    return {'schema_version': 'test-flexible', 'worlds': {'ignored': 'NEVER MODEL INPUT'},
            'examples': [
                {'id': f'test-q{i}', 'world_id': 'test-world', 'split': 'validation',
                 'hop': 2, 'facts': facts, 'question': f'What color is the key {name} holds?',
                 'answer': color, 'target': color, 'allowed_answers': ['red', 'blue', 'green', 'yellow'],
                 'required_fact_indices': [2*i, 2*i+1], 'metadata': {'hidden_label': color}}
                for i, (name, color) in enumerate([('Mira', 'red'), ('Lena', 'blue')])]}


def sample():
    return group_hop_examples(document())[0]


class HopMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def pilot(self, diagnostics=True, gate_policy='question_only', trainable_gate=False):
        pilot = tiny_pilot('recompose', score_mode='cosine', temperature=0.2,
                           gate_policy=gate_policy, diagnostics=diagnostics)
        pilot.requires_grad_(False)
        pilot.mem.memory_gate.requires_grad_(trainable_gate)
        return pilot

    def scripted_logits(self, pilot, ids):
        tokens = iter(ids)
        def logit(hidden):
            value = hidden.new_full((256,), -50.0)
            value[next(tokens)] = 50.0
            return value
        return logit

    def test_loader_accepts_arbitrary_fact_question_counts_and_per_question_hops(self):
        data = document()
        data['examples'][1]['hop'] = 3
        data['examples'].append({**data['examples'][0], 'id': 'test-q2'})
        grouped = group_hop_examples(data, ['validation'])
        self.assertEqual(len(grouped), 1)
        self.assertEqual(len(grouped[0]['facts']), 5)
        self.assertEqual([qa['hop'] for qa in grouped[0]['questions']], [2, 3, 2])
        self.assertNotIn('worlds', grouped[0])
        bad = copy.deepcopy(data)
        bad['examples'][1]['facts'] = list(reversed(bad['examples'][1]['facts']))
        with self.assertRaisesRegex(ValueError, 'ordered fact stream'):
            group_hop_examples(bad)
        with self.assertRaisesRegex(ValueError, 'split'):
            group_hop_examples(data, ['missing'])
        independent = copy.deepcopy(data)
        for index, ex in enumerate(independent['examples']):
            ex['episode_id'] = 'variant-' + str(index)
        self.assertEqual(len(group_hop_examples(independent)), 3)
        self.assertEqual({s['world_id'] for s in group_hop_examples(independent)}, {'test-world'})

    def test_model_facing_turns_exclude_answer_graph_annotations(self):
        turns = model_turns(normalize_episode(sample()))
        for turn in turns:
            self.assertEqual(set(turn), {'question', 'target', 'color', 'turn_type'})
        self.assertIsNone(turns[0]['color'])
        self.assertEqual(turns[0]['target'], 'Noted. Mira holds key K1.')
        self.assertEqual(turns[1]['color'], 'red')

    @torch.no_grad()
    def test_teacher_forcing_reuses_every_turn_and_question_only_recall(self):
        pilot = self.pilot()
        with patch('looped_delta_ngram.model.pilot.run_episode', wraps=run_episode) as shared:
            loss, preds, state = pilot.episode(sample(), training=True, trace=True)
        shared.assert_called_once()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(state.commits, {'D1': 7, 'D2': 2, 'D3': 7})
        self.assertTrue(all(not p['gate_executed'] for p in preds[:5]))
        self.assertTrue(all(p['gate_executed'] for p in preds[5:]))
        self.assertEqual([p['turn_events']['D3'] for p in preds[5:]], [0, 0])
        self.assertTrue(all(p['turn_commits']['D3'] == 1 for p in preds))
        self.assertEqual(preds[5]['audit']['required_fact_indices'], [0, 1])

    @torch.no_grad()
    def test_free_fact_replies_generate_and_write_actual_tokens_after_eos(self):
        pilot = self.pilot(False)
        generated = pilot.ids('Actual free reply')
        calls, write = [], pilot.mem.write
        def spy(state, stage, token_ids, *args, **kwargs):
            if stage == 'D3':
                calls.append(list(token_ids))
            return write(state, stage, token_ids, *args, **kwargs)
        sequence = (generated + [pilot.eos]) * 7
        with patch.object(pilot, 'logit', self.scripted_logits(pilot, sequence)), patch.object(pilot.mem, 'write', spy):
            loss, preds, state = pilot.episode(sample(), training=False)
        self.assertIsNone(loss)
        self.assertEqual(calls, [generated] * 7)
        self.assertTrue(all(p['completed'] and p['text'] == 'Actual free reply' for p in preds))
        self.assertTrue(all(p['text'] != p['target'] for p in preds))
        self.assertEqual(state.commits['D3'], 7)

    @torch.no_grad()
    def test_no_eos_means_no_reply_write(self):
        pilot = self.pilot(False)
        token = pilot.ids('unfinished')[0]
        with patch.object(pilot, 'logit', self.scripted_logits(pilot, [token] * 14)):
            _, preds, state = pilot.episode(sample(), training=False, max_tokens=2)
        self.assertEqual(state.commits['D3'], 0)
        self.assertTrue(all(not p['completed'] for p in preds))

    @torch.no_grad()
    def test_zero_historical_reset_is_once_after_facts_before_question_d1(self):
        pilot = self.pilot(False)
        snapshots, answer = [], pilot.answer
        def spy(state, qa, *args, **kwargs):
            snapshots.append((qa['turn_type'], state.metadata()))
            return answer(state, qa, *args, **kwargs)
        with patch.object(pilot, 'answer', spy):
            _, _, state = pilot.episode(sample(), training=True, condition='zero')
        first = snapshots[5][1]
        self.assertGreater(first['registered_rows'], 0)
        self.assertEqual(first['delta_norm']['max'], 0)
        self.assertEqual(first['commits'], {'D1': 5, 'D2': 0, 'D3': 5})
        self.assertGreater(snapshots[6][1]['delta_norm']['max'], 0)
        audit = pilot.last_condition_audit['historical_reset']
        self.assertGreater(audit['before']['delta_norm']['max'], 0)
        self.assertEqual(audit['before']['registered_rows'], audit['after']['registered_rows'])
        self.assertEqual(state.commits, {'D1': 7, 'D2': 2, 'D3': 7})

    @torch.no_grad()
    def test_no_recall_disables_association_f2_d2_but_retains_native_d1_d3(self):
        pilot = self.pilot(False)
        with (patch.object(pilot.mem, 'retrieve', side_effect=AssertionError('association disabled')),
              patch.object(pilot.mem, 'write_row', side_effect=AssertionError('D2 disabled')),
              patch.object(pilot, 'native', wraps=pilot.native) as native,
              patch.object(pilot, 'run_base', wraps=pilot.run_base) as run):
            _, _, state = pilot.episode(sample(), training=True, condition='no_recall')
        self.assertEqual(state.commits, {'D1': 7, 'D2': 0, 'D3': 7})
        self.assertGreater(native.call_count, 7)
        self.assertEqual(sum(call.kwargs.get('capture_entry') is not None for call in run.call_args_list), 7)
        self.assertFalse(any('base_override' in call.kwargs for call in run.call_args_list))
        self.assertFalse(pilot.no_recall)

    @torch.no_grad()
    def test_free_trajectory_ignores_gold_labels_and_required_edges(self):
        pilot = self.pilot(False)
        first = sample()
        second = copy.deepcopy(first)
        for qa in second['questions']:
            qa['target'], qa['color'] = 'unobserved gold', 'yellow'
            qa['audit'] = {'required_fact_indices': [99999], 'metadata': {'leak': 'forbidden'}}
        with patch.object(pilot, 'logit', self.scripted_logits(pilot, [pilot.eos] * 14)):
            _, pa, a = pilot.episode(first, training=False)
            _, pb, b = pilot.episode(second, training=False)
        self.assertTrue(states_equal(a, b))
        self.assertEqual([p['generated_token_ids'] for p in pa], [p['generated_token_ids'] for p in pb])

    def test_copy_targets_use_final_answer_line_and_keep_full_target_ce(self):
        data = document()
        data['examples'][0]['episode_id'] = 'copy-episode'
        data['examples'][1]['episode_id'] = 'direct-episode'
        data['examples'][0].update({'target': 'Key K1 is red. Key K2 is blue.\nFinal answer: red',
                                    'output_style': 'copy', 'final_answer_prefix': 'Final answer:'})
        episode = group_hop_examples(data)[0]
        turn = model_turns(normalize_episode(episode))[5]
        self.assertEqual(turn['target'], data['examples'][0]['target'])
        self.assertIsNone(turn['color'])  # first color-token diagnostic would be misleading
        qa = episode['questions'][0]
        pred = {**qa, 'text': qa['target'], 'completed': True}
        metrics = score_hop_questions([pred])
        self.assertEqual(metrics['final_answer_accuracy'], 1)
        self.assertEqual(metrics['whole_reply_unique_color_accuracy_legacy'], 0)
        self.assertEqual(metrics['full_reply_exact_match'], 1)
        pred['text'] += '\nFinal answer: blue'
        self.assertEqual(score_hop_questions([pred])['final_answer_accuracy'], 0)
        pred['text'] = qa['target'] + '\nThe final answer is blue.'
        self.assertEqual(score_hop_questions([pred])['final_answer_accuracy'], 0)
        pred['text'] = 'Key K1 is red.\nFinal answer:\nred'
        self.assertEqual(score_hop_questions([pred])['final_answer_accuracy'], 0)
        pred['text'] = qa['target'] + '\n\n'
        self.assertEqual(score_hop_questions([pred])['final_answer_accuracy'], 1)
        bad = copy.deepcopy(data)
        bad['examples'][0]['target'] = 'Key K1 is red.\nFinal answer: blue'
        with self.assertRaisesRegex(ValueError, 'matching answer'):
            group_hop_examples(bad)
        mixed = copy.deepcopy(data)
        for ex in mixed['examples']:
            ex.pop('episode_id')
        mixed_episode = group_hop_examples(mixed)[0]
        self.assertEqual([q['output_style'] for q in mixed_episode['questions']], ['copy', 'no_copy'])

    @torch.no_grad()
    def test_evaluation_resets_tf_and_free_and_restores_ablation_flags(self):
        pilot = self.pilot()
        pilot.no_d2, pilot.no_d3 = True, True
        starts, answer = [], pilot.answer
        def spy(state, qa, *args, **kwargs):
            if not state.commits['D1']:
                starts.append(state.metadata())
            return answer(state, qa, *args, **kwargs)
        with patch.object(pilot, 'answer', spy):
            result = evaluate_hops(pilot, [sample()], max_tokens=1)
        self.assertEqual(len(starts), 2)
        self.assertTrue(all(s['registered_rows'] == 0 for s in starts))
        self.assertTrue(pilot.no_d2 and pilot.no_d3)
        self.assertEqual(result['n_questions'], 2)
        self.assertEqual(result['by_split_and_hop']['validation/h2']['n_questions'], 2)
        self.assertEqual(result['by_output_style']['no_copy']['n_questions'], 2)
        self.assertEqual(len(result['predictions']), 7)
        self.assertEqual(result['episodes'][0]['teacher_forced_memory']['commits']['D2'], 2)
        self.assertEqual(len(result['episodes'][0]['teacher_forced_predictions']), 7)

    def test_strict_addon_checkpoint_keys_preserved(self):
        pilot = self.pilot()
        addons = add_on_state(pilot)
        load_addons_strict(pilot, addons)
        missing = dict(addons)
        missing.pop(next(iter(missing)))
        with self.assertRaisesRegex(ValueError, 'addon keys differ'):
            load_addons_strict(pilot, missing)
        # Historical source/revision/protocol checks now belong to the shared
        # loader and are exercised by test_checkpoint_package.py. The generic
        # episode no longer has a separate recompose-only checkpoint guard.

    def test_learned_default_loads_old_controlled_gate_tensors_bit_exact(self):
        self.assertEqual(inspect.signature(Pilot.__init__).parameters['gate_policy'].default, 'learned')
        old = self.pilot(gate_policy='question_only')
        with torch.no_grad():
            old.mem.memory_gate.weight.copy_(torch.linspace(-0.17, 0.21, 32).reshape(1, 32))
            old.mem.memory_gate.bias.fill_(0.37)
        addons = {k: v.clone() for k, v in add_on_state(old).items()}
        learned = self.pilot(gate_policy='learned', trainable_gate=True)
        load_addons_strict(learned, addons)
        self.assertEqual(learned.gate_policy, 'learned')
        self.assertFalse(learned.gate_warmup)
        for name, parameter in learned.mem.memory_gate.named_parameters():
            self.assertTrue(torch.equal(parameter, addons['mem.memory_gate.' + name]))
            self.assertTrue(parameter.requires_grad)

    @torch.no_grad()
    def test_learned_gate_decides_both_fact_and_question_turns(self):
        for bias, active in ((8.0, True), (-8.0, False)):
            with self.subTest(active=active):
                pilot = self.pilot(gate_policy='learned')
                pilot.mem.memory_gate.weight.zero_()
                pilot.mem.memory_gate.bias.fill_(bias)
                flags, answer = [], pilot.answer
                def spy(state, qa, *args, **kwargs):
                    result = answer(state, qa, *args, **kwargs)
                    flags.append(pilot.turn_recall_allowed)
                    return result
                with patch.object(pilot, 'answer', spy):
                    _, predictions, state = pilot.episode(sample(), training=True, trace=True)
                self.assertEqual(flags, [False] * 5 + [True] * 2)
                self.assertTrue(all(p['gate_hard'] == active for p in predictions))
                self.assertTrue(all(p['gate_executed'] == active for p in predictions))
                self.assertTrue(all(p['gate_reason'] == 'learned_hard' for p in predictions))
                self.assertEqual(state.commits['D2'], 7 if active else 0)

    def test_assistant_ce_reaches_learned_gate_on_facts_and_questions_without_warmup(self):
        pilot = self.pilot(gate_policy='learned', trainable_gate=True)
        with torch.no_grad():
            pilot.mem.memory_gate.weight.zero_()
            pilot.mem.memory_gate.bias.fill_(-0.2)
        loss, predictions, _ = pilot.episode(sample(), training=True, trace=True)
        self.assertFalse(pilot.gate_warmup)
        self.assertTrue(all(not p['gate_hard'] and p['gate_executed'] for p in predictions))
        self.assertTrue(all(p['gate_reason'] == 'learned_st' for p in predictions))
        gates = [trace['gate_probability_tensor'] for trace in pilot.last_trace]
        gradients = torch.autograd.grad(loss, gates, retain_graph=True, allow_unused=True)
        self.assertTrue(all(g is not None and torch.isfinite(g) for g in gradients))
        self.assertGreater(sum(float(g.abs()) for g in gradients[:5]), 0)
        self.assertGreater(sum(float(g.abs()) for g in gradients[5:]), 0)
        loss.backward()
        self.assertGreater(float(pilot.mem.memory_gate.weight.grad.abs().sum()), 0)
        self.assertTrue(all('recall_timing_label' not in p for p in predictions))

    @torch.no_grad()
    def test_family_annotations_propagate_only_to_outputs_and_grouped_metrics(self):
        data = document()
        data['examples'][0]['family'] = 'ownership'
        data['examples'][1].update({'family': 'location', 'output_style': 'copy',
                                    'target': 'Key K2 is blue.\nAnswer: blue',
                                    'final_answer_prefix': 'Answer:'})
        episode = group_hop_examples(data)[0]
        self.assertEqual([qa['family'] for qa in episode['questions']], ['ownership', 'location'])
        self.assertTrue(all('family' not in turn for turn in model_turns(normalize_episode(episode))))
        result = evaluate_hops(self.pilot(gate_policy='learned'), [episode], max_tokens=1)
        self.assertEqual(result['gate_policy'], 'learned')
        self.assertEqual(result['by_family']['ownership']['n_questions'], 1)
        self.assertEqual(result['by_family']['location']['n_questions'], 1)
        self.assertEqual(result['by_family_and_output_style']['ownership/no_copy']['n_questions'], 1)
        self.assertEqual(result['by_family_and_output_style']['location/copy']['n_questions'], 1)
        questions = [p for p in result['predictions'] if p['turn_type'] == 'question']
        self.assertEqual([p['family'] for p in questions], ['ownership', 'location'])
        self.assertIsNotNone(result['gate_by_turn_type']['fact']['mean_probability'])

    def test_noncolor_single_line_answers_and_multitoken_final_answers(self):
        for answer in ('Lena', 'K7', 'east room'):
            with self.subTest(answer=answer):
                data = document()
                data['examples'] = [data['examples'][0]]
                ex = data['examples'][0]
                ex.update({'answer': answer, 'allowed_answers': ['Lena', 'K7', 'east room'],
                           'target': 'The room contains a red key.\nAnswer: ' + answer,
                           'final_answer_prefix': 'Answer:', 'output_style': 'copy'})
                episode = group_hop_examples(data)[0]
                self.assertIsNone(model_turns(normalize_episode(episode))[5]['color'])
                qa = episode['questions'][0]
                pred = {**qa, 'completed': True, 'text': 'The key is blue.\nAnswer: ' + answer.upper()}
                self.assertEqual(score_hop_questions([pred])['final_answer_accuracy'], 1)
                self.assertIsNone(score_hop_questions([pred])['color_accuracy'])
                pred['text'] += '.'
                self.assertEqual(score_hop_questions([pred])['final_answer_accuracy'], 0)
                ex.pop('final_answer_prefix')
                ex.update({'output_style': 'no_copy', 'target': answer})
                qa = group_hop_examples(data)[0]['questions'][0]
                pred = {**qa, 'text': '  ' + answer.upper().replace(' ', '  ') + '  ', 'completed': True}
                self.assertEqual(score_hop_questions([pred])['final_answer_accuracy'], 1)
        data['examples'][0]['allowed_answers'] = ['Lena', 'lena']
        with self.assertRaisesRegex(ValueError, 'unambiguous'):
            group_hop_examples(data)

    @torch.no_grad()
    def test_same_world_style_variants_are_independent_episodes(self):
        data = document()
        first = {**data['examples'][0], 'episode_id': 'world-no-copy', 'output_style': 'no_copy'}
        second = {**first, 'id': 'paired-copy-q', 'episode_id': 'world-copy', 'output_style': 'copy',
                  'target': 'Key K1 is red.\nFinal answer: red', 'final_answer_prefix': 'Final answer:'}
        data['examples'] = [first, second]
        contaminated = copy.deepcopy(data)
        for ex in contaminated['examples']:
            ex.pop('episode_id')
        with self.assertRaisesRegex(ValueError, 'independent episode_id'):
            group_hop_examples(contaminated)
        contaminated['examples'][0]['pair_id'] = 'paired-query-1'
        contaminated['examples'][1]['pair_id'] = 'paired-query-1'
        contaminated['examples'][1]['question'] += ' Copy the evidence before answering.'
        with self.assertRaisesRegex(ValueError, 'independent episode_id'):
            group_hop_examples(contaminated)
        episodes = group_hop_examples(data)
        self.assertEqual([e['id'] for e in episodes], ['world-no-copy', 'world-copy'])
        self.assertEqual({e['world_id'] for e in episodes}, {'test-world'})
        pilot = self.pilot()
        starts, answer = [], pilot.answer
        def spy(state, qa, *args, **kwargs):
            if state.commits['D1'] == 0:
                starts.append((state.owner, len(state.delta)))
            return answer(state, qa, *args, **kwargs)
        with patch.object(pilot, 'answer', spy):
            result = evaluate_hops(pilot, episodes, max_tokens=1)
        self.assertEqual(starts, [('world-no-copy', 0)] * 2 + [('world-copy', 0)] * 2)
        self.assertEqual(result['n_episodes'], 2)
        self.assertEqual(result['by_output_style']['copy']['n_episodes'], 1)
        self.assertEqual(result['by_output_style']['no_copy']['n_episodes'], 1)
        self.assertTrue(all(e['memory']['commits']['D1'] == 6 for e in result['episodes']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
