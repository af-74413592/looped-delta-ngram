"""Fast causal/gradient tests with a randomly initialized, frozen tiny Qwen3.

These checks validate runner mechanics, not real-model quality or tokenization.
The toy tokenizer uses exact regex offsets; the production tokenizer is still
covered by the actual model smoke run.
"""

from __future__ import annotations

import re
import unittest
import copy
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from looped_delta_ngram.memory import LoopedMemory, MemoryConfig
from looped_delta_ngram.model.pilot import Pilot
from looped_delta_ngram.eval.evaluate import evaluate
from looped_delta_ngram.data.worlds import controlled_dataset


from helpers_cpu import ToyTokenizer, tiny_pilot


class RunnerBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def state(self, pilot):
        return pilot.ingest(pilot.mem.empty("test-owner"), "Mira has a red key.")

    def sample(self):
        return {
            "id": "six-turns",
            "facts": ["Mira has a red key.", "Lena has a blue key.",
                      "Nora has a green key.", "Tara has a yellow key."],
            "questions": [
                {"question": "What color is Mira's key?", "target": "Mira has a red key.",
                 "color": "red", "entity": "Mira"},
                {"question": "What color is Lena's key?", "target": "Lena has a blue key.",
                 "color": "blue", "entity": "Lena"},
            ],
        }

    def test_zero_gate_replays_f1_exactly_in_both_input_modes(self):
        for mode in ("recompose", "hidden_feedback"):
            with self.subTest(mode=mode):
                pilot = tiny_pilot(mode)
                state = self.state(pilot)
                pilot.prepare(state, "What color is Mira's key?", gate_value=0.0, trace=True)
                trace = pilot.last_trace[-1]
                torch.testing.assert_close(trace["h1_last_logits"], trace["h2_last_logits"], rtol=0, atol=0)
                self.assertEqual(trace["pre_d2"].metadata(), trace["post_d2"].metadata())
                self.assertEqual(trace["pre_d2"].counts, trace["post_d2"].counts)

    def test_zero_gate_cache_matches_one_pass_during_later_decoding(self):
        for mode in ("recompose", "hidden_feedback"):
            with self.subTest(mode=mode):
                pilot = tiny_pilot(mode)
                state = self.state(pilot)
                question = "What color is Mira's key?"
                _, loop_cache, loop_state, loop_ids = pilot.prepare(state, question, gate_value=0.0)
                pilot.no_recall = True
                _, base_cache, base_state, base_ids = pilot.prepare(state, question)
                for token in pilot.ids("Mira has"):
                    loop_ids = loop_ids + [token]
                    base_ids = base_ids + [token]
                    loop_hidden, loop_cache = pilot.run_base(
                        pilot.embeddings([token]), loop_cache,
                        residual=pilot.native(loop_state, loop_ids, start=len(loop_ids) - 1))
                    base_hidden, base_cache = pilot.run_base(
                        pilot.embeddings([token]), base_cache,
                        residual=pilot.native(base_state, base_ids, start=len(base_ids) - 1))
                    torch.testing.assert_close(loop_hidden, base_hidden, rtol=0, atol=0)

    def test_d2_does_not_change_first_prediction_or_receive_its_loss(self):
        pilot = tiny_pilot()
        state = self.state(pilot)
        first, _, after, _ = pilot.prepare(state, "What color is Mira's key?", retrieval_mode="dense")
        self.assertEqual(after.commits["D2"], 1)
        loss = F.cross_entropy(pilot.logit(first)[None], torch.tensor([3]))
        grads = torch.autograd.grad(loss, list(pilot.mem.W2.parameters()), allow_unused=True)
        self.assertTrue(all(value is None for value in grads))
        pilot.no_d2 = True
        reference, _, _, _ = pilot.prepare(state, "What color is Mira's key?", retrieval_mode="dense")
        torch.testing.assert_close(pilot.logit(first), pilot.logit(reference), rtol=0, atol=0)

    def test_d3_has_only_future_question_gradient(self):
        pilot = tiny_pilot()
        state = self.state(pilot)
        qa = {"question": "What color is Mira's key?", "target": "Mira has a red key."}
        state, current_loss, _ = pilot.answer(state, qa, training=True, retrieval_mode="dense")
        self.assertEqual(state.commits["D3"], 1)
        grads = torch.autograd.grad(current_loss, list(pilot.mem.W3.parameters()),
                                    allow_unused=True, retain_graph=True)
        self.assertTrue(all(value is None for value in grads))
        _, future_loss, _ = pilot.answer(state, qa, training=True, retrieval_mode="dense")
        future_grads = torch.autograd.grad(future_loss, list(pilot.mem.W3.parameters()), allow_unused=True)
        self.assertGreater(sum(float(value.abs().sum()) for value in future_grads if value is not None), 0.0)
        self.assertTrue(all(parameter.grad is None for parameter in pilot.base.parameters()))

    def test_future_teacher_forcing_token_cannot_change_earlier_logits(self):
        pilot = tiny_pilot()
        state = self.state(pilot)
        original_logit = pilot.logit
        histories = []
        for color in ("red", "blue"):
            observed_logits = []

            def record(hidden):
                value = original_logit(hidden)
                observed_logits.append(value.detach().clone())
                return value

            pilot.logit = record
            qa = {"question": "What color is Mira's key?", "target": f"Mira has a {color} key."}
            pilot.answer(state, qa, training=True, retrieval_mode="dense")
            histories.append(observed_logits)
        pilot.logit = original_logit
        # The first differing target is index 3; even its prediction must match.
        for index in range(4):
            torch.testing.assert_close(histories[0][index], histories[1][index], rtol=0, atol=0)

    def test_cached_block_and_incremental_continuation_match(self):
        pilot = tiny_pilot()
        state = self.state(pilot)
        question = "What color is Mira's key?"
        _, block_cache, block_state, prefix = pilot.prepare(state, question, retrieval_mode="dense")
        _, step_cache, step_state, step_prefix = pilot.prepare(state, question, retrieval_mode="dense")
        continuation = pilot.ids("Mira has a red")
        full_ids = prefix + continuation
        inputs = pilot.embeddings(continuation)
        residual = pilot.native(block_state, full_ids, start=len(prefix))
        block_hidden, _ = pilot.run_base(inputs, block_cache, residual=residual)
        step_hidden = []
        for token in continuation:
            step_prefix = step_prefix + [token]
            inputs = pilot.embeddings([token])
            residual = pilot.native(step_state, step_prefix, start=len(step_prefix) - 1)
            hidden, step_cache = pilot.run_base(inputs, step_cache, residual=residual)
            step_hidden.append(hidden[-1])
        # BF16 SDPA reduction order can differ between block and one-token calls.
        torch.testing.assert_close(block_hidden, torch.stack(step_hidden), rtol=0.03, atol=0.03)

    def test_temporary_block_hook_is_removed_on_success_and_failure(self):
        pilot = tiny_pilot()
        block = pilot.base.model.layers[1]
        self.assertEqual(len(block._forward_pre_hooks), 0)
        ids = pilot.ids("Mira has a key.")
        capture = {}
        pilot.run_base(pilot.embeddings(ids), residual=torch.zeros(len(ids), 32), capture_entry=capture)
        self.assertEqual(len(block._forward_pre_hooks), 0)
        self.assertEqual(capture["base"].shape, (len(ids), 32))
        with self.assertRaises(RuntimeError):
            pilot.run_base(pilot.embeddings(ids), residual=torch.zeros(len(ids), 31))
        self.assertEqual(len(block._forward_pre_hooks), 0)

    def test_question_body_keeps_tokens_mixed_with_boundary_whitespace(self):
        pilot = tiny_pilot()

        class BoundaryTokenizer(ToyTokenizer):
            def pieces(self, text):
                return list(re.finditer(r" ?\w+|[^\w\s]\n?", text))

        pilot.tokenizer = BoundaryTokenizer()
        question = "What color is Mira's key?"
        prefix = pilot.tokenizer.apply_chat_template([{"role": "user", "content": question}])
        ids = pilot.ids(prefix)
        offsets = pilot.tokenizer(prefix)["offset_mapping"]
        low = prefix.index(question)
        high = low + len(question)
        expected = [token for token, (a, b) in zip(ids, offsets) if a < high and b > low]
        captured = []
        write = pilot.mem.write

        def record(state, stage, token_ids, *args, **kwargs):
            captured.append((stage, list(token_ids)))
            return write(state, stage, token_ids, *args, **kwargs)

        pilot.mem.write = record
        pilot.prepare(pilot.mem.empty("boundary"), question)
        self.assertEqual(captured[0], ("D1", expected))
        self.assertTrue(pilot.tokenizer.decode([expected[0]]).endswith("What"))
        self.assertEqual(pilot.tokenizer.decode([expected[-1]]), "?\n")

    def test_learned_closed_training_gate_receives_ce_gradient_and_preserves_d2(self):
        for mode in ("recompose", "hidden_feedback"):
            with self.subTest(mode=mode):
                pilot = tiny_pilot(mode)
                pilot.gate_policy = "learned"
                pilot.mem.memory_gate.requires_grad_(True)
                with torch.no_grad():
                    pilot.mem.memory_gate.weight.zero_()
                    pilot.mem.memory_gate.bias.fill_(-2.0)
                first, _, _, _ = pilot.prepare(self.state(pilot), "What color is Mira's key?",
                                                retrieval_mode="dense", trace=True)
                trace = pilot.last_trace[-1]
                self.assertFalse(trace["gate_hard"])
                self.assertTrue(trace["gate_executed"])
                self.assertEqual(trace["gate_reason"], "learned_st")
                torch.testing.assert_close(trace["h1_last_logits"], trace["h2_last_logits"], rtol=0, atol=0)
                self.assertEqual(trace["pre_d2"].metadata(), trace["post_d2"].metadata())
                self.assertEqual(trace["pre_d2"].counts, trace["post_d2"].counts)
                for row in trace["pre_d2"].delta:
                    torch.testing.assert_close(trace["pre_d2"].delta[row], trace["post_d2"].delta[row], rtol=0, atol=0)
                loss = F.cross_entropy(pilot.logit(first)[None], torch.tensor([3]))
                gradients = torch.autograd.grad(loss, list(pilot.mem.memory_gate.parameters()))
                self.assertGreater(sum(float(gradient.abs().sum()) for gradient in gradients), 0.0)

    def test_hard_closed_eval_gate_skips_retrieval_loop_but_replies_and_commits_d3(self):
        pilot = tiny_pilot()
        state = self.state(pilot)
        pilot.gate_policy = "learned"
        # A leftover warmup flag must never force an evaluation-time extra loop.
        pilot.gate_warmup = True
        with torch.no_grad():
            pilot.mem.memory_gate.weight.zero_()
            pilot.mem.memory_gate.bias.fill_(-2.0)

        def forbidden_retrieval(*args, **kwargs):
            raise AssertionError("A hard-closed evaluation gate called retrieval")

        pilot.mem.retrieve = forbidden_retrieval
        run_base = pilot.run_base
        calls = []

        def record(*args, **kwargs):
            calls.append((len(args[0]), kwargs.get("base_override") is not None))
            return run_base(*args, **kwargs)

        pilot.run_base = record
        forced = pilot.ids("Noted.") + [pilot.eos]
        pending = iter(forced)

        def forced_logit(hidden):
            logits = hidden.new_full((pilot.base.config.vocab_size,), -1000.0)
            logits[next(pending)] = 1000.0
            return logits

        pilot.logit = forced_logit
        with torch.no_grad():
            state, loss, prediction = pilot.answer(
                state, {"question": "Mira has a red key."}, training=False,
            )
        self.assertIsNone(loss)
        self.assertTrue(prediction["completed"])
        self.assertEqual(prediction["tokens"], len(forced) - 1)
        self.assertEqual(state.commits["D2"], 0)
        self.assertEqual(state.commits["D3"], 1)
        self.assertEqual(sum(length > 1 for length, _ in calls), 1)
        self.assertTrue(all(not overridden for _, overridden in calls))

    def test_every_fact_is_a_complete_assistant_turn_with_ce_and_d3(self):
        pilot = tiny_pilot()

        def forbidden_silent_ingest(*args, **kwargs):
            raise AssertionError("A fact bypassed the ordinary reply path")

        pilot.ingest = forbidden_silent_ingest
        loss, predictions, state = pilot.episode(self.sample(), training=True, retrieval_mode="dense", trace=True)
        self.assertEqual(state.commits, {"D1": 6, "D2": 6, "D3": 6})
        self.assertEqual(len(predictions), 6)
        self.assertEqual([value["turn_type"] for value in predictions], ["fact"] * 4 + ["question"] * 2)
        self.assertTrue(all(value["completed"] for value in predictions))
        self.assertTrue(all(value["target"].startswith("Noted. ") for value in predictions[:4]))
        breakdown = pilot.last_loss_breakdown
        expected = (4 * breakdown["fact"] + 2 * breakdown["question"]) / 6
        self.assertAlmostEqual(float(loss.detach()), expected, places=5)
        self.assertEqual(len(pilot.last_trace), 6)

    def test_fact_targets_follow_actual_mismatched_input_and_future_labels_do_not_enter_prefill(self):
        pilot = tiny_pilot()
        sample = self.sample()
        # This marker must never appear while any fact reply is being prepared.
        sample["questions"][0]["target"] = "UNIQUE_FUTURE_TARGET_SENTINEL"
        sample["questions"][1]["target"] = "ANOTHER_FUTURE_TARGET_SENTINEL"
        captured = []
        prepare = pilot.prepare

        def record(state, question, *args, **kwargs):
            captured.append(question)
            self.assertNotIn("TARGET_SENTINEL", question)
            return prepare(state, question, *args, **kwargs)

        pilot.prepare = record
        _, predictions, _ = pilot.episode(sample, training=True, evidence_mode="mismatch")
        changed_facts = ["Mira has a blue key.", "Lena has a green key.",
                         "Nora has a yellow key.", "Tara has a red key."]
        self.assertEqual(captured[:4], changed_facts)
        self.assertEqual([value["target"] for value in predictions[:4]],
                         ["Noted. " + fact for fact in changed_facts])
        self.assertEqual(captured[4:], [question["question"] for question in sample["questions"]])

    def test_eval_reports_only_questions_as_main_score_and_handles_closed_gate_traces(self):
        pilot = tiny_pilot()
        pilot.gate_policy = "learned"
        pilot.gate_warmup = True
        with torch.no_grad():
            pilot.mem.memory_gate.weight.zero_()
            pilot.mem.memory_gate.bias.fill_(-2.0)

        def forbidden_retrieval(*args, **kwargs):
            raise AssertionError("Hard-off evaluation unexpectedly retrieved")

        pilot.mem.retrieve = forbidden_retrieval
        result = evaluate(pilot, [self.sample()], evidence_mode="mismatch")
        self.assertEqual(result["n_questions"], 2)
        self.assertEqual(result["fact_reply_metrics"]["n_questions"], 4)
        self.assertEqual(len(result["predictions"]), 6)
        self.assertEqual(set(result["teacher_forced_ce_by_turn_type"]), {"fact", "question"})
        self.assertEqual(result["counterfactual_assignment_metrics"]["n_questions"], 2)
        for kind in ("fact", "question"):
            self.assertEqual(result["gate_by_turn_type"][kind]["trigger_rate"], 0.0)
        self.assertTrue(all(not item["gate_executed"] for item in result["predictions"]))
        self.assertEqual(pilot.last_trace, [])

    def test_controlled_dataset_requires_all_four_answers_for_identical_questions(self):
        data = controlled_dataset()
        self.assertEqual({key: len(value) for key, value in data.items()},
                         {"train": 16, "validation": 12, "test": 24})

        def world(sample):
            return tuple(tuple(pair) for pair in sample["world"])

        training_counts = Counter(world(sample) for sample in data["train"])
        self.assertEqual(len(training_counts), 8)
        self.assertEqual(set(training_counts.values()), {2})
        validation = {world(sample) for sample in data["validation"]}
        test = {world(sample) for sample in data["test"]}
        self.assertEqual(len(validation), 12)
        self.assertEqual(len(test), 24)
        self.assertFalse(set(training_counts) & validation)
        self.assertFalse(set(training_counts) & test)
        self.assertFalse(validation & test)
        answers = {}
        for sample in data["train"]:
            for qa in sample["questions"]:
                answers.setdefault(qa["question"], []).append(qa["color"])
        self.assertEqual(len(answers), 8)
        for colors in answers.values():
            self.assertEqual(Counter(colors), Counter({"red": 1, "blue": 1, "green": 1, "yellow": 1}))

    def test_controlled_policy_skips_fact_loops_but_keeps_all_replies_and_two_question_reads(self):
        for mode in ("recompose", "hidden_feedback"):
            with self.subTest(mode=mode):
                pilot = tiny_pilot(mode, "cosine", 0.2, "question_only", diagnostics=True)
                retrieve = pilot.mem.retrieve
                reads = []

                def record(*args, **kwargs):
                    self.assertTrue(pilot.turn_recall_allowed)
                    self.assertEqual(kwargs["temperature"], 0.2)
                    value = retrieve(*args, **kwargs)
                    reads.append(value)
                    return value

                pilot.mem.retrieve = record
                loss, predictions, state = pilot.episode(self.sample(), training=True,
                                                        retrieval_mode="dense", trace=True)
                self.assertEqual(state.commits, {"D1": 6, "D2": 2, "D3": 6})
                self.assertEqual(len(reads), 2)
                self.assertEqual([item["gate_executed"] for item in pilot.last_trace], [False] * 4 + [True] * 2)
                self.assertTrue(all(item["completed"] for item in predictions))
                self.assertTrue(all(not parameter.requires_grad for parameter in pilot.mem.memory_gate.parameters()))
                for prediction in predictions[4:]:
                    read = prediction["retrieval"]
                    self.assertEqual(read["temperature"], 0.2)
                    self.assertEqual(read["score_mode"], "cosine")
                    self.assertGreaterEqual(read["score_min"], -1.000001)
                    self.assertLessEqual(read["score_max"], 1.000001)
                    provenance = read["provenance"]
                    self.assertGreater(provenance["relevant_candidate_count"], 0)
                    self.assertLessEqual(provenance["question_new_selected_count"],
                                         provenance["question_touched_selected_count"])
                self.assertGreater(float(loss.detach()), 0.0)

    def test_offline_diagnostics_do_not_change_loss_memory_or_parameter_gradients(self):
        ordinary = tiny_pilot(score_mode="cosine", temperature=0.2, gate_policy="question_only")
        instrumented = copy.deepcopy(ordinary)
        instrumented.diagnostics = True
        losses, states = [], []
        for pilot in (ordinary, instrumented):
            loss, _, state = pilot.episode(self.sample(), training=True, retrieval_mode="dense")
            losses.append(loss)
            states.append(state)
        torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
        self.assertEqual(states[0].counts, states[1].counts)
        self.assertEqual(states[0].commits, states[1].commits)
        for row in states[0].delta:
            torch.testing.assert_close(states[0].delta[row], states[1].delta[row], rtol=0, atol=0)
        for loss in losses:
            loss.backward()
        for (name, left), (_, right) in zip(ordinary.named_parameters(), instrumented.named_parameters()):
            if left.grad is None:
                self.assertIsNone(right.grad, name)
            else:
                torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0, msg=name)

    def test_color_top1_and_rank_respect_greedy_tie_break(self):
        pilot = tiny_pilot(diagnostics=True)
        blue, red = pilot.ids("blue red")

        def tied_logit(hidden):
            values = hidden.new_full((pilot.base.config.vocab_size,), -10.0)
            values[blue] = 2.0
            values[red] = 2.0
            return values

        pilot.logit = tied_logit
        qa = {"question": "What color is Mira's key?", "target": "red", "color": "red"}
        _, _, prediction = pilot.answer(self.state(pilot), qa, training=True)
        self.assertEqual(prediction["token_metrics"]["color_rank"], 2.0)
        self.assertEqual(prediction["token_metrics"]["color_top1"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
