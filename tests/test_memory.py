"""Memory invariants for the independent third-paper P1 prototype."""

from __future__ import annotations

import unittest
from dataclasses import replace
import json
import math

import torch
from torch.nn import functional as F

from looped_delta_ngram.memory import LoopedMemory, MemoryConfig


class MemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(103)
        self.config = MemoryConfig(
            hidden_size=8, num_heads=2, row_dim=6, buckets=32,
            writer_width=12, key_dim=4, head_dim=3, delta_cap=2.0, seed=17, retrieval_space='registered',
        )
        self.memory = LoopedMemory(self.config)
        self.query = torch.randn(8, requires_grad=True)

    def populated(self, count=20, owner="owner-a"):
        state = self.memory.empty(owner)
        for index in range(count):
            row = (index % self.config.num_heads, index // self.config.num_heads)
            state.delta[row] = (torch.randn(6) * 0.3).requires_grad_()
            state.counts[row] = 1
        return state

    def test_global_top8_boundaries_and_persistence(self):
        for count in (0, 1, 7, 20):
            with self.subTest(count=count):
                state = self.populated(count)
                before = state.metadata()
                result = self.memory.retrieve(state, self.query, mode="hard")
                self.assertEqual(len(result.rows), min(8, count))
                self.assertEqual(len(result.candidates), count)
                self.assertEqual(result.value.shape, (self.config.num_heads * self.config.row_dim,))
                self.assertEqual(state.metadata(), before)
                self.assertEqual(len(state.delta), count)
                if count:
                    self.assertAlmostEqual(float(result.weights.detach().sum()), 1.0, places=6)
                else:
                    self.assertEqual(float(result.value.abs().sum()), 0.0)

    def test_slots_use_global_weights_without_per_head_renormalization(self):
        state = self.populated(20)
        for mode, alpha in (("hard", 1.0), ("dense", 0.0), ("mixed", 0.4)):
            with self.subTest(mode=mode):
                result = self.memory.retrieve(state, self.query, mode=mode, alpha=alpha)
                rows, totals = self.memory.total_rows(state)
                expected = torch.zeros(self.config.num_heads, self.config.row_dim)
                for index, (head, _) in enumerate(rows):
                    expected[head] += result.all_weights[index] * totals[index]
                torch.testing.assert_close(result.value, expected.flatten())
                self.assertAlmostEqual(float(result.all_weights.detach().sum()), 1.0, places=6)

    def test_dense_retrieval_reaches_unselected_scores_through_final_ce(self):
        state = self.populated(20)
        for mode in ("hard", "dense", "mixed"):
            with self.subTest(mode=mode):
                result = self.memory.retrieve(state, self.query, mode=mode, alpha=0.5)
                scalar = result.value @ torch.linspace(-1.0, 1.0, self.config.num_heads * self.config.row_dim)
                logits = torch.stack((scalar, -scalar)).reshape(1, 2)
                loss = F.cross_entropy(logits, torch.tensor([0]))
                grad = torch.autograd.grad(loss, result.scores, retain_graph=True)[0]
                outside = torch.ones(len(result.candidates), dtype=torch.bool)
                outside[result.indices] = False
                if mode == "hard":
                    self.assertEqual(float(grad[outside].abs().sum()), 0.0)
                    self.assertLess(abs(float(grad.sum())), 1e-6)
                else:
                    self.assertGreater(float(grad[outside].abs().sum()), 1e-8)

    def test_default_scaled_dot_matches_v1_exactly(self):
        self.assertEqual(self.config.score_mode, "scaled_dot")
        state = self.populated(20)
        read = self.memory.retrieve(state, self.query)
        rows, total = self.memory.total_rows(state)
        heads = torch.tensor([row[0] for row in rows])
        query = self.memory.query_net(self.query)
        keys = self.memory.key_net(torch.cat((total, self.memory.key_head_embedding(heads)), -1))
        expected = (keys @ query) / math.sqrt(self.config.key_dim)
        torch.testing.assert_close(read.scores, expected, rtol=0, atol=0)

    def test_cosine_scores_bounded_and_temperature_applied_once(self):
        self.memory = LoopedMemory(replace(self.config, score_mode="cosine"))
        state = self.populated(20)
        read = self.memory.retrieve(state, self.query, mode="dense", temperature=0.2)
        self.assertLessEqual(float(read.scores.detach().abs().max()), 1.0 + 1e-6)
        rows, total = self.memory.total_rows(state)
        heads = torch.tensor([row[0] for row in rows])
        query = self.memory.query_net(self.query)
        keys = self.memory.key_net(torch.cat((total, self.memory.key_head_embedding(heads)), -1))
        expected = F.normalize(keys, dim=-1, eps=1e-8) @ F.normalize(query, dim=-1, eps=1e-8)
        torch.testing.assert_close(read.scores, expected, rtol=0, atol=0)
        torch.testing.assert_close(read.all_weights, (expected / 0.2).softmax(0), rtol=0, atol=0)
        self.assertEqual(read.temperature, 0.2)
        self.assertEqual(read.score_mode, "cosine")

    def test_cosine_is_invariant_to_positive_query_and_key_output_scale(self):
        state = self.populated(20)
        before = self.memory.retrieve(state, self.query, mode="dense", temperature=0.2, score_mode="cosine")
        with torch.no_grad():
            self.memory.query_net.weight.mul_(7.0)
            # The last key projection has no bias, so this scales complete keys.
            self.memory.key_net[-1].weight.mul_(3.0)
        after = self.memory.retrieve(state, self.query, mode="dense", temperature=0.2, score_mode="cosine")
        torch.testing.assert_close(after.scores, before.scores, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(after.all_weights, before.all_weights, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(after.value, before.value, rtol=1e-5, atol=1e-6)

    def test_cosine_keeps_final_ce_gradients_to_query_keys_and_unselected_scores(self):
        state = self.populated(20)
        read = self.memory.retrieve(state, self.query, mode="dense", temperature=0.2, score_mode="cosine")
        read.scores.retain_grad()
        scalar = read.value @ torch.linspace(-1.0, 1.0, self.config.num_heads * self.config.row_dim)
        loss = F.cross_entropy(torch.stack((scalar, -scalar))[None], torch.tensor([0]))
        loss.backward()
        outside = torch.ones(len(read.candidates), dtype=torch.bool)
        outside[read.indices] = False
        self.assertGreater(float(read.scores.grad[outside].abs().sum()), 0.0)
        for parameter in (self.memory.query_net.weight, self.memory.key_net[-1].weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0)
        self.assertGreater(float(self.query.grad.abs().sum()), 0.0)

    def test_cosine_zero_vectors_and_empty_read_are_finite(self):
        with torch.no_grad():
            self.memory.query_net.weight.zero_()
            self.memory.key_net[-1].weight.zero_()
        read = self.memory.retrieve(self.populated(20), self.query, score_mode="cosine", temperature=0.2)
        torch.testing.assert_close(read.scores, torch.zeros_like(read.scores), rtol=0, atol=0)
        torch.testing.assert_close(read.weights, torch.full_like(read.weights, 1 / 8), rtol=0, atol=0)
        self.assertTrue(bool(torch.isfinite(read.value).all()))
        empty = self.memory.retrieve(self.memory.empty("empty"), self.query, score_mode="cosine", temperature=0.2)
        self.assertEqual(empty.summary()["candidate_count"], 0)
        self.assertEqual(empty.summary()["score_mode"], "cosine")
        json.dumps(empty.summary(), allow_nan=False)

    def test_read_summary_uses_actual_distribution_and_raw_scores(self):
        state = self.populated(20)
        read = self.memory.retrieve(state, self.query, mode="mixed", alpha=0.3,
                                    temperature=0.2, null_key=True, score_mode="cosine")
        summary = read.summary()
        probabilities = torch.cat((read.all_weights.detach(), read.null_weight.detach().reshape(1)))
        expected_entropy = float(-(probabilities * probabilities.clamp_min(1e-30).log()).sum())
        self.assertAlmostEqual(summary["entropy_nats"], expected_entropy, places=6)
        self.assertAlmostEqual(summary["max_weight"], float(read.all_weights.detach().max()), places=6)
        self.assertAlmostEqual(summary["score_max"], float(read.scores.detach().max()), places=6)
        self.assertEqual(summary["temperature"], 0.2)
        self.assertEqual(summary["candidate_count"], 20)
        json.dumps(summary, allow_nan=False)

    def test_metadata_delta_norm_reports_unclipped_rows(self):
        state = self.memory.empty("norm-audit")
        state.delta[(0, 0)] = torch.tensor([3., 4., 0., 0., 0., 0.], requires_grad=True)
        state.delta[(1, 0)] = torch.tensor([6., 8., 0., 0., 0., 0.], requires_grad=True)
        norms = state.metadata()["delta_norm"]
        self.assertEqual(norms["count"], 2)
        self.assertEqual(norms["mean"], 7.5)
        self.assertEqual(norms["p95"], 9.75)
        self.assertEqual(norms["max"], 10.0)
        self.assertTrue(all(value.requires_grad for value in state.delta.values()))
        self.assertIsNone(MemoryConfig().delta_cap)

    def test_null_weight_is_external_to_real_candidate_storage(self):
        state = self.populated(20)
        result = self.memory.retrieve(state, self.query, null_key=True)
        self.assertEqual(len(result.rows), 8)
        self.assertEqual(len(result.candidates), 20)
        self.assertGreater(float(result.null_weight.detach()), 0.0)
        self.assertAlmostEqual(float((result.all_weights.sum() + result.null_weight).detach()), 1.0, places=6)
        self.assertEqual(len(state.delta), 20)

    def test_native_lookup_uses_exact_history_and_starts_without_fake_ngrams(self):
        state = self.populated(20)
        token_ids = [5, 7, 9, 11]
        full = self.memory.native(state, token_ids)
        heads, width = self.config.num_heads, self.config.row_dim
        self.assertEqual(full.shape, (4, heads * width))
        torch.testing.assert_close(full[0], torch.zeros(heads * width))
        torch.testing.assert_close(full[1].reshape(heads, width)[heads // 2:], torch.zeros(heads // 2, width))
        torch.testing.assert_close(self.memory.native(state, token_ids, start=2), full[2:])

    def test_write_commit_matches_sequential_event_replay(self):
        self.memory = LoopedMemory(replace(self.config, update_mode="sequential"))
        # One physical row per head forces repeat collisions within a segment.
        self.memory.hash_row = lambda token_ids, head: 0
        token_ids = [3, 4, 3, 4]
        hidden = torch.randn(4, 8, requires_grad=True)
        observed = torch.randn(4, 8, requires_grad=True)
        initial = self.memory.empty("collision-owner")
        combined = self.memory.write(initial, "D1", token_ids, hidden, observed)
        sequential = initial.fork()
        triples = self.memory.W1.block_features(hidden)
        for position, head, row in self.memory.events_for(token_ids):
            self.memory._apply_rows(
                sequential, "D1", [(head, row)], hidden[position:position + 1],
                observed[position:position + 1], gate=None, active=True,
                feature_triples=triples[position:position + 1],
            )
        self.assertEqual(combined.counts, sequential.counts)
        self.assertEqual(set(combined.delta), set(sequential.delta))
        for row in combined.delta:
            torch.testing.assert_close(combined.delta[row], sequential.delta[row])
        self.assertEqual(combined.commits["D1"], 1)
        self.assertEqual(initial.delta, {})

    def test_default_legacy_mean_uses_common_snapshot_and_one_count_per_row(self):
        self.assertEqual(self.config.update_mode, "legacy_mean")
        self.memory.hash_row = lambda token_ids, head: 0
        with torch.no_grad():
            for parameter in self.memory.W1.target_head.parameters():
                parameter.zero_()
            self.memory.W1.target_head[-1].bias.fill_(1.0)
            for parameter in self.memory.W1.gate_head.parameters():
                parameter.zero_()
        token_ids = [3, 4, 3, 4]
        hidden = torch.randn(4, self.config.hidden_size)
        state = self.memory.write(self.memory.empty("mean"), "D1", token_ids, hidden, hidden)
        # Every proposal has target=1, beta=.5. Repeats are averaged against the
        # same old zero row: .5, not .875 from three sequential events.
        for row, value in state.delta.items():
            torch.testing.assert_close(value, torch.full_like(value, 0.5))
            self.assertEqual(state.counts[row], 1)

    def test_trainable_block_pool_receives_gradient_after_hidden_detach(self):
        hidden = torch.randn(5, self.config.hidden_size, requires_grad=True)
        observed = torch.randn_like(hidden, requires_grad=True)
        state = self.memory.write(self.memory.empty("pool"), "D1", [2, 3, 5, 7, 11], hidden, observed)
        loss = torch.stack(list(state.delta.values())).square().sum()
        loss.backward()
        self.assertIsNone(hidden.grad)
        self.assertIsNone(observed.grad)
        self.assertIsNotNone(self.memory.W1.pool_score.weight.grad)
        self.assertGreater(float(self.memory.W1.pool_score.weight.grad.abs().sum()), 0.0)

    def test_implicit_base_stays_one_row_after_dtype_transfer(self):
        self.assertEqual(self.memory.base_table.untyped_storage().nbytes(), self.config.row_dim * 4)
        self.memory.to(dtype=torch.float64)
        self.assertEqual(self.memory.base_table.untyped_storage().nbytes(), self.config.row_dim * 8)
        self.assertEqual(tuple(self.memory.base_table.shape),
                         (self.config.num_heads, self.config.buckets, self.config.row_dim))

    def test_writer_initializations_can_be_equal_without_parameter_aliases(self):
        for writer in (self.memory.W2, self.memory.W3):
            writer.load_state_dict(self.memory.W1.state_dict(), strict=True)
        for first, second, third in zip(self.memory.W1.parameters(), self.memory.W2.parameters(), self.memory.W3.parameters()):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
            torch.testing.assert_close(first, third, rtol=0, atol=0)
            self.assertEqual(len({first.data_ptr(), second.data_ptr(), third.data_ptr()}), 3)

    def test_writer_features_detached_but_previous_state_and_writer_train(self):
        state = self.populated(1)
        row = next(iter(state.delta))
        previous = state.delta[row]
        hidden = torch.randn(8, requires_grad=True)
        observed = torch.randn(8, requires_grad=True)
        updated = self.memory.write_row(state, "D1", row, hidden, observed)
        loss = updated.delta[row].square().sum()
        loss.backward()
        self.assertIsNone(hidden.grad)
        self.assertIsNone(observed.grad)
        self.assertIsNotNone(previous.grad)
        self.assertGreater(float(previous.grad.abs().sum()), 0.0)
        trainable_grads = [p.grad for p in self.memory.W1.parameters() if p.grad is not None]
        self.assertTrue(trainable_grads)
        self.assertGreater(sum(float(g.abs().sum()) for g in trainable_grads), 0.0)
        self.assertFalse(self.memory.base_table.requires_grad)

    def test_closed_d2_preserves_numeric_state_and_all_metadata(self):
        state = self.populated(2)
        row = next(iter(state.delta))
        before = state.metadata()
        gate = torch.tensor(0.0, requires_grad=True)
        updated = self.memory.write_row(
            state, "D2", row, torch.randn(8), torch.randn(8), gate=gate, active=False
        )
        self.assertEqual(updated.metadata(), before)
        self.assertEqual(updated.counts, state.counts)
        self.assertEqual(set(updated.delta), set(state.delta))
        for key in state.delta:
            torch.testing.assert_close(updated.delta[key], state.delta[key], rtol=0, atol=0)
        self.assertIsNotNone(updated.delta[row].grad_fn)

    def test_owner_states_and_forks_do_not_share_mutable_registries(self):
        first = self.populated(2, owner="first")
        second = self.memory.empty("second")
        forked = first.fork()
        forked.delta[(1, 12)] = torch.ones(6)
        forked.counts[(1, 12)] = 1
        forked.commits["D3"] += 1
        self.assertNotIn((1, 12), first.delta)
        self.assertNotIn((1, 12), first.counts)
        self.assertEqual(first.commits["D3"], 0)
        self.assertEqual(second.delta, {})
        self.assertEqual(second.owner, "second")
        self.assertEqual(first.owner, "first")

    def test_detach_only_at_explicit_window_boundary(self):
        state = self.populated(2)
        detached = state.detach()
        self.assertTrue(all(value.requires_grad for value in state.delta.values()))
        self.assertTrue(all(not value.requires_grad for value in detached.delta.values()))
        self.assertEqual(state.counts, detached.counts)
        self.assertEqual(state.owner, detached.owner)


if __name__ == "__main__":
    unittest.main(verbosity=2)
