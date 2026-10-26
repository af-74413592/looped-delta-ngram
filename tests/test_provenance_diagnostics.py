"""Independent tests for offline, multi-source row diagnostics."""

import copy
import itertools
import json
import math
import unittest

from looped_delta_ngram.diagnostics.provenance import add_source_rows, audit_retrieval, uniform_hit_probability


class ProvenanceTests(unittest.TestCase):
    def test_uniform_hit_probability_matches_enumerated_sampling(self):
        for n in range(1, 8):
            for m in range(n + 1):
                relevant = set(range(m))
                for k in range(n + 1):
                    samples = list(itertools.combinations(range(n), k))
                    truth = sum(bool(set(sample) & relevant) for sample in samples) / len(samples)
                    self.assertAlmostEqual(uniform_hit_probability(n, m, k), truth, places=14)

    def test_multiple_relevant_rows_do_not_use_single_row_baseline(self):
        self.assertAlmostEqual(uniform_hit_probability(74, 1, 8), 8 / 74)
        self.assertAlmostEqual(uniform_hit_probability(74, 10, 8),
                               1 - math.comb(64, 8) / math.comb(74, 8))
        self.assertGreater(uniform_hit_probability(74, 10, 8), 0.70)

    def test_shared_rows_rank_weight_mass_and_question_write_categories(self):
        candidates = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]
        scores = [0.1, 1.2, 1.2, -0.3, 0.2]
        sources = {(0, 0): {"a"}, (0, 1): {"b"}, (1, 0): {"a", "b"}, (1, 2): {"c"}}
        before = copy.deepcopy(sources)
        result = audit_retrieval(
            candidates, scores, [(0, 1), (1, 0)], sources, "a",
            all_weights=[0.1, 0.35, 0.4, 0.05, 0.1],
            question_touched_rows={(1, 0), (1, 1)}, question_new_rows={(1, 1)},
        )
        self.assertEqual(result["relevant_candidate_count"], 2)
        self.assertEqual(result["selected_relevant_count"], 1)
        self.assertTrue(result["hit_at_k"])
        self.assertEqual(result["relevant_best_rank"], 2)
        self.assertAlmostEqual(result["random_hit_at_k"], 0.7)
        self.assertAlmostEqual(result["relevant_weight_mass"], 0.5)
        self.assertAlmostEqual(result["selected_relevant_weight_mass"], 0.4)
        self.assertAlmostEqual(result["selected_weight_mass"], 0.75)
        self.assertEqual(result["shared_source_selected_fraction"], 0.5)
        self.assertEqual(result["shared_source_candidate_fraction"], 0.2)
        self.assertEqual(result["question_touched_selected_fraction"], 0.5)
        self.assertEqual(result["question_new_selected_fraction"], 0.0)
        self.assertFalse(result["exclusive_hit_at_k"])
        self.assertEqual(result["exclusive_relevant_best_rank"], 4)
        self.assertTrue(result["selection_matches_score_topk"])
        self.assertEqual(sources, before)
        json.dumps(result)  # No set, tensor, NaN, or custom object escapes.

    def test_empty_candidates_missing_support_and_empty_selection(self):
        empty = audit_retrieval([], [], [], {}, "absent", all_weights=[])
        self.assertEqual(empty["candidate_count"], 0)
        self.assertFalse(empty["hit_at_k"])
        self.assertIsNone(empty["relevant_best_rank"])
        self.assertEqual(empty["random_hit_at_k"], 0.0)
        absent = audit_retrieval([(0, 1)], [3.0], [(0, 1)], {}, "absent")
        self.assertEqual(absent["relevant_candidate_count"], 0)
        self.assertIsNone(absent["relevant_best_rank"])
        no_read = audit_retrieval([(0, 1)], [3.0], [], {(0, 1): {"a"}}, "a")
        self.assertFalse(no_read["hit_at_k"])
        self.assertEqual(no_read["random_hit_at_k"], 0.0)

    def test_rank_ties_use_physical_ids_not_input_list_order(self):
        result = audit_retrieval([(1, 1), (0, 3), (0, 2)], [2.0, 2.0, 2.0],
                                 [(0, 2)], {(0, 3): {"a"}}, "a")
        self.assertEqual(result["relevant_best_rank"], 2)
        self.assertTrue(result["selection_matches_score_topk"])

    def test_historical_provenance_union_retains_shared_sources_without_mutation(self):
        original = {(0, 1): {"fact-a"}}
        after = add_source_rows(original, [(0, 1), (1, 2), (1, 2)], "fact-b")
        self.assertEqual(after[(0, 1)], {"fact-a", "fact-b"})
        self.assertEqual(after[(1, 2)], {"fact-b"})
        self.assertEqual(original, {(0, 1): {"fact-a"}})

    def test_dense_mass_is_not_confused_with_logged_top8_mass(self):
        candidates = [(0, index) for index in range(12)]
        result = audit_retrieval(candidates, list(range(12)), candidates[-8:],
                                 {candidates[0]: {7}}, 7, all_weights=[1 / 12] * 12)
        self.assertFalse(result["hit_at_k"])
        self.assertAlmostEqual(result["relevant_weight_mass"], 1 / 12)
        self.assertEqual(result["selected_relevant_weight_mass"], 0.0)
        self.assertAlmostEqual(result["selected_weight_mass"], 8 / 12)

    def test_null_value_mass_may_leave_real_weights_below_one(self):
        result = audit_retrieval([(0, 1)], [0.0], [(0, 1)], {(0, 1): {"a"}}, "a",
                                 all_weights=[0.5])
        self.assertEqual(result["all_weight_mass"], 0.5)

    def test_invalid_registry_or_score_inputs_fail_explicitly(self):
        with self.assertRaises(ValueError):
            audit_retrieval([(0, 1), (0, 1)], [0.0, 1.0], [], {}, "a")
        with self.assertRaises(ValueError):
            audit_retrieval([(0, 1)], [0.0], [(0, 2)], {}, "a")
        with self.assertRaises(ValueError):
            audit_retrieval([(0, 1)], [math.nan], [], {}, "a")
        with self.assertRaises(ValueError):
            audit_retrieval([(0, 1)], [0.0], [], {}, "a", question_new_rows=[(0, 1)])
        with self.assertRaises(ValueError):
            audit_retrieval([(0, 1)], [0.0], [], {}, "a", all_weights=[1.1])
        with self.assertRaises(ValueError):
            uniform_hit_probability(3, 4, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
