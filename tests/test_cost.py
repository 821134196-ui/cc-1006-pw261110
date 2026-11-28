"""The cost model and the executable "ordered loses" example."""

import os
import runpy
import unittest

from pyagg.cost import compare, hash_cost, prefix_cost
from pyagg.generators import ungrouped_prefix_rows


class TestCostModel(unittest.TestCase):
    def test_hash_cost_counts_global_sort(self):
        keys = [(0, k) for k in range(100)]
        cost = hash_cost(keys)
        self.assertEqual(cost.probe_ops, 100)
        self.assertEqual(cost.spill_ops, 0)
        self.assertGreater(cost.sort_ops, 0)
        self.assertEqual(cost.peak_memory_records, 100)

    def test_prefix_cost_charges_spill_and_merge_when_over_budget(self):
        # 1 prefix, 100 groups, budget 10 -> every group spills.
        keys = [(0, k) for k in range(100)]
        cost = prefix_cost(keys, prefix_len=1, max_records=10)
        self.assertEqual(cost.spill_ops, 100)
        self.assertEqual(cost.merge_ops, 100)
        self.assertEqual(cost.peak_memory_records, 10)

    def test_prefix_cost_charges_nothing_extra_under_budget(self):
        keys = [(0, k) for k in range(5)]
        cost = prefix_cost(keys, prefix_len=1, max_records=100)
        self.assertEqual(cost.spill_ops, 0)
        self.assertEqual(cost.merge_ops, 0)

    def test_ordered_wins_when_prefixes_are_small(self):
        keys = [(p, k) for p in range(100) for k in range(5)]
        result = compare(keys, prefix_len=1, max_records=20)
        self.assertTrue(result["ordered_is_cheaper"], result)

    def test_ordered_loses_when_one_prefix_holds_everything(self):
        rows = ungrouped_prefix_rows(n_prefixes=1, distinct_per_prefix=500)
        keys = [(r["p"], r["k"]) for r in rows]
        result = compare(keys, prefix_len=1, max_records=16)
        self.assertFalse(result["ordered_is_cheaper"], result)
        self.assertGreater(result["prefix_minus_hash_total"], 0)

    def test_dedup_within_prefix(self):
        # Repeating keys must not inflate the group count.
        keys = [(0, 0), (0, 0), (0, 1)]  # not prefix-sorted by full key, fine
        cost = prefix_cost(keys, prefix_len=1, max_records=10)
        # 2 distinct groups, no spill
        self.assertEqual(cost.spill_ops, 0)

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            prefix_cost([(0, 0)], prefix_len=1, max_records=0)


class TestExample(unittest.TestCase):
    def test_example_runs(self):
        # The example is the "runnable evidence"; smoke it end to end.
        path = os.path.join(
            os.path.dirname(__file__), "..", "examples", "when_ordered_loses.py"
        )
        ns = runpy.run_path(os.path.abspath(path), run_name="not_main")
        self.assertEqual(ns["main"]([]), 0)


if __name__ == "__main__":
    unittest.main()
