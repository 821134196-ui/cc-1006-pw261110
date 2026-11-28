"""Spilling: correctness under merge, resource release, and guard rails."""

import os
import unittest

from pyagg import (
    HashGroupBy,
    PrefixOrderedGroupBy,
    SpillPolicy,
    get_aggregator,
)
from pyagg.generators import batches, prefix_sorted_rows
from pyagg.spill import DiskTable, InMemoryTable, SpillStore, normalized_bytes
from pyagg.testing import assert_equal, run_both


class TestSpilling(unittest.TestCase):
    def test_merge_of_partial_aggregates_is_correct(self):
        # A tiny budget forces many runs per prefix, so every aggregator sees
        # a disk round trip.
        rows = prefix_sorted_rows(
            n_prefixes=3, completions_per_prefix=40, rows_per_group=3, null_keys=True
        )
        h, p, _, op = run_both(rows, max_bytes=120)
        assert_equal(h, p)
        self.assertGreater(op.stats["spills"], 1)
        self.assertGreater(op.stats["merged_records"], 0)

    def test_every_aggregator_survives_spill(self):
        rows = [
            {"p": 0, "k": k, "v": v}
            for k in range(20)
            for v in (None, k, -k)
        ]
        h, p, _, _ = run_both(rows, max_bytes=100)
        assert_equal(h, p)

    def test_spill_files_are_unlinked_on_prefix_change(self):
        op = PrefixOrderedGroupBy(
            lambda r: (r["p"], r["k"]),
            ["p", "k"],
            {"c": get_aggregator("count")},
            prefix_len=1,
            policy=SpillPolicy(max_bytes=100),
        )
        # Feed prefix 0 fully, forcing spills; nothing is flushed yet.
        for _ in op.feed([{"p": 0, "k": k} for k in range(10)]):
            pass
        paths = list(op._store.paths)
        self.assertTrue(paths, "expected the prefix to have spilled")
        self.assertTrue(all(os.path.exists(path) for path in paths))
        # Opening the next prefix must finalise and unlink the previous runs.
        list(op.feed([{"p": 1, "k": 0}]))
        self.assertTrue(all(not os.path.exists(path) for path in paths))
        op.finish()
        op.close()

    def test_no_temp_files_left_after_run(self):
        rows = prefix_sorted_rows(
            n_prefixes=4, completions_per_prefix=30, rows_per_group=1
        )
        h, p, _, op = run_both(rows, max_bytes=120)
        assert_equal(h, p)
        self.assertGreater(op.stats["spills"], 0)
        self.assertEqual(op.stats["open_runs_at_exit"], 0)

    def test_max_runs_guard(self):
        op = PrefixOrderedGroupBy(
            lambda r: (r["p"], r["k"]),
            ["p", "k"],
            {"c": get_aggregator("count")},
            prefix_len=1,
            policy=SpillPolicy(max_bytes=100, max_runs=1),
        )
        with self.assertRaises(MemoryError):
            op.run([{"p": 0, "k": k} for k in range(50)])
        op.close()

    def test_single_group_larger_than_budget_is_kept(self):
        # One key whose count_distinct accumulator alone exceeds the budget:
        # it must be aggregated, not dropped or spilt forever.
        op = PrefixOrderedGroupBy(
            lambda r: (r["p"], r["k"]),
            ["p", "k"],
            {"cd": get_aggregator("count_distinct")},
            value_fn=lambda r: r["v"],
            prefix_len=1,
            policy=SpillPolicy(max_bytes=64),
        )
        rows = [{"p": 0, "k": 0, "v": i} for i in range(50)]
        out = op.run(rows)
        self.assertEqual(out, [{"key": {"p": 0, "k": 0}, "cd": 50}])

    def test_policy_validation(self):
        with self.assertRaises(ValueError):
            SpillPolicy(max_bytes=0)
        with self.assertRaises(ValueError):
            SpillPolicy(max_runs=0)

    def test_peak_memory_is_bounded_by_budget_plus_one_record(self):
        rows = prefix_sorted_rows(
            n_prefixes=2, completions_per_prefix=200, rows_per_group=1
        )
        budget = 400
        h, p, _, op = run_both(rows, max_bytes=budget)
        assert_equal(h, p)
        # The scope table is flushed before a fresh key would cross the line,
        # so it never holds more than the budget plus one record.
        self.assertLessEqual(
            op.stats["peak_scope_bytes"], budget + normalized_bytes(("", 0)) + 128
        )


class TestSpillPrimitives(unittest.TestCase):
    def test_disk_table_roundtrip(self):
        table = InMemoryTable(["k"])
        table.create(("a",), {"x": [1]}, 40)
        table.create(("b",), {"x": [2]}, 40)
        run = DiskTable()
        run.write(table)
        self.assertEqual(run.nrecords, 2)
        self.assertEqual(sorted(k for k, _ in run.read()), [("a",), ("b",)])
        run.close()
        self.assertFalse(run.exists)

    def test_store_close_is_idempotent(self):
        store = SpillStore()
        table = InMemoryTable(["k"])
        table.create(("a",), {"x": [1]}, 40)
        store.spill(table)
        store.close()
        store.close()

    def test_normalized_bytes_deterministic(self):
        self.assertEqual(normalized_bytes((1, "ab")), normalized_bytes((1, "ab")))
        self.assertGreater(normalized_bytes("aaaaaaaaaa"), normalized_bytes("a"))


if __name__ == "__main__":
    unittest.main()
