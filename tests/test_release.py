"""Spill spill-and-release invariants not covered by correctness diffs."""

import os
import unittest

from pyagg import PrefixOrderedGroupBy, SpillPolicy, get_aggregator
from pyagg.spill import InMemoryTable, SpillStore, normalized_bytes
from pyagg.testing import assert_equal, run_both


class TestBoundedMemory(unittest.TestCase):
    def test_scope_peak_is_bounded_even_with_many_groups(self):
        rows = [{"p": 0, "k": k, "v": 1} for k in range(500)]
        budget = 300
        h, p, _, op = run_both(rows, max_bytes=budget)
        assert_equal(h, p)
        # 500 groups, but the scope never holds more than ~budget bytes.
        self.assertGreater(op.stats["spills"], 0)
        self.assertLess(op.stats["peak_scope_keys"], 20)
        self.assertLess(
            op.stats["peak_scope_bytes"],
            budget + normalized_bytes(("", 0)) + 256,
        )

    def test_peak_does_not_grow_with_global_group_count(self):
        def peak(n_prefixes):
            rows = [
                {"p": p, "k": k, "v": 1}
                for p in range(n_prefixes)
                for k in range(50)
            ]
            _, _, _, op = run_both(rows, max_bytes=400)
            return op.stats["peak_scope_keys"]

        self.assertEqual(peak(2), peak(20))
        self.assertLessEqual(peak(20), 10)

    def test_hash_peak_does_grow_with_global_group_count(self):
        # The contrast that motivates the operator at all.
        rows = [{"p": p, "k": k, "v": 1} for p in range(20) for k in range(50)]
        _, _, h, _ = run_both(rows, max_bytes=400)
        self.assertEqual(h.stats.peak_keys, 1000)

    def test_runs_are_unlinked_between_prefixes(self):
        op = PrefixOrderedGroupBy(
            lambda r: (r["p"], r["k"]),
            ["p", "k"],
            {"c": get_aggregator("count")},
            prefix_len=1,
            policy=SpillPolicy(max_bytes=80),
        )
        for _ in op.feed([{"p": 0, "k": k} for k in range(40)]):
            pass
        paths = list(op._store.paths)
        self.assertGreater(len(paths), 1)
        list(op.feed([{"p": 1, "k": 0}]))  # prefix change flushes and unlinks
        for path in paths:
            self.assertFalse(os.path.exists(path), path)
        op.finish()

    def test_close_releases_open_scope(self):
        op = PrefixOrderedGroupBy(
            lambda r: (r["p"], r["k"]),
            ["p", "k"],
            {"c": get_aggregator("count")},
            prefix_len=1,
            policy=SpillPolicy(max_bytes=80),
        )
        for _ in op.feed([{"p": 0, "k": k} for k in range(30)]):
            pass
        paths = list(op._store.paths)
        self.assertTrue(paths)
        op.close()
        self.assertTrue(all(not os.path.exists(p) for p in paths))
        self.assertEqual(op.stats.open_runs_at_exit, 0)


if __name__ == "__main__":
    unittest.main()
