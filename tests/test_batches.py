"""Groups that span batch boundaries, and batch-driven feeding."""

import unittest

from pyagg.generators import batches, interleaved_by_prefix
from pyagg.testing import assert_equal, run_both


class TestBatches(unittest.TestCase):
    def test_group_split_across_batches(self):
        # Every full key recurs every `groups_per_prefix` rows, so a batch of
        # size 4 cuts through every group repeatedly.
        rows = interleaved_by_prefix(prefixes=4, groups_per_prefix=12, rows_per_group=6)
        h, p, _, op = run_both(rows, max_bytes=500, batch_size=4)
        assert_equal(h, p)
        self.assertGreater(op.stats["spills"], 0)

    def test_batch_size_one(self):
        rows = interleaved_by_prefix(prefixes=3, groups_per_prefix=7, rows_per_group=3)
        h, p, _, _ = run_both(rows, max_bytes=200, batch_size=1)
        assert_equal(h, p)

    def test_batch_boundary_exactly_on_prefix_change(self):
        rows = [{"p": p, "k": k, "v": 1} for p in range(3) for k in range(4)]
        # every prefix is exactly 4 rows; batches of 4 align with scopes
        h, p, _, op = run_both(rows, max_bytes=10_000, batch_size=4)
        assert_equal(h, p)
        self.assertEqual(op.stats["scopes"], 3)

    def test_batch_boundary_through_a_group(self):
        rows = []
        for p in range(3):
            for _ in range(2):  # same key twice per prefix, adjacent
                rows.append({"p": p, "k": 0, "v": 1})
        # batches of 3 split p=0's two rows and p=1's two rows, etc.
        h, p, _, _ = run_both(rows, max_bytes=10_000, batch_size=1)
        assert_equal(h, p)
        self.assertTrue(all(row["count"] == 2 for row in p))

    def test_finish_returns_open_scope(self):
        from pyagg import PrefixOrderedGroupBy, SpillPolicy, get_aggregator

        op = PrefixOrderedGroupBy(
            lambda r: (r["p"],),
            ["p"],
            {"c": get_aggregator("count")},
            prefix_len=1,
            policy=SpillPolicy(max_bytes=10_000),
        )
        self.assertEqual(list(op.feed([{"p": 1}])), [])  # nothing flushed early
        out = op.finish()
        self.assertEqual(out, [{"key": {"p": 1}, "c": 1}])
        self.assertEqual(op.finish(), [])  # idempotent once closed

    def test_prefix_spanning_many_batches(self):
        rows = [{"p": 0, "k": k % 5, "v": 1} for k in range(100)]
        h, p, _, _ = run_both(rows, max_bytes=128, batch_size=3)
        assert_equal(h, p)
        # five groups, each of 20 rows
        self.assertEqual(sorted(r["count"] for r in p), [20] * 5)

    def test_consistent_with_monolithic_run(self):
        rows = interleaved_by_prefix(prefixes=5, groups_per_prefix=10, rows_per_group=4)
        _, a, _, _ = run_both(rows, max_bytes=300, batch_size=None)
        _, b, _, _ = run_both(rows, max_bytes=300, batch_size=3)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
