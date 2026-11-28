"""Cross-check the two engines on clean, prefix-sorted input."""

import unittest

from pyagg.generators import (
    interleaved_by_prefix,
    prefix_sorted_rows,
    skewed_prefix_rows,
)
from pyagg.testing import assert_equal, run_both


class TestEquivalence(unittest.TestCase):
    def test_small_prefixes(self):
        rows = prefix_sorted_rows(n_prefixes=6, completions_per_prefix=7, rows_per_group=3)
        h, p, _, _ = run_both(rows, max_bytes=10_000)
        assert_equal(h, p)

    def test_small_prefixes_with_spill(self):
        rows = prefix_sorted_rows(n_prefixes=6, completions_per_prefix=7, rows_per_group=3)
        h, p, _, op = run_both(rows, max_bytes=160)
        assert_equal(h, p)
        self.assertGreater(op.stats["spills"], 0)

    def test_empty_input(self):
        h, p, _, _ = run_both([], max_bytes=128)
        self.assertEqual(h, [])
        self.assertEqual(p, [])

    def test_single_row(self):
        h, p, _, _ = run_both([{"p": 1, "k": 1, "v": 5}], max_bytes=128)
        assert_equal(h, p)

    def test_single_group_many_rows(self):
        rows = [{"p": 0, "k": 0, "v": i} for i in range(100)]
        h, p, _, _ = run_both(rows, max_bytes=128)
        assert_equal(h, p)

    def test_sorted_on_full_key_skips_scope_sort(self):
        rows = [{"p": p, "k": k, "v": 1} for p in range(4) for k in range(5)]
        h, p, _, op = run_both(rows, max_bytes=10_000)
        assert_equal(h, p)
        self.assertEqual(op.stats["sorted_records"], 0)
        self.assertEqual(op.stats["scopes"], 4)

    def test_unsorted_within_prefix_still_correct(self):
        rows = interleaved_by_prefix(prefixes=5, groups_per_prefix=9, rows_per_group=4)
        h, p, _, op = run_both(rows, max_bytes=400)
        assert_equal(h, p)
        self.assertGreater(op.stats["sorted_records"], 0)
        self.assertGreater(op.stats["spills"], 0)

    def test_null_keys(self):
        rows = prefix_sorted_rows(
            n_prefixes=5, completions_per_prefix=6, rows_per_group=2, null_keys=True
        )
        h, p, _, _ = run_both(rows, max_bytes=192)
        assert_equal(h, p)

    def test_null_prefix_and_null_completion(self):
        rows = [
            {"p": None, "k": None, "v": 1},
            {"p": None, "k": 1, "v": 2},
            {"p": 1, "k": None, "v": 3},
            {"p": 1, "k": 1, "v": 4},
            {"p": None, "k": 1, "v": 5},  # same prefix as first block -> reject
        ]
        with self.assertRaises(ValueError):
            run_both(rows, max_bytes=128)

    def test_all_null_completions(self):
        rows = [{"p": 0, "k": None, "v": i} for i in range(10)]
        h, p, _, op = run_both(rows, max_bytes=128)
        assert_equal(h, p)
        # one group, it must not be split into several
        self.assertEqual(len(p), 1)

    def test_float_key_normalisation(self):
        rows = [
            {"p": 0, "k": 0.0, "v": 1},
            {"p": 0, "k": -0.0, "v": 2},
            {"p": 0, "k": 1.5, "v": 3},
            {"p": 0, "k": float("nan"), "v": 4},
            {"p": 0, "k": float("nan"), "v": 5},
        ]
        h, p, _, _ = run_both(rows, max_bytes=128)
        assert_equal(h, p)
        self.assertEqual(len(p), 3)  # 0, 1.5, NaN are three groups

    def test_prefix_len_equals_key_len(self):
        rows = [{"p": p, "k": k, "v": p * k} for p in range(5) for k in range(4)]
        h, p, _, op = run_both(rows, prefix_len=2, max_bytes=10_000)
        assert_equal(h, p)
        self.assertEqual(op.stats["scopes"], 20)

    def test_prefix_len_invalid(self):
        from pyagg import PrefixOrderedGroupBy, SpillPolicy, get_aggregator

        with self.assertRaises(ValueError):
            PrefixOrderedGroupBy(
                lambda r: (r["p"],),
                ["p"],
                {"c": get_aggregator("count")},
                prefix_len=0,
            )
        with self.assertRaises(ValueError):
            PrefixOrderedGroupBy(
                lambda r: (r["p"],),
                ["p"],
                {"c": get_aggregator("count")},
                prefix_len=2,
            )

    def test_skewed_prefix(self):
        rows = skewed_prefix_rows(
            hot_groups=120, cold_prefixes=10, cold_groups=3, rows_per_group=2
        )
        h, p, _, op = run_both(rows, max_bytes=600)
        assert_equal(h, p)
        self.assertGreaterEqual(op.stats["max_scope_groups"], 100)


if __name__ == "__main__":
    unittest.main()
