"""The sorted-prefix contract: what must hold, and how violations surface."""

import unittest

from pyagg import InputOrderError, PrefixOrderedGroupBy, SpillPolicy, get_aggregator
from pyagg.prefix_groupby import prefix_sorted_input_error_hint


def make_op(prefix_len=1):
    return PrefixOrderedGroupBy(
        lambda r: (r["p"], r["k"]),
        ["p", "k"],
        {"c": get_aggregator("count")},
        prefix_len=prefix_len,
        policy=SpillPolicy(max_bytes=10_000),
    )


def countable(rows):
    return [{"p": r["p"], "k": r["k"], "v": 1} for r in rows]


class TestContract(unittest.TestCase):
    def test_unordered_prefix_raises(self):
        op = make_op()
        rows = [{"p": 1, "k": 0}, {"p": 0, "k": 0}]
        with self.assertRaises(InputOrderError) as ctx:
            op.run(rows)
        self.assertIn("not sorted", str(ctx.exception))
        self.assertIn("hash aggregation", prefix_sorted_input_error_hint(ctx.exception))

    def test_interleaved_prefix_raises(self):
        op = make_op()
        rows = [
            {"p": 0, "k": 0},
            {"p": 1, "k": 0},
            {"p": 0, "k": 1},  # prefix 0 reappears after prefix 1
        ]
        with self.assertRaises(InputOrderError):
            op.run(rows)

    def test_unsorted_full_key_inside_prefix_is_allowed(self):
        op = make_op()
        rows = countable(
            [
                {"p": 0, "k": 5},
                {"p": 0, "k": 1},  # full key goes backwards, prefix does not
                {"p": 0, "k": 3},
            ]
        )
        out = op.run(rows)
        self.assertEqual([r["key"]["k"] for r in out], [1, 3, 5])
        # every group is one row
        self.assertTrue(all(r["c"] == 1 for r in out))

    def test_repeated_full_key_within_prefix_aggregates(self):
        op = make_op()
        rows = countable([{"p": 0, "k": 1}, {"p": 0, "k": 1}, {"p": 0, "k": 2}])
        out = op.run(rows)
        self.assertEqual(out[0], {"key": {"p": 0, "k": 1}, "c": 2})

    def test_null_prefix_sorts_first(self):
        op = make_op()
        rows = countable([{"p": None, "k": 0}, {"p": 1, "k": 0}, {"p": 2, "k": 0}])
        out = op.run(rows)
        self.assertEqual([r["key"]["p"] for r in out], [None, 1, 2])

    def test_null_before_values_in_completion(self):
        op = make_op()
        rows = countable([{"p": 0, "k": None}, {"p": 0, "k": 0}])
        out = op.run(rows)
        self.assertEqual([r["key"]["k"] for r in out], [None, 0])

    def test_error_releases_open_scope(self):
        op = make_op()
        rows = [{"p": 0, "k": 0}, {"p": 1, "k": 0}, {"p": 0, "k": 0}]
        with self.assertRaises(InputOrderError):
            op.run(rows)
        self.assertIsNone(op._table)
        self.assertIsNone(op._store)


class TestStats(unittest.TestCase):
    def test_scope_counts_and_group_counts(self):
        op = make_op()
        rows = countable(
            [{"p": 0, "k": 0}, {"p": 0, "k": 1}, {"p": 1, "k": 0}]
        )
        op.run(rows)
        self.assertEqual(op.stats.scopes, 2)
        self.assertEqual(op.stats.groups, 3)
        self.assertEqual(op.stats.max_scope_groups, 2)

    def test_stats_dict_matches_attributes(self):
        op = make_op()
        op.run(countable([{"p": 0, "k": 0}]))
        d = op.stats.as_dict()
        for key, value in d.items():
            if key in ("engine", "max_scope_groups", "max_scope_keys"):
                continue
            self.assertEqual(value, getattr(op.stats, key))


if __name__ == "__main__":
    unittest.main()
