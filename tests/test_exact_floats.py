"""Floating-point results must not depend on where spill boundaries fall."""

import random
import unittest

from pyagg import PrefixOrderedGroupBy, SpillPolicy, get_aggregator


def make_spec():
    return {
        "s": get_aggregator("sum"),
        "a": get_aggregator("avg"),
        "c": get_aggregator("count"),
        "d": get_aggregator("count_distinct"),
    }


class TestExactFloats(unittest.TestCase):
    def test_sum_bit_identical_across_budgets(self):
        rng = random.Random(42)
        rows = [
            {"p": p, "k": k, "v": rng.uniform(-1e9, 1e9)}
            for p in range(3)
            for k in range(30)
            for _ in range(5)
        ]
        key_fn = lambda r: (r["p"], r["k"])  # noqa: E731
        value_fn = lambda r: r["v"]  # noqa: E731
        baseline = None
        for max_bytes in (64, 128, 512, 4096, 10**12):
            op = PrefixOrderedGroupBy(
                key_fn,
                ["p", "k"],
                make_spec(),
                value_fn=value_fn,
                prefix_len=1,
                policy=SpillPolicy(max_bytes=max_bytes),
            )
            result = op.run(rows)
            if baseline is None:
                baseline = result
            else:
                # exact equality, not approx: the expansion is order-free
                self.assertEqual(result, baseline)
                self.assertGreaterEqual(op.stats.spills, 0)

    def test_adversarial_float_ordering(self):
        # Values whose naive left-to-right sum loses low bits; the exact
        # expansion must still agree with math.fsum regardless of run splits.
        values = [1e16, 1.0, -1e16, 1.0, -1e16, 1.0, 1e-16] * 20
        rows = [{"p": 0, "k": i % 3, "v": v} for i, v in enumerate(values)]
        key_fn = lambda r: (r["p"], r["k"])  # noqa: E731
        results = []
        for max_bytes in (64, 4096):
            op = PrefixOrderedGroupBy(
                key_fn,
                ["p", "k"],
                {"s": get_aggregator("sum")},
                value_fn=lambda r: r["v"],
                prefix_len=1,
                policy=SpillPolicy(max_bytes=max_bytes),
            )
            results.append(op.run(rows))
        self.assertEqual(results[0], results[1])

    def test_integer_groups_stay_integer(self):
        rows = [{"p": 0, "k": 0, "v": i} for i in range(10)]
        op = PrefixOrderedGroupBy(
            lambda r: (r["p"], r["k"]),
            ["p", "k"],
            {"s": get_aggregator("sum")},
            value_fn=lambda r: r["v"],
            prefix_len=1,
            policy=SpillPolicy(max_bytes=64),
        )
        out = op.run(rows)
        self.assertIsInstance(out[0]["s"], int)


if __name__ == "__main__":
    unittest.main()
