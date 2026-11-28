"""Randomised cross-engine equivalence over many shapes and budgets.

A tiny deterministic fuzzer: for a range of seeds it builds a prefix-sorted
stream with random prefixes, completions, NULL placement, repetitions and batch
boundaries, then asserts the hash and prefix engines agree row for row, both
with and without spilling.
"""

import random
import unittest

from pyagg.generators import batches
from pyagg.testing import DEFAULT_AGGS, assert_equal, run_both


def make_rows(rng: random.Random) -> list:
    n_prefixes = rng.randint(1, 6)
    rows = []
    prefix_values = list(range(n_prefixes))
    if rng.random() < 0.3:
        prefix_values[0] = None
    for p in prefix_values:
        completions = rng.randint(1, 12)
        keys = list(range(completions))
        if rng.random() < 0.4:
            keys[0] = None
        if rng.random() < 0.1:
            keys.append(rng.choice(keys))  # duplicate completion
        rng.shuffle(keys)
        for k in keys:
            for _ in range(rng.randint(1, 4)):
                value = rng.choice(
                    [None, rng.randint(-100, 100), rng.uniform(-5, 5)]
                )
                rows.append({"p": p, "k": k, "v": value})
    return rows


class TestRandomised(unittest.TestCase):
    def test_random_inputs_many_budgets(self):
        for seed in range(25):
            rng = random.Random(seed)
            rows = make_rows(rng)
            for max_bytes in (80, 200, 1_000, 1_000_000):
                for batch_size in (None, 1, 3, 17):
                    with self.subTest(seed=seed, max_bytes=max_bytes, batch=batch_size):
                        h, p, _, _ = run_both(
                            rows,
                            max_bytes=max_bytes,
                            batch_size=batch_size,
                            agg_names=DEFAULT_AGGS,
                        )
                        assert_equal(h, p)

    def test_random_inputs_alternative_value_column(self):
        for seed in range(10):
            rng = random.Random(1000 + seed)
            rows = make_rows(rng)
            for row in rows:
                row["w"] = rng.choice([None, rng.randint(0, 5)])
            for max_bytes in (90, 400):
                h, p, _, _ = run_both(
                    rows,
                    max_bytes=max_bytes,
                    cols=("p", "k"),
                    agg_names=("count", "sum"),
                )
                assert_equal(h, p)

    def test_multi_column_prefix(self):
        rng = random.Random(7)
        rows = []
        for a in range(4):
            for b in range(3):
                for c in range(5):
                    for _ in range(rng.randint(1, 3)):
                        rows.append(
                            {"p": a, "q": b, "k": c, "v": rng.randint(-9, 9)}
                        )
        h, p, _, _ = run_both(
            rows, cols=("p",), prefix_len=1, max_bytes=200
        )
        assert_equal(h, p)
        # prefix on (p, q) with the same stream: still sorted on that prefix
        h, p, _, _ = run_both(
            rows, cols=("p", "q", "k"), prefix_len=2, max_bytes=200
        )
        assert_equal(h, p)


if __name__ == "__main__":
    unittest.main()
