"""Deterministic input generators for tests and the cost demo.

* :func:`prefix_sorted_rows` produces rows sorted on the first ``prefix_len``
  key columns, as the ordered operator requires.
* :func:`ungrouped_prefix_rows` produces the pathological shape: every row has
  the *same* prefix and a distinct completion, so a single scope holds the
  entire input.
* :func:`interleaved_by_prefix` builds a prefix-sorted stream whose rows for
  one full group are deliberately split across batch boundaries.
* :func:`skewed_prefix_rows` makes one prefix contain most of the rows, the
  classic large-group skew.

Everything is seeded; there is no dependence on ``random`` module state.
"""

from __future__ import annotations

import random
from typing import Any, Dict, Iterable, Iterator, List, Sequence

Row = Dict[str, Any]


def prefix_sorted_rows(
    n_prefixes: int = 8,
    completions_per_prefix: int = 32,
    rows_per_group: int = 3,
    *,
    null_keys: bool = False,
    seed: int = 0,
) -> List[Row]:
    """Rows involving only small prefixes, sorted on ``(p, k)``."""
    rng = random.Random(seed)
    prefixes = list(range(n_prefixes))
    if null_keys:
        prefixes[0] = None  # SQL NULL sorts first, so the order still holds
    rows: List[Row] = []
    for p in prefixes:
        keys: List[Any] = list(range(completions_per_prefix))
        if null_keys and p is not None:
            keys[0] = None
        for i, k in enumerate(keys):
            for _ in range(rows_per_group):
                rows.append(
                    {
                        "p": p,
                        "k": k,
                        "v": rng.randint(-50, 50),
                        "tag": chr(ord("a") + (i % 5)),
                    }
                )
    return rows


def ungrouped_prefix_rows(
    n_prefixes: int = 1,
    distinct_per_prefix: int = 5_000,
    rows_per_group: int = 1,
    *,
    seed: int = 1,
) -> List[Row]:
    """One (or a few) prefixes, each with a huge number of full-key groups."""
    rng = random.Random(seed)
    rows: List[Row] = []
    for p in range(n_prefixes):
        for k in range(distinct_per_prefix):
            for _ in range(rows_per_group):
                rows.append({"p": p, "k": k, "v": rng.randint(0, 1000)})
    return rows


def skewed_prefix_rows(
    hot_prefix: int = 0,
    cold_prefixes: int = 20,
    hot_groups: int = 4_000,
    cold_groups: int = 4,
    rows_per_group: int = 2,
    *,
    seed: int = 2,
) -> List[Row]:
    """One prefix with many groups and many rows; the rest are tiny."""
    rng = random.Random(seed)
    rows: List[Row] = []
    # Sort order: prefix 0 first (it is the smallest), then 1..cold_prefixes.
    for k in range(hot_groups):
        for _ in range(rows_per_group * 8):  # hot rows, heavily repeated
            rows.append({"p": hot_prefix, "k": k, "v": rng.randint(0, 10)})
    for p in range(1, cold_prefixes + 1):
        for k in range(cold_groups):
            for _ in range(rows_per_group):
                rows.append({"p": p, "k": k, "v": rng.randint(0, 10)})
    return rows


def interleaved_by_prefix(
    prefixes: int,
    groups_per_prefix: int,
    rows_per_group: int,
    *,
    seed: int = 3,
) -> List[Row]:
    """Prefix-sorted stream where each group's rows are spread far apart.

    Rows are ordered by prefix and then round-robin across the full keys, so a
    given full key recurs every ``groups_per_prefix`` rows.  Any batch boundary
    therefore cuts through most groups.
    """
    rng = random.Random(seed)
    rows: List[Row] = []
    for p in range(prefixes):
        # deterministic pseudo-shuffle of completions inside the prefix
        keys = list(range(groups_per_prefix))
        rng.shuffle(keys)
        for r in range(rows_per_group):
            for k in keys:
                rows.append({"p": p, "k": k, "v": rng.randint(-20, 20)})
    return rows


def batches(rows: Sequence[Row], size: int) -> Iterator[List[Row]]:
    """Slice *rows* into consecutive batches of at most *size* rows."""
    for start in range(0, len(rows), size):
        yield list(rows[start : start + size])


__all__ = [
    "prefix_sorted_rows",
    "ungrouped_prefix_rows",
    "skewed_prefix_rows",
    "interleaved_by_prefix",
    "batches",
]
