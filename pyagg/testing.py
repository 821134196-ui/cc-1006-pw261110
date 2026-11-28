"""Helpers shared by the tests: run both engines, compare, and audit spills."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Sequence

from pyagg import HashGroupBy, PrefixOrderedGroupBy, SpillPolicy
from pyagg.aggs import Agg

Row = Dict[str, Any]


def key_fn(row: Row, cols: Sequence[str] = ("p", "k")) -> tuple:
    return tuple(row[c] for c in cols)


def value_fn(row: Row) -> Any:
    return row["v"]


def aggs(spec: Sequence[str]) -> Dict[str, Agg]:
    from pyagg import get_aggregator

    return {name: get_aggregator(name) for name in spec}


DEFAULT_AGGS = ("sum", "count", "min", "max", "avg", "count_distinct")


def run_both(
    rows: Iterable[Row],
    *,
    prefix_len: int = 1,
    max_bytes: int = 256,
    cols: Sequence[str] = ("p", "k"),
    agg_names: Sequence[str] = DEFAULT_AGGS,
    batch_size: int | None = None,
) -> tuple[List[Row], List[Row], HashGroupBy, PrefixOrderedGroupBy]:
    """Run the hash and prefix engines over the same rows.

    ``batch_size`` feeds the prefix engine through ``run_batches`` so group
    state must survive batch boundaries; the hash engine sees the plain stream
    (it is batch-agnostic).
    """
    rows = list(rows)
    kf = lambda r: key_fn(r, cols)  # noqa: E731
    h = HashGroupBy(kf, list(cols), aggs(agg_names), value_fn=value_fn)
    p = PrefixOrderedGroupBy(
        kf,
        list(cols),
        aggs(agg_names),
        value_fn=value_fn,
        prefix_len=prefix_len,
        policy=SpillPolicy(max_bytes=max_bytes),
    )
    hash_rows = h.run(rows)
    if batch_size is None:
        prefix_rows = p.run(rows)
    else:
        from pyagg.generators import batches

        prefix_rows = p.run_batches(batches(rows, batch_size))
    return hash_rows, prefix_rows, h, p


def assert_equal(hash_rows: List[Row], prefix_rows: List[Row]) -> None:
    assert len(hash_rows) == len(prefix_rows), (
        f"row count differs: hash={len(hash_rows)} prefix={len(prefix_rows)}"
    )
    for i, (a, b) in enumerate(zip(hash_rows, prefix_rows)):
        if a == b:
            continue
        if _nan_equal(a, b):
            continue
        raise AssertionError(f"row {i} differs:\n  hash:   {a!r}\n  prefix: {b!r}")
    # also assert the order is identical, not merely the set
    for a, b in zip(hash_rows, prefix_rows):
        assert list(a["key"]) == list(b["key"]), (a, b)


def _nan_equal(a: Any, b: Any) -> bool:
    """Structural equality treating NaN as equal to NaN."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_nan_equal(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    return a == b


def scope_of(row: Row, prefix_len: int = 1) -> tuple:
    return tuple(list(row["key"].values())[:prefix_len])


__all__ = [
    "key_fn",
    "value_fn",
    "aggs",
    "run_both",
    "assert_equal",
    "scope_of",
    "DEFAULT_AGGS",
]
