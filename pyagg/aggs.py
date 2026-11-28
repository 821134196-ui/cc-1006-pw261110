"""Small, picklable aggregate implementations shared by both engines.

Each aggregator is an :class:`Agg` with five operations:

* ``init()``  -- a fresh accumulator,
* ``step(acc, value)`` -- fold one input value in,
* ``final(acc)`` -- turn the accumulator into the output value,
* ``merge(acc, other)`` -- fold another accumulator of the same kind into acc,
* ``estimate(acc)`` -- approximate on-heap bytes, used for spill decisions.

``merge`` is what lets the sorted-prefix operator combine spilled partial
aggregates with the ones still in memory.  The hash engine never needs it but
uses the same objects so the two strategies cannot drift.

Why ``sum``/``avg`` keep an exact expansion
--------------------------------------------
Floating-point addition is not associative, so a hash engine that adds values
in arrival order and an ordered engine that adds whole spilled runs would
disagree in the last bits.  Both engines therefore accumulate floats in an
exact Shewchuk expansion (a short list of non-overlapping partials, the same
representation :func:`math.fsum` builds) and round once in ``final``.  The
exact sum is independent of how the input is partitioned across runs, so the
result is bit-identical no matter where spill boundaries fall.  Integer inputs
are accumulated exactly as Python ints and stay ints, as long as the group has
no float.

The expansion's length is bounded by the exponent range of the inputs (a
handful of partials in practice), so unlike "remember every value" it does not
make accumulator memory grow with the group's row count.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional

from .records import NAN, NULL
from .spill import normalized_bytes

Acc = Any


def _canonical(value: Any) -> Any:
    """Canonical hashable form for distinct counters (NaN/±0/NULL collapse)."""
    if value is None:
        return NULL
    if isinstance(value, float):
        if value != value:
            return NAN
        return value + 0.0
    return value


def _add_partial(partials: List[float], x: float) -> None:
    """Add *x* to an exact expansion, keeping it non-overlapping (Shewchuk)."""
    i = 0
    for y in partials:
        if abs(x) < abs(y):
            x, y = y, x
        hi = x + y
        lo = y - (hi - x)
        if lo:
            partials[i] = lo
            i += 1
        x = hi
    partials[i:] = [x]


class Agg:
    """Base aggregate.  Subclasses implement the hooks.

    ``step`` and ``merge`` return the number of bytes they added to the
    accumulator (a cheap delta, so the operator can keep an accurate spill
    estimate without walking large sets every row).
    """

    name = "agg"

    def init(self) -> Acc:  # pragma: no cover - interface
        raise NotImplementedError

    def step(self, acc: Acc, value: Any) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def final(self, acc: Acc) -> Any:  # pragma: no cover - interface
        raise NotImplementedError

    def merge(self, acc: Acc, other: Acc) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def estimate(self, acc: Acc) -> int:
        """Approximate on-heap bytes of *acc*."""
        return normalized_bytes(acc)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}()"


class CountStar(Agg):
    """``count(*)`` -- counts every row, including rows whose value is NULL."""

    name = "count"

    def init(self) -> list:
        return [0]

    def step(self, acc: list, value: Any) -> int:
        acc[0] += 1
        return 0

    def final(self, acc: list) -> int:
        return acc[0]

    def merge(self, acc: list, other: list) -> int:
        acc[0] += other[0]
        return 0

    def estimate(self, acc: list) -> int:
        return 36


class CountState(Agg):
    """Count of non-NULL values (``count(expr)``)."""

    name = "count_values"

    def init(self) -> list:
        return [0]

    def step(self, acc: list, value: Any) -> int:
        if value is not None:
            acc[0] += 1
        return 0

    def final(self, acc: list) -> int:
        return acc[0]

    def merge(self, acc: list, other: list) -> int:
        acc[0] += other[0]
        return 0

    def estimate(self, acc: list) -> int:
        return 36


class Sum(Agg):
    """Exact sum; NULL when no non-NULL value was seen.

    Integer-only groups produce an exact ``int``.  If any float is present the
    float part is kept in an exact expansion and rounded once in ``final``, so
    the result does not depend on where spill boundaries fall.
    """

    name = "sum"

    def init(self) -> list:
        # [int_total, float expansion, saw_float, saw_any]
        return [0, [], False, False]

    def step(self, acc: list, value: Any) -> int:
        if value is None:
            return 0
        acc[3] = True
        if isinstance(value, float):
            acc[2] = True
            before = len(acc[1])
            _add_partial(acc[1], value)
            return 8 * (len(acc[1]) - before) or 8
        acc[0] += value
        return 8

    def final(self, acc: list) -> Any:
        int_total, partials, saw_float, saw_any = acc
        if not saw_any:
            return None
        if not saw_float:
            return int_total
        return math.fsum(partials) + int_total

    def merge(self, acc: list, other: list) -> int:
        acc[0] += other[0]
        before = len(acc[1])
        for partial in other[1]:
            _add_partial(acc[1], partial)
        acc[2] = acc[2] or other[2]
        acc[3] = acc[3] or other[3]
        return 8 * (len(acc[1]) - before)

    def estimate(self, acc: list) -> int:
        return 120 + 8 * len(acc[1])


class _MinMax(Agg):
    """Shared min/max implementation; ``_pick`` selects the winner."""

    name = "minmax"

    def init(self) -> list:
        return [None, False]

    def _pick(self, acc: list, value: Any) -> bool:
        raise NotImplementedError

    def step(self, acc: list, value: Any) -> int:
        if value is None:
            return 0
        if not acc[1] or self._pick(acc, value):
            acc[0] = value
            acc[1] = True
            return 8
        return 0

    def final(self, acc: list) -> Any:
        return acc[0] if acc[1] else None

    def merge(self, acc: list, other: list) -> int:
        if other[1] and (not acc[1] or self._pick(acc, other[0])):
            acc[0] = other[0]
            acc[1] = True
            return 8
        return 0

    def estimate(self, acc: list) -> int:
        return 56 + (normalized_bytes(acc[0]) if acc[1] else 0)


class Min(_MinMax):
    name = "min"

    def _pick(self, acc: list, value: Any) -> bool:
        return value < acc[0]


class Max(_MinMax):
    name = "max"

    def _pick(self, acc: list, value: Any) -> bool:
        return value > acc[0]


class Avg(Agg):
    """Exact average; NULL when no non-NULL value was seen.

    Uses the same expansion as :class:`Sum`, so the result is independent of
    spill boundaries.
    """

    name = "avg"

    def init(self) -> list:
        # [int_total, float expansion, saw_float, count]
        return [0, [], False, 0]

    def step(self, acc: list, value: Any) -> int:
        if value is None:
            return 0
        acc[3] += 1
        if isinstance(value, float):
            acc[2] = True
            before = len(acc[1])
            _add_partial(acc[1], value)
            return 8 * (len(acc[1]) - before) or 8
        acc[0] += value
        return 8

    def final(self, acc: list) -> Optional[float]:
        int_total, partials, saw_float, count = acc
        if count == 0:
            return None
        total = math.fsum(partials) + int_total if saw_float else int_total
        return total / count

    def merge(self, acc: list, other: list) -> int:
        acc[0] += other[0]
        before = len(acc[1])
        for partial in other[1]:
            _add_partial(acc[1], partial)
        acc[2] = acc[2] or other[2]
        acc[3] += other[3]
        return 8 * (len(acc[1]) - before)

    def estimate(self, acc: list) -> int:
        return 120 + 8 * len(acc[1])


class CountDistinct(Agg):
    """Exact ``count(distinct value)``; NULL counts as one distinct value."""

    name = "count_distinct"

    def init(self) -> list:
        return [set(), 64]  # [values, estimated bytes]

    def step(self, acc: list, value: Any) -> int:
        canonical = _canonical(value)
        values = acc[0]
        if canonical not in values:
            values.add(canonical)
            delta = 16 + normalized_bytes(canonical)
            acc[1] += delta
            return delta
        return 0

    def final(self, acc: list) -> int:
        return len(acc[0])

    def merge(self, acc: list, other: list) -> int:
        delta = 0
        for value in other[0]:
            if value not in acc[0]:
                acc[0].add(value)
                delta += 16 + normalized_bytes(value)
        acc[1] += delta
        return delta

    def estimate(self, acc: list) -> int:
        return acc[1]


AGGREGATORS: Dict[str, Callable[[], Agg]] = {
    "count": CountStar,          # count(*) by default
    "count_values": CountState,
    "sum": Sum,
    "min": Min,
    "max": Max,
    "avg": Avg,
    "count_distinct": CountDistinct,
}


def get_aggregator(name: str) -> Agg:
    try:
        return AGGREGATORS[name]()
    except KeyError:
        raise KeyError(
            f"unknown aggregator {name!r}; choose from {sorted(AGGREGATORS)}"
        ) from None


__all__ = [
    "Agg",
    "CountStar",
    "CountState",
    "Sum",
    "Min",
    "Max",
    "Avg",
    "CountDistinct",
    "AGGREGATORS",
    "get_aggregator",
]
