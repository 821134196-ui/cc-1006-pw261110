"""Failure modes and vectorised hash cost model.

The operator above is deliberately readable rather than fast.  To compare the
two strategies on time and work rather than on wall-clock microbenchmarks, the
demo also includes a vectorised cost model that counts the operations each
strategy performs:

* hash: ``rows`` probe/insert operations plus one global ``groups log groups``
  sort of the result;
* prefix: ``rows`` probe/insert operations, plus a spill/read pair for every
  distinct key in every prefix whose scope exceeded the budget, plus a
  scope-local sort of every spilled scope's output.

The model deliberately charges the prefix strategy for the full merge
(``fingerprint``) of each spilled record even though a real engine could
compare the actual key, because the point is to show *when the ordered
strategy is more expensive*, and the merge is the unavoidable part.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from .records import normalize_key


@dataclass(frozen=True)
class Cost:
    probe_ops: int          # row-level hash probe / accumulate
    merge_ops: int          # records read back from disk
    sort_ops: int           # records compared log n for the final sort
    spill_ops: int          # records written to disk
    peak_memory_records: int

    def total(self) -> int:
        return self.probe_ops + self.merge_ops + self.sort_ops + self.spill_ops

    def as_dict(self) -> Dict[str, int]:
        return {
            "probe_ops": self.probe_ops,
            "spill_ops": self.spill_ops,
            "merge_ops": self.merge_ops,
            "sort_ops": self.sort_ops,
            "total": self.total(),
            "peak_memory_records": self.peak_memory_records,
        }

    def __sub__(self, other: "Cost") -> "Cost":  # pragma: no cover - demo aid
        return Cost(
            self.probe_ops - other.probe_ops,
            self.merge_ops - other.merge_ops,
            self.sort_ops - other.sort_ops,
            self.spill_ops - other.spill_ops,
            self.peak_memory_records - other.peak_memory_records,
        )


def _log2_ceil(n: int) -> int:
    if n <= 1:
        return 0
    return max(0, (n - 1).bit_length())


def _scopes(keys: Sequence[Tuple[Any, ...]], prefix_len: int) -> List[List[Tuple[Any, ...]]]:
    """Split *keys* (already prefix-sorted) into per-prefix lists, deduped."""
    scopes: List[List[Tuple[Any, ...]]] = []
    current: List[Tuple[Any, ...]] = []
    current_prefix: Any = _MISSING
    seen: set = set()
    for raw in keys:
        nkey = normalize_key(raw)
        prefix = nkey[:prefix_len]
        if prefix != current_prefix:
            if current:
                scopes.append(current)
            current = []
            seen = set()
            current_prefix = prefix
        if nkey not in seen:
            seen.add(nkey)
            current.append(nkey)
    if current:
        scopes.append(current)
    return scopes


_MISSING = object()


def hash_cost(keys: Sequence[Tuple[Any, ...]]) -> Cost:
    groups = len({normalize_key(k) for k in keys})
    return Cost(
        probe_ops=len(keys),
        merge_ops=0,
        sort_ops=groups * _log2_ceil(groups),
        spill_ops=0,
        peak_memory_records=groups,
    )


def prefix_cost(
    keys: Sequence[Tuple[Any, ...]],
    prefix_len: int,
    max_records: int,
) -> Cost:
    """Cost model for the sorted-prefix strategy.

    ``max_records`` is the spill budget expressed in *records* (one group per
    record in the scope table).  A scope spills whenever its distinct-key
    count exceeds the budget.
    """
    if max_records < 1:
        raise ValueError("max_records must be >= 1")
    probe_ops = len(keys)
    spill_ops = merge_ops = sort_ops = 0
    peak = 0
    for scope in _scopes(keys, prefix_len):
        n = len(scope)
        if n <= max_records:
            peak = max(peak, n)
            # No spill: output rows still need a full-key sort unless the
            # scope happened to arrive ordered on the full key.  Charge the
            # sort because that is the general case.
            sort_ops += n * _log2_ceil(n)
            continue
        # Every record is written once and read back once.
        spill_ops += n
        merge_ops += n
        sort_ops += n * _log2_ceil(n)
        peak = max(peak, max_records)
    return Cost(
        probe_ops=probe_ops,
        merge_ops=merge_ops,
        sort_ops=sort_ops,
        spill_ops=spill_ops,
        peak_memory_records=peak,
    )


def compare(
    keys: Sequence[Tuple[Any, ...]],
    prefix_len: int,
    max_records: int,
) -> Dict[str, Any]:
    h = hash_cost(keys)
    p = prefix_cost(keys, prefix_len, max_records)
    return {
        "rows": len(keys),
        "distinct_groups": len({normalize_key(k) for k in keys}),
        "hash": h.as_dict(),
        "prefix": p.as_dict(),
        "prefix_minus_hash_total": p.total() - h.total(),
        "ordered_is_cheaper": p.total() < h.total(),
    }


__all__ = [
    "Cost",
    "hash_cost",
    "prefix_cost",
    "compare",
]
