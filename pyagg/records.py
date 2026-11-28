"""Shared record/key semantics for both aggregation strategies.

The two engines must produce identical rows, so every piece of shared
semantics lives here:

* :func:`normalize_key` maps a key tuple to a hashable canonical form.  SQL
  NULL (Python ``None``) is represented by a private sentinel -- *not* by
  ``None`` -- and floats are canonicalised so ``-0.0`` and ``0.0`` (and all
  NaNs) group together.  The sorted-prefix engine uses the same normalisation,
  so "prefix unchanged" means exactly what the hash table would consider equal.
* :func:`sort_key` gives a total order over raw key tuples where NULL sorts
  first.  This is the order the input stream must follow, and the order both
  engines emit.
* :func:`make_row` is the single output-shape constructor.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence, Tuple

class _Sentinel:
    """Module-level singleton that pickles back to the same object."""

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __repr__(self) -> str:
        return f"<{self._name}>"

    def __reduce__(self) -> str:  # look the module global up by name
        return self._name

    def __copy__(self) -> "_Sentinel":
        return self

    def __deepcopy__(self, memo: Any) -> "_Sentinel":
        return self


#: Sentinel for SQL NULL inside normalised keys.  A user value can never be
#: this object, unlike ``None`` or a string a caller might legitimately use.
NULL = _Sentinel("NULL")
#: Sentinel for NaN.  All NaNs collapse to one group, as in a hash table that
#: treats them as equal (SQL does not: ``NaN IS NOT DISTINCT FROM NaN`` is true,
#: and this engine follows the IS-NOT-DISTINCT convention).
NAN = _Sentinel("NAN")


class InputOrderError(ValueError):
    """Raised when the input violates the sorted-prefix contract."""


def normalize_key(key: Sequence[Any]) -> Tuple[Any, ...]:
    """Return a hashable canonical form of *key*.

    ``None`` -> :data:`NULL`; all NaNs -> :data:`NAN`; ``-0.0`` -> ``0.0``.
    The prefix engine and the hash engine share this, so "same prefix" and
    "same group" mean exactly the same thing in both.
    """
    out = []
    for value in key:
        if value is None:
            out.append(NULL)
        elif isinstance(value, float):
            if value != value:  # NaN
                out.append(NAN)
            else:
                out.append(value + 0.0)  # -0.0 -> 0.0
        else:
            out.append(value)
    return tuple(out)


def _type_rank(value: Any) -> int:
    if isinstance(value, (bool, int, float)):
        return 0
    if isinstance(value, str):
        return 1
    if isinstance(value, bytes):
        return 2
    return 3


def stable_value(value: Any) -> Tuple[Any, ...]:
    """Total order over one key value; NULL (raw or sentinel) sorts first.

    Heterogeneous columns would otherwise raise ``TypeError`` in ``sort_key``;
    ranking by type makes the order total and identical in both engines.  A raw
    NaN is mapped to the NaN rank too, so the order stays total even if a
    caller sorts before normalising.
    """
    if value is None or value is NULL:
        return (0, 0, 0)
    if value is NAN or (isinstance(value, float) and value != value):
        return (0, 1, 0)
    rank = _type_rank(value)
    if rank == 3:
        return (1, rank, (type(value).__name__, repr(value)))
    return (1, rank, value)


def sort_key(key: Sequence[Any]) -> Tuple[Any, ...]:
    """Total order over raw or normalised key tuples, NULL first."""
    return tuple(stable_value(v) for v in key)


def make_row(
    key: Sequence[Any],
    key_names: Sequence[str],
    agg_results: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build an output row shared by both engines.

    *key* is a normalised key; sentinels are mapped back to the user-visible
    values (SQL NULL -> ``None``, NaN -> ``float('nan')``) so the output is
    independent of the internal representation.
    """
    display = tuple(denormalize_value(v) for v in key)
    row: Dict[str, Any] = {"key": dict(zip(key_names, display))}
    for name, value in agg_results.items():
        row[name] = value
    return row

def denormalize_value(value: Any) -> Any:
    if value is NULL:
        return None
    if value is NAN:
        return float("nan")
    return value


__all__ = [
    "NULL",
    "NAN",
    "InputOrderError",
    "normalize_key",
    "denormalize_value",
    "stable_value",
    "sort_key",
    "make_row",
]
