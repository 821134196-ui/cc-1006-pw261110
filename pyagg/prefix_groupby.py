"""Sorted-prefix aggregation.

The operator is given a stream sorted on a *prefix* of the grouping key (for
example ``ORDER BY dt, region`` while the full key is ``(dt, region, user_id)``).
Within a prefix the remaining columns arrive in arbitrary order, and they are
exactly what makes groups numerous.

The contract is exploited like this:

1. ``prefix = key[:prefix_len]``.  Prefix values are non-decreasing, so every
   prefix occupies one contiguous *scope*.
2. Inside a scope rows are hashed on the **full** key.  The table is small
   whenever a prefix has few distinct completions -- the case the strategy is
   built for.
3. If adding a new key would push the scope table past ``SpillPolicy.max_bytes``
   the table is written to a :class:`~pyagg.spill.DiskTable` and its
   accumulators are freed.  Later rows of the same prefix keep spilling into
   further runs.
4. When the prefix changes, all runs for the old scope are merged, emitted and
   unlinked *before* the first row of the next scope is absorbed.  Memory,
   file descriptors and disk usage are therefore bounded by one prefix rather
   than by the whole input.

A group is allowed to span input batches: within a scope the same full key may
reappear in any later batch and simply folds into the same accumulator.  Only
the *prefix* has to be contiguous; full keys do not.

Output rows are ordered by the full key, matching the hash engine, so the two
can be compared row for row.  If the full key happens to also be ordered inside
a scope, the local sort is skipped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .aggs import Agg
from .records import InputOrderError, make_row, normalize_key, sort_key
from .spill import InMemoryTable, SpillStore, normalized_bytes

Key = Tuple[Any, ...]
Rows = List[Dict[str, Any]]


@dataclass(frozen=True)
class SpillPolicy:
    """Spill thresholds for a prefix scope."""

    #: Estimated bytes an in-memory scope may hold before it is spilled.
    max_bytes: int = 1 << 20
    #: Hard cap on spilled runs held for one prefix.  Exceeding it raises
    #: :class:`MemoryError`: the prefix is too large for this strategy.
    max_runs: int = 1024

    def __post_init__(self) -> None:
        if self.max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if self.max_runs <= 0:
            raise ValueError("max_runs must be positive")


@dataclass
class PrefixStats:
    """Observability counters for tests and cost comparisons."""

    rows: int = 0
    groups: int = 0
    scopes: int = 0
    spilled_scopes: int = 0
    spills: int = 0
    spill_bytes: int = 0
    spill_records: int = 0
    merged_records: int = 0
    sorted_records: int = 0
    peak_scope_bytes: int = 0
    peak_scope_keys: int = 0
    open_runs_at_exit: int = 0
    scope_sizes: List[int] = field(default_factory=list)

    @property
    def max_scope_groups(self) -> int:
        """Largest number of distinct full keys seen in one prefix."""
        return max(self.scope_sizes) if self.scope_sizes else 0

    @property
    def max_scope_keys(self) -> int:
        """Largest number of keys *held in memory* at once in any scope."""
        return self.peak_scope_keys

    def __getitem__(self, name: str) -> Any:
        """Allow ``stats["spills"]`` as shorthand for ``stats.spills``."""
        try:
            return getattr(self, name)
        except AttributeError:
            raise KeyError(name) from None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "engine": "prefix",
            "rows": self.rows,
            "groups": self.groups,
            "scopes": self.scopes,
            "spilled_scopes": self.spilled_scopes,
            "spills": self.spills,
            "spill_bytes": self.spill_bytes,
            "spill_records": self.spill_records,
            "merged_records": self.merged_records,
            "sorted_records": self.sorted_records,
            "peak_scope_bytes": self.peak_scope_bytes,
            "peak_scope_keys": self.peak_scope_keys,
            "max_scope_groups": self.max_scope_groups,
            "open_runs_at_exit": self.open_runs_at_exit,
        }


class PrefixOrderedGroupBy:
    """Aggregate a prefix-sorted stream without a global hash table.

    ``key_fn`` returns the complete grouping key and ``key_names`` names it.
    ``prefix_len`` is how many leading key columns the input is sorted on
    (``1 <= prefix_len <= len(key_names)``); ``prefix_len == len(key_names)``
    degenerates to classic sort-based aggregation.

    ``policy.max_bytes`` is the point where a single prefix's in-memory table
    spills.  Note the spill decision is made when a *new* key is inserted, so
    a single accumulator larger than the budget (for example a huge
    ``count_distinct`` set under one key) is the irreducible unit and is not
    split.
    """

    name = "prefix"

    def __init__(
        self,
        key_fn: Callable[[Dict[str, Any]], Key],
        key_names: Sequence[str],
        aggs: Dict[str, Agg],
        value_fn: Callable[[Dict[str, Any]], Any] | None = None,
        prefix_len: int = 1,
        policy: SpillPolicy | None = None,
    ) -> None:
        if not 1 <= prefix_len <= len(key_names):
            raise ValueError(
                f"prefix_len must be in [1, {len(key_names)}], got {prefix_len}"
            )
        self.key_fn = key_fn
        self.key_names = list(key_names)
        self.aggs = aggs
        self.value_fn = value_fn
        self.prefix_len = prefix_len
        self.policy = policy or SpillPolicy()
        self.stats = PrefixStats()

        self._table: Optional[InMemoryTable] = None
        self._store: Optional[SpillStore] = None
        self._scope_prefix: Optional[Key] = None
        self._scope_in_order = True
        self._last_order: Optional[Tuple[Any, ...]] = None
        self._last_prefix_order: Optional[Tuple[Any, ...]] = None

    # ---------------------------------------------------------------- scopes
    def _open_scope(self, nkey: Key) -> None:
        prefix = nkey[: self.prefix_len]
        order = sort_key(prefix)
        if self._last_prefix_order is not None and order < self._last_prefix_order:
            raise InputOrderError(
                "input is not sorted on the declared prefix "
                f"{self.key_names[: self.prefix_len]}: prefix {prefix!r} "
                f"follows a larger prefix. Re-sort the input or use the hash "
                "aggregation strategy."
            )
        self._last_prefix_order = order

        self._table = InMemoryTable(self.key_names)
        self._store = SpillStore()
        self._scope_prefix = prefix
        self._scope_in_order = True
        self._last_order = None
        self.stats.scopes += 1

    def _release_scope(self) -> None:
        """Drop all per-prefix state.  Spill files are unlinked first."""
        if self._store is not None:
            self._store.close()
        self._table = None
        self._store = None
        self._scope_prefix = None
        self._scope_in_order = True
        self._last_order = None

    # ----------------------------------------------------------------- spill
    def _ensure_capacity(self, extra: int) -> None:
        table, store = self._table, self._store
        assert table is not None and store is not None
        if table.bytes + extra <= self.policy.max_bytes:
            return
        if len(table) == 0:
            # One record bigger than the whole budget: keeping it beats
            # spilling an empty table and looping forever.
            return
        if len(store.runs) >= self.policy.max_runs:
            raise MemoryError(
                f"prefix {self._scope_prefix!r} exceeded max_runs="
                f"{self.policy.max_runs} spilled runs; the prefix is too large "
                "for the ordered strategy -- use a longer prefix or the hash "
                "aggregation path"
            )
        self.stats.peak_scope_bytes = max(self.stats.peak_scope_bytes, table.bytes)
        self.stats.peak_scope_keys = max(self.stats.peak_scope_keys, len(table))
        records = len(table)
        run = store.spill(table)
        self.stats.spills += 1
        self.stats.spill_bytes += run.nbytes
        self.stats.spill_records += records

    # --------------------------------------------------------------- absorb
    def _new_accs(self) -> Tuple[Dict[str, Any], int]:
        """Fresh accumulators and their estimated initial size."""
        accs = {name: agg.init() for name, agg in self.aggs.items()}
        size = sum(agg.estimate(accs[name]) for name, agg in self.aggs.items())
        return accs, size

    def _absorb(self, nkey: Key, value: Any) -> None:
        table = self._table
        assert table is not None
        acc = table.accs.get(nkey)
        if acc is None:
            accs, size = self._new_accs()
            self._ensure_capacity(normalized_bytes(nkey) + size)
            table.create(nkey, accs, size)
            acc = accs
        growth = 0
        for name, agg in self.aggs.items():
            growth += agg.step(acc[name], value)
        if growth:
            table.add_bytes(growth)

    def _merge_accs(self, acc: Dict[str, Any], other: Dict[str, Any]) -> int:
        growth = 0
        for name, agg in self.aggs.items():
            growth += agg.merge(acc[name], other[name])
        return growth

    # ------------------------------------------------------------- finalise
    def _finalize_scope(self) -> Rows:
        """Merge, finalise, emit and release the current prefix scope."""
        table, store = self._table, self._store
        assert table is not None and store is not None
        self.stats.peak_scope_bytes = max(self.stats.peak_scope_bytes, table.bytes)
        self.stats.peak_scope_keys = max(self.stats.peak_scope_keys, len(table))

        if not store.runs:
            items = list(table.accs.items())
            in_order = self._scope_in_order
        else:
            merged: Dict[Key, Dict[str, Any]] = {}
            merged_records = 0
            for raw_key, acc in store.iter_spilled():
                merged_records += 1
                existing = merged.get(raw_key)
                if existing is None:
                    merged[raw_key] = acc
                else:
                    self._merge_accs(existing, acc)
            for raw_key, acc in table.accs.items():
                existing = merged.get(raw_key)
                if existing is None:
                    merged[raw_key] = acc
                else:
                    self._merge_accs(existing, acc)
            items = list(merged.items())
            in_order = False
            self.stats.spilled_scopes += 1
            self.stats.merged_records += merged_records

        self.stats.scope_sizes.append(len(items))
        self.stats.groups += len(items)
        keyed = [
            (raw_key, {n: self.aggs[n].final(acc[n]) for n in self.aggs})
            for raw_key, acc in items
        ]
        if not in_order:
            keyed.sort(key=lambda item: sort_key(item[0]))
            self.stats.sorted_records += len(keyed)

        self._release_scope()
        return [make_row(k, self.key_names, r) for k, r in keyed]

    # ------------------------------------------------------------------- run
    def feed(self, rows: Iterable[Dict[str, Any]]) -> Iterator[Rows]:
        """Consume *rows*, yielding result blocks for completed prefixes.

        The currently open prefix is **not** flushed: state persists on the
        instance across ``feed`` calls, which is what lets a group span batch
        boundaries.  Call :meth:`finish` when the input is exhausted.

        If the input violates the prefix contract (or a spill guard trips) the
        open scope is released, spill files included, before the exception
        propagates -- a failed operator must not leak disk state.
        """
        try:
            for row in rows:
                self.stats.rows += 1
                raw_key = self.key_fn(row)
                nkey = normalize_key(raw_key)
                prefix = nkey[: self.prefix_len]

                if self._table is None:
                    self._open_scope(nkey)
                elif prefix != self._scope_prefix:
                    yield self._finalize_scope()
                    self._open_scope(nkey)

                order = sort_key(nkey)
                if self._last_order is not None and order < self._last_order:
                    self._scope_in_order = False
                self._last_order = order

                value = self.value_fn(row) if self.value_fn is not None else row
                self._absorb(nkey, value)
        except BaseException:
            self.close()
            raise

    def _begin_stream(self) -> None:
        """Start a fresh, complete input stream on this instance."""
        self._release_scope()
        self._last_prefix_order = None
        self.stats = PrefixStats()

    def finish(self) -> Rows:
        """Flush the open prefix, if any, and return its result rows."""
        if self._table is None:
            self.stats.open_runs_at_exit = 0
            return []
        rows = self._finalize_scope()
        self.stats.open_runs_at_exit = 0
        return rows

    def stream(self, rows: Iterable[Dict[str, Any]]) -> Iterator[Rows]:
        """Aggregate *rows*, yielding one block of result rows per prefix."""
        yield from self.feed(rows)
        flushed = self.finish()
        if flushed:
            yield flushed

    def run(self, rows: Iterable[Dict[str, Any]]) -> Rows:
        """Aggregate one complete prefix-sorted row stream and return all rows.

        Calling ``run`` again on the same instance starts a new stream: the
        order guard and statistics are reset, and any scope left open by a
        previous ``feed`` is discarded.
        """
        self._begin_stream()
        out: Rows = []
        for block in self.stream(rows):
            out.extend(block)
        return out

    def run_batches(self, batches: Iterable[Iterable[Dict[str, Any]]]) -> Rows:
        """Aggregate the concatenation of *batches*, flushing once at the end.

        Prefix state is kept across batch boundaries, so a group whose rows are
        split between batches is aggregated correctly.  This exists to make
        that boundary explicit in tests.
        """
        self._begin_stream()
        out: Rows = []
        for batch in batches:
            for block in self.feed(batch):
                out.extend(block)
        out.extend(self.finish())
        return out

    def close(self) -> None:
        """Release any open scope without emitting (error paths, tests)."""
        self._release_scope()
        self.stats.open_runs_at_exit = 0


def prefix_sorted_input_error_hint(exc: InputOrderError) -> str:
    return (
        "the sorted-prefix operator requires the input to be sorted on the "
        f"declared prefix columns, but got: {exc}. Re-sort the input or fall "
        "back to the hash aggregation strategy."
    )


__all__ = [
    "PrefixOrderedGroupBy",
    "SpillPolicy",
    "PrefixStats",
    "InputOrderError",
    "prefix_sorted_input_error_hint",
]
