"""Full hash aggregation: the baseline strategy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Tuple

from .aggs import Agg
from .records import make_row, normalize_key, sort_key
from .spill import normalized_bytes

Key = Tuple[Any, ...]
Rows = List[Dict[str, Any]]


@dataclass
class HashStats:
    """Mirror of :class:`~pyagg.prefix_groupby.PrefixStats` for fair diffs."""

    rows: int = 0
    groups: int = 0
    peak_keys: int = 0
    peak_bytes: int = 0
    spilled_scopes: int = 0
    spills: int = 0
    spill_bytes: int = 0
    sorted_records: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "engine": "hash",
            "rows": self.rows,
            "groups": self.groups,
            "scopes": 0,
            "spilled_scopes": self.spilled_scopes,
            "spills": self.spills,
            "spill_bytes": self.spill_bytes,
            "peak_scope_bytes": self.peak_bytes,
            "peak_scope_keys": self.peak_keys,
            "max_scope_groups": self.peak_keys,
            "sorted_records": self.sorted_records,
            "open_runs_at_exit": 0,
        }


class HashGroupBy:
    """Aggregate every row into one hash table keyed by the complete key.

    ``key_fn`` extracts the full grouping key from a row.  ``key_names`` names
    its columns.  ``aggs`` maps an output name to an :class:`~pyagg.aggs.Agg`.
    ``value_fn`` extracts the value passed to ``step``; ``None`` means "pass
    the whole row".

    The whole input is kept in one hash table, so the peak key count is the
    total group count.  There is no spilling: that is precisely the cost the
    sorted-prefix strategy trades against.
    """

    name = "hash"

    def __init__(
        self,
        key_fn: Callable[[Dict[str, Any]], Key],
        key_names: List[str],
        aggs: Dict[str, Agg],
        value_fn: Callable[[Dict[str, Any]], Any] | None = None,
    ) -> None:
        self.key_fn = key_fn
        self.key_names = key_names
        self.aggs = aggs
        self.value_fn = value_fn
        self.stats = HashStats()

    def run(self, rows: Iterable[Dict[str, Any]]) -> Rows:
        table: Dict[Key, Dict[str, Any]] = {}
        table_bytes = 0
        for row in rows:
            self.stats.rows += 1
            key = self.key_fn(row)
            nkey = normalize_key(key)
            accs = table.get(nkey)
            if accs is None:
                accs = {name: agg.init() for name, agg in self.aggs.items()}
                table[nkey] = accs
                table_bytes += normalized_bytes(nkey) + sum(
                    agg.estimate(accs[name]) for name, agg in self.aggs.items()
                )
                self.stats.peak_keys = max(self.stats.peak_keys, len(table))
                self.stats.peak_bytes = max(self.stats.peak_bytes, table_bytes)
            value = self.value_fn(row) if self.value_fn is not None else row
            for name, agg in self.aggs.items():
                table_bytes += agg.step(accs[name], value)

        self.stats.groups = len(table)
        keyed = [
            (nkey, {name: agg.final(accs[name]) for name, agg in self.aggs.items()})
            for nkey, accs in table.items()
        ]
        keyed.sort(key=lambda item: sort_key(item[0]))
        self.stats.sorted_records = len(keyed)
        return [make_row(key, self.key_names, results) for key, results in keyed]
