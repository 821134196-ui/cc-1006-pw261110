"""Single-node aggregation engines used as a reference implementation.

Two strategies are provided:

* :class:`~pyagg.hash_groupby.HashGroupBy` -- full hash aggregation.  Every
  row is folded into a hash table keyed by the complete grouping key.  Memory
  grows with the number of distinct keys.
* :class:`~pyagg.prefix_groupby.PrefixOrderedGroupBy` -- the *sorted-prefix*
  strategy.  The input is only guaranteed to arrive sorted on a few leading
  key columns.  Rows are accumulated into a small in-memory table scoped to the
  current prefix; when that table grows too large it is spilled to disk, and as
  soon as the prefix changes the whole scope is finalised and released.

Both engines emit identical ``dict`` rows so results can be diffed row for row.
"""

from pyagg.aggs import (
    Agg,
    Avg,
    CountDistinct,
    CountStar,
    CountState,
    Max,
    Min,
    Sum,
    get_aggregator,
)
from pyagg.hash_groupby import HashGroupBy
from pyagg.prefix_groupby import (
    InputOrderError,
    PrefixOrderedGroupBy,
    PrefixStats,
    SpillPolicy,
    prefix_sorted_input_error_hint,
)
from pyagg.records import NULL, make_row, normalize_key, sort_key
from pyagg.spill import DiskTable, InMemoryTable, SpillStore, normalized_bytes

__all__ = [
    "Agg",
    "Avg",
    "CountDistinct",
    "CountStar",
    "CountState",
    "DiskTable",
    "HashGroupBy",
    "InMemoryTable",
    "InputOrderError",
    "Max",
    "Min",
    "NULL",
    "PrefixOrderedGroupBy",
    "PrefixStats",
    "SpillPolicy",
    "SpillStore",
    "Sum",
    "get_aggregator",
    "make_row",
    "normalize_key",
    "normalized_bytes",
    "prefix_sorted_input_error_hint",
    "sort_key",
]
