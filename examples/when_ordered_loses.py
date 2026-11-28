r"""Executable example: when sorted-prefix aggregation is *more* expensive.

The operator is built for the shape input sorted on a prefix with *few
completions per prefix*.  When that assumption fails -- a single prefix holds
most of the distinct groups -- the ordered strategy pays for spill + merge +
sort and the hash engine pays only for its hash table.

Run with::

    python -m examples.when_ordered_loses

It prints the measured spill/sort activity of the real operator next to the
cost model, and then a short table of the break-even point.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Tuple

from pyagg import PrefixOrderedGroupBy, SpillPolicy, get_aggregator
from pyagg.cost import compare
from pyagg.generators import skewed_prefix_rows, ungrouped_prefix_rows
from pyagg.records import normalize_key
from pyagg.spill import normalized_bytes


def bytes_per_group() -> int:
    """On-heap bytes one group occupies in a fresh scope.

    Derived from the same aggregators the operator uses and the same key
    size function the operator charges, so the cost model's record budget
    lines up with the real byte budget.
    """
    key_bytes = normalized_bytes(normalize_key((0, 0)))
    acc_bytes = sum(agg.estimate(agg.init()) for agg in agg_spec().values())
    return key_bytes + acc_bytes


def agg_spec() -> Dict[str, Any]:
    return {"c": get_aggregator("count"), "s": get_aggregator("sum")}


def key_fn(row: Dict[str, Any]) -> Tuple[Any, ...]:
    return (row["p"], row["k"])


def value_fn(row: Dict[str, Any]) -> Any:
    return row["v"]


def run_prefix(rows: List[Dict[str, Any]], max_bytes: int) -> Any:
    op = PrefixOrderedGroupBy(
        key_fn,
        ["p", "k"],
        agg_spec(),
        value_fn=value_fn,
        prefix_len=1,
        policy=SpillPolicy(max_bytes=max_bytes),
    )
    return op.run(rows), op.stats.as_dict()


def table_for(rows: List[Dict[str, Any]], title: str, max_bytes: int) -> None:
    keys = [key_fn(r) for r in rows]
    model = compare(keys, prefix_len=1, max_records=max(1, max_bytes // bytes_per_group()))
    result, stats = run_prefix(rows, max_bytes)

    print(title)
    print("-" * len(title))
    print(f"  rows              : {len(rows):,}")
    print(f"  distinct groups   : {model['distinct_groups']:,}")
    print(f"  prefixes          : {len({k[0] for k in keys}):,}")
    print(f"  peak scope groups : {stats['max_scope_groups']:,} (whole-input groups: {model['distinct_groups']:,})")
    print(f"  peak in-memory    : {stats['peak_scope_keys']:,} groups / {stats['peak_scope_bytes']:,} bytes")
    print(f"  spilled records   : {stats['spill_records']:,}")
    print(f"  spilled bytes     : {stats['spill_bytes']:,}")
    print(f"  output rows       : {len(result):,}")
    print(f"  hash   cost model : {model['hash']}")
    print(f"  prefix cost model : {model['prefix']}")
    verdict = (
        "ordered is CHEAPER"
        if model["ordered_is_cheaper"]
        else "ordered is MORE EXPENSIVE"
    )
    print(f"  verdict           : {verdict} (prefix - hash = {model['prefix_minus_hash_total']:+,})")
    print()


def main(argv: List[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # 1. The shape the strategy is designed for: many small prefixes.
    from pyagg.generators import prefix_sorted_rows

    friendly = prefix_sorted_rows(
        n_prefixes=500, completions_per_prefix=8, rows_per_group=2
    )
    table_for(friendly, "many small prefixes (the target shape)", max_bytes=4_096)

    # 2. The failing shape: one prefix, thousands of distinct groups.
    hostile = ungrouped_prefix_rows(n_prefixes=1, distinct_per_prefix=2_000)
    table_for(hostile, "one prefix with 2,000 groups (ordered strategy loses)", max_bytes=2_048)

    # 3. Mixed: a hot prefix plus many cold ones.
    mixed = skewed_prefix_rows(
        hot_groups=800, cold_prefixes=200, cold_groups=2, rows_per_group=1
    )
    table_for(mixed, "one hot prefix + many cold prefixes", max_bytes=2_048)

    # 4. Break-even sweep: keep the group count fixed and grow the number of
    #    prefixes (i.e. shrink groups per prefix) until ordered wins.
    print("break-even sweep (4,000 rows, 2,000 groups, prefix_len=1)")
    print("  prefixes | groups/prefix | hash total | prefix total | winner | spilled")
    for n_prefixes in (1, 2, 5, 10, 20, 50, 100, 250, 500, 1000, 2000):
        per_prefix = 2_000 // n_prefixes
        rows = []
        for p in range(n_prefixes):
            for k in range(per_prefix):
                rows.append({"p": p, "k": k, "v": 1})
        keys = [(r["p"], r["k"]) for r in rows]
        budget_bytes = 4_096
        model = compare(
            keys,
            prefix_len=1,
            max_records=max(1, budget_bytes // bytes_per_group()),
        )
        _, stats = run_prefix(rows, budget_bytes)
        winner = "prefix" if model["ordered_is_cheaper"] else "hash"
        print(
            f"  {n_prefixes:8d} | {per_prefix:12d} | "
            f"{model['hash']['total']:10,} | {model['prefix']['total']:12,} | "
            f"{winner:6s} | spilled={stats['spill_records']:,}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
