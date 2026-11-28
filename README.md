# pyagg — sorted-prefix vs full-hash aggregation

A small, dependency-free reference implementation of two single-node grouping
strategies, built to make one design question concrete:

> The input is only sorted on a **few leading key columns**. The complete
> grouping key is longer. When does exploiting the sorted prefix beat a plain
> hash aggregate — and when does it lose?

## The two operators

| | `HashGroupBy` | `PrefixOrderedGroupBy` |
|---|---|---|
| State | one hash table for the whole input | one small hash table per *prefix scope* |
| Memory | grows with total distinct groups | bounded by one prefix's group count |
| Disk | none | spills a scope when it exceeds `SpillPolicy.max_bytes` |
| Release | at end of input | when the prefix changes (spill files unlinked first) |
| Input contract | none | non-decreasing on the declared prefix |

Both emit identical `dict` rows, sorted by the full key, so results can be
diffed row for row. That equality is the test oracle for every scenario in
`tests/`.

### How the prefix operator works

1. `prefix = key[:prefix_len]`. Prefix values are non-decreasing, so each
   prefix forms one contiguous **scope**.
2. Inside a scope, rows are hashed on the **full** key — exactly like the
   hash engine, just over a much smaller key set.
3. If inserting a new key would push the scope past `max_bytes`, the table is
   written to a temp file as a *run* and its accumulators are freed. Rows of
   the same prefix keep spilling into further runs.
4. When the prefix changes, all runs are merged, the result is emitted, and
   **every run is unlinked before the next prefix is absorbed**. Memory, file
   descriptors and disk usage are bounded by a single prefix, not the input.

A group may span input batches: only the *prefix* must be contiguous, while a
full key may reappear in any later batch of the same prefix and simply folds
into its accumulator (`feed()` / `run_batches()`).

### The semantics that make equality possible

* **NULL keys** normalise to a private sentinel, and NULL sorts first. Both
  engines share `pyagg.records`, so "same prefix" means exactly "same hash
  bucket prefix".
* **NaN** collapses to one group; `-0.0` and `0.0` group together.
* **Order-independent floats.** Floating-point addition is not associative, so
  a hash engine that adds in arrival order and an ordered engine that adds
  whole spilled runs would disagree in the last bits. `sum`/`avg` therefore
  accumulate into an exact Shewchuk expansion and round once, making the result
  independent of where spill boundaries fall. Integer-only groups stay `int`.
* Aggregates are picklable and mergeable, so a group split across runs is
  recombined with `Agg.merge`.

## When the ordered strategy is *more* expensive

The win comes from small prefixes. When one prefix holds most of the distinct
groups, the scope cannot stay under the budget: every group gets spilled,
read back, merged and sorted — work the hash engine never does.

Run the executable evidence:

```bash
python3 -m examples.when_ordered_loses
```

It prints measured spill/sort activity next to a cost model and a break-even
sweep. On the included data (2,000 rows, 2,000 groups, 4 KB budget):

```
  prefixes | groups/prefix | hash total | prefix total | winner
         1 |         2000 |     24,000 |       28,000 | hash
         5 |          400 |     24,000 |       24,000 | hash
        10 |          200 |     24,000 |       22,000 | prefix
       250 |            8 |     24,000 |        8,000 | prefix
```

So the ordered strategy loses when the input is effectively *unordered* on the
real grouping key — a long prefix that splits nothing, or one huge
`ORDER BY dt` bucket with a high-cardinality completion column.

## Layout

```
pyagg/records.py         key normalisation, total order, output rows
pyagg/aggs.py            mergeable aggregates (exact sum/avg, min/max, counts)
pyagg/spill.py           in-memory table, disk runs, spill store
pyagg/hash_groupby.py    full hash aggregation (baseline)
pyagg/prefix_groupby.py  sorted-prefix aggregation (spill + early release)
pyagg/generators.py      deterministic input shapes for tests/demo
pyagg/cost.py            vectorised cost model + break-even comparison
pyagg/testing.py         run both engines and diff
examples/when_ordered_loses.py   runnable "ordered loses" demo
tests/                   equivalence, batches, spill, contract, randomised,
                         exact-float, release, cost
```

## Running

```bash
python3 -m unittest discover -s tests     # 60 tests
python3 -m examples.when_ordered_loses
```

No third-party dependencies; Python 3.11+.
