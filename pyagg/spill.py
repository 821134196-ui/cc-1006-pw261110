"""Spill storage used by the sorted-prefix aggregation operator.

The operator keeps a small table for the *current prefix*.  When that table's
estimated size exceeds the configured budget, it is written to a
:class:`DiskTable` and the in-memory accumulators are released.  When the
prefix finally changes, every spilled table for the prefix -- plus whatever is
still in memory -- is merged into the final rows.

The on-disk format is deliberately simple: a sequence of length-prefixed
``pickle`` records (one per key/accumulator pair) in an unnamed temporary file.
It is a local-disk simulation, so the cost model counts bytes rather than
microseconds.
"""

from __future__ import annotations

import os
import pickle
import tempfile
from typing import Any, Dict, Iterator, List, Tuple

Key = Tuple[Any, ...]


def normalized_bytes(value: Any) -> int:
    """Stable estimate of the on-heap size of *value*.

    Used by the operator to decide when to spill.  The number does not need to
    equal CPython's ``sys.getsizeof`` exactly; it needs to be deterministic so
    tests and cost models agree.
    """
    if value is None:
        return 8
    if isinstance(value, bool):
        return 8
    if isinstance(value, (int, float)):
        return 28
    if isinstance(value, str):
        return 49 + len(value.encode("utf-8"))
    if isinstance(value, bytes):
        return 33 + len(value)
    if isinstance(value, tuple):
        return 56 + sum(normalized_bytes(v) for v in value)
    if isinstance(value, dict):
        return 64 + sum(
            normalized_bytes(k) + normalized_bytes(v) for k, v in value.items()
        )
    return 64


class InMemoryTable:
    """A scope's accumulators keyed by the normalised full key."""

    __slots__ = ("accs", "key_names", "bytes")

    def __init__(self, key_names: List[str]) -> None:
        self.accs: Dict[Key, Dict[str, Any]] = {}
        self.key_names = key_names
        self.bytes = 0

    def create(self, nkey: Key, accs: Dict[str, Any], size: int) -> None:
        """Insert a new accumulator whose estimated size is *size* bytes."""
        self.accs[nkey] = accs
        self.bytes += normalized_bytes(nkey) + size

    def add_bytes(self, delta: int) -> None:
        self.bytes += delta

    def __len__(self) -> int:
        return len(self.accs)

    def __iter__(self) -> Iterator[Tuple[Key, Dict[str, Any]]]:
        return iter(self.accs.items())

    def clear(self) -> None:
        self.accs.clear()
        self.bytes = 0


class DiskTable:
    """One spilled run belonging to a single prefix scope.

    Records are ``(normalised_full_key, accumulator_dict)``.  Accumulators must
    be picklable; the operator's built-in aggregators only use plain values so
    this holds.
    """

    __slots__ = ("path", "nbytes", "nrecords", "scope")

    def __init__(self, scope: Any = None) -> None:
        fd, self.path = tempfile.mkstemp(prefix="pyagg-spill-", suffix=".bin")
        os.close(fd)
        self.nbytes = 0
        self.nrecords = 0
        self.scope = scope

    def write(self, table: InMemoryTable) -> None:
        with open(self.path, "wb") as fh:
            for nkey, acc in table:
                payload = pickle.dumps((nkey, acc), protocol=pickle.HIGHEST_PROTOCOL)
                fh.write(len(payload).to_bytes(8, "little"))
                fh.write(payload)
                self.nbytes += 8 + len(payload)
                self.nrecords += 1

    def read(self) -> Iterator[Tuple[Key, Dict[str, Any]]]:
        with open(self.path, "rb") as fh:
            while True:
                head = fh.read(8)
                if not head:
                    break
                size = int.from_bytes(head, "little")
                yield pickle.loads(fh.read(size))

    def close(self) -> None:
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass

    @property
    def exists(self) -> bool:
        return os.path.exists(self.path)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"DiskTable(records={self.nrecords}, bytes={self.nbytes})"


class SpillStore:
    """All spill state for one prefix scope.

    A scope is created at the first row of a prefix and closed when the prefix
    changes.  ``close()`` unlinks every run, so resource release is tied to the
    scope lifecycle rather than to garbage collection.
    """

    __slots__ = ("runs", "spills")

    def __init__(self) -> None:
        self.runs: List[DiskTable] = []
        self.spills = 0

    def spill(self, table: InMemoryTable) -> DiskTable:
        run = DiskTable()
        run.write(table)
        self.runs.append(run)
        self.spills += 1
        table.clear()
        return run

    def iter_spilled(self) -> Iterator[Tuple[Key, Dict[str, Any]]]:
        for run in self.runs:
            yield from run.read()

    def spilled_records(self) -> int:
        """Number of records across all runs (not distinct keys)."""
        return sum(run.nrecords for run in self.runs)

    def spilled_bytes(self) -> int:
        return sum(run.nbytes for run in self.runs)

    @property
    def paths(self) -> List[str]:
        return [run.path for run in self.runs]

    def close(self) -> None:
        for run in self.runs:
            run.close()
        self.runs.clear()


__all__ = [
    "normalized_bytes",
    "InMemoryTable",
    "DiskTable",
    "SpillStore",
]
