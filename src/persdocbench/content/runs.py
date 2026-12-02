"""Reading an accepted content run, whatever layout it has (D54).

Two layouts exist and both are legitimate:

* a **service run** writes one worker per directory -- ``w0/shards/shard-0000.jsonl``,
  ``w0/shards/accepted-with-flags.jsonl`` -- because four processes append in parallel
  and must never share a file handle;
* a **merged run** writes a single ``shards/shard-0000.jsonl`` (see
  ``scripts/merge_runs.py``), because merging is the point at which the parallel writers
  are reconciled into one corpus.

A reader that assumed either layout silently returned *nothing* for the other, which is
how the D54 review pack reported "no accepted records" for a merged corpus of 5,399
documents. The rule is one implementation, used by every reader.

A record seen twice is de-duplicated by ``unit_id`` and the **first** occurrence wins:
``accepted-with-flags.jsonl`` is a re-measured copy of the same units, and the flags it
carries are advisory, so the order below (flags first, then shards) keeps the re-measured
values without ever mixing two records for one unit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def shard_paths(run: Path) -> list[Path]:
    """Every shard file of a run, in a stable order, flags file first."""
    out: list[Path] = []
    for pattern in (
        "w*/shards/accepted-with-flags.jsonl",
        "shards/accepted-with-flags.jsonl",
    ):
        out += sorted(run.glob(pattern))
    for pattern in ("w*/shards/shard-*.jsonl", "shards/shard-*.jsonl"):
        out += sorted(run.glob(pattern))
    return out


def run_records(run: Path) -> dict[str, dict[str, Any]]:
    """Accepted records of a run, keyed by ``unit_id`` (first occurrence wins)."""
    out: dict[str, dict[str, Any]] = {}
    for path in shard_paths(run):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rec = json.loads(line)
                    out.setdefault(str(rec["unit_id"]), rec)
    return out
