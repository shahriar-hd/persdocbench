#!/usr/bin/env python
"""Select the benchmark core (1,500 content units) and label its three splits.

Why this exists: the corpus holds more units than the benchmark renders, and the
units it renders must satisfy the Gate-2 benchmark config exactly — every domain at
its own quota, dev/public/sealed at their own sizes — while everything not selected
stays available to fine-tuning. Three properties matter and are all recorded here,
because none of them can be checked later if they are not written down now:

  1. **exact margins** — ``splits.allocate_split`` closes both the domain margin and
     the split margin, which independent per-domain rounding cannot;
  2. **disjointness** — the selected units and the remaining pool are written out
     separately, so "no sealed page was trained on" is provable from the files rather
     than asserted;
  3. **reproducibility** — the choice is a function of ``(seed, domain, unit_id)`` via
     ``zlib.crc32``, so the same command reproduces the same split on any machine.

The unit *ids* are written to ``units.txt`` for ``scripts/render_pages.py --units-file``.
Unit ids are not secrets; the sealed pages themselves are (D6) and stay private.

Usage
-----
    python scripts/select_core_units.py --run data/interim/gen/merged-corpus4-... \\
        --out data/interim/splits/core-20261121T2000Z --seed 17
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from persdocbench.content.runs import run_records  # noqa: E402
from persdocbench.content.splits import (  # noqa: E402
    SPLIT_ORDER,
    allocate_split,
    cross_tab,
    select_units,
)

BENCHMARK = ROOT / "configs" / "benchmark" / "benchmark_v1.yaml"


def load_benchmark(path: Path) -> tuple[dict[str, int], dict[str, float]]:
    cfg: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    quotas = {str(d["id"]): int(d["pages"]) for d in cfg["domains"]}
    splits = cfg["splits"]
    shares = {
        name: float(spec["share"])
        for name, spec in splits.items()
        if isinstance(spec, dict) and "share" in spec
    }
    return quotas, shares


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="accepted corpus directory")
    parser.add_argument("--out", required=True, help="output directory (under the repo)")
    parser.add_argument("--benchmark", default=str(BENCHMARK))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    run = Path(args.run)
    if not run.is_absolute():
        run = ROOT / run
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    if ROOT not in out.resolve().parents:
        raise SystemExit(f"refusing to write outside the repo: {out}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite a non-empty directory: {out}")

    quotas, shares = load_benchmark(Path(args.benchmark))
    records = run_records(run)
    by_domain: dict[str, list[str]] = defaultdict(list)
    for unit_id, record in records.items():
        domain = str(record.get("domain") or "")
        if domain not in quotas:
            raise SystemExit(f"{unit_id}: unknown domain {domain!r}")
        by_domain[domain].append(unit_id)

    missing = {d: quotas[d] - len(by_domain.get(d, [])) for d in quotas}
    short = {d: n for d, n in missing.items() if n > 0}
    if short:
        raise SystemExit(f"corpus is short of the benchmark quota: {short}")

    allocation = allocate_split(quotas, shares)
    rows, unchosen = select_units(by_domain, allocation, seed=args.seed)
    selected = {str(r["unit_id"]) for r in rows}
    if len(selected) != len(rows):
        raise SystemExit("a unit was selected twice")
    if selected & set(unchosen):
        raise SystemExit("the core and the remaining pool overlap")

    realised = cross_tab(rows)
    targets = {s: sum(allocation[d][s] for d in allocation) for s in SPLIT_ORDER}
    totals = {s: sum(realised[d].get(s, 0) for d in realised) for s in SPLIT_ORDER}
    if totals != targets:
        raise SystemExit(f"realised split sizes {totals} != targets {targets}")
    if {d: sum(realised[d].values()) for d in realised} != quotas:
        raise SystemExit("realised domain counts do not match the benchmark quotas")

    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "units.jsonl", rows)
    (out / "units.txt").write_text(
        "\n".join(str(r["unit_id"]) for r in rows) + "\n", encoding="utf-8"
    )
    write_jsonl(out / "remaining.jsonl", [{"unit_id": u} for u in sorted(unchosen)])
    manifest = {
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kind": "core_split",
        "seed": args.seed,
        "corpus": {"run": run.name, "records": len(records), "domains": len(by_domain)},
        "benchmark_config": str(Path(args.benchmark).relative_to(ROOT))
        if Path(args.benchmark).is_absolute()
        else str(args.benchmark),
        "benchmark_sha256": hashlib.sha256(Path(args.benchmark).read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "selection_rule": "rank units by zlib.crc32(seed|domain|unit_id), take the quota",
        "targets": targets,
        "realised": totals,
        "quotas": quotas,
        "allocation": allocation,
        "core_units": len(rows),
        "remaining_units": len(unchosen),
        "sealed_policy": {
            "split": "test_sealed",
            "units": totals.get("test_sealed", 0),
            "published": False,
            "scoring_budget_per_model": 1,
            "prompt_tuning_on_sealed": "forbidden",
            "note": (
                "sealed unit ids are recorded so the split is reproducible; the pages and "
                "labels stay private (D6). Any use of these ids outside the sealed scorer "
                "is a leakage bug."
            ),
        },
        "known_deviation": (
            "benchmark_v1.layout_families counts cannot be realised by a domain-per-template "
            "renderer; the realised family cross-tab is reported by the render manifest and "
            "the reconciliation is an open Gate-2 amendment item"
        ),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"core: {len(rows)} units -> {out.relative_to(ROOT)}")
    print(f"  splits: {totals}   remaining pool: {len(unchosen)}")
    for domain in sorted(realised):
        cells = " ".join(f"{s}={realised[domain].get(s, 0)}" for s in SPLIT_ORDER)
        print(f"  {domain:22s} {cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
