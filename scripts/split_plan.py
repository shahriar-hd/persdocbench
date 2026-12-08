#!/usr/bin/env python3
"""Split a frozen request plan into deterministic, replayable worker plans."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def partition_key(unit_id: str, workers: int) -> int:
    return int(hashlib.sha1(unit_id.encode()).hexdigest(), 16) % workers


def split_plan(source: Path, out: Path, *, workers: int, index: int) -> int:
    if workers < 1:
        raise ValueError("workers must be positive")
    if not 0 <= index < workers:
        raise ValueError("worker index must be in [0, workers)")
    manifest_path = source / "request-plan.json"
    requests_path = source / "requests.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in requests_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != int(manifest["units"]):
        raise ValueError("request row count differs from the source manifest")
    unit_ids = [str(row["unit_id"]) for row in rows]
    if len(unit_ids) != len(set(unit_ids)):
        raise ValueError("source plan contains duplicate unit ids")

    selected = [
        row for row in rows if partition_key(str(row["unit_id"]), workers) == index
    ]
    if not selected:
        raise ValueError("selected partition is empty")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    requests = out / "requests.jsonl"
    requests.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected),
        encoding="utf-8",
    )
    output_manifest = {
        **manifest,
        "units": len(selected),
        "requests_sha256": hashlib.sha256(requests.read_bytes()).hexdigest(),
        "source_plan": str(source),
        "source_requests_sha256": manifest["requests_sha256"],
        "partition": {"workers": workers, "worker_index": index},
    }
    (out / "request-plan.json").write_text(
        json.dumps(output_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return len(selected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--worker-index", type=int, required=True)
    args = parser.parse_args()
    try:
        units = split_plan(
            args.plan,
            args.out,
            workers=args.workers,
            index=args.worker_index,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"wrote {units} units to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
