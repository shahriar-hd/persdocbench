#!/usr/bin/env python
"""Merge content runs into one accepted corpus, unit by unit.

Why this exists: content is regenerated per domain whenever the prompt contract
changes (D54 turned manga pages into dialogue and posters into display copy), and
a hard gate rejection (D49) is deliberately never retried inside a run. So the
corpus is assembled from several runs, and the assembly must be *explicit and
auditable* — which record survives for a given ``unit_id``, and which run it came
from.

Rules, in order:
  1. a later run wins over an earlier one (``--run`` order is oldest → newest);
  2. a *rejected* or *failed* unit never overwrites an accepted record;
  3. rejections and failures from every run are collected in ``rejects.jsonl`` so
     the evidence survives the merge;
  4. every accepted record is stamped with ``source_run`` — provenance is a field,
     not a footnote.

Usage
-----
    python scripts/merge_runs.py --run data/interim/gen/a --run data/interim/gen/b \\
        --out data/interim/gen/merged-20261120T1400Z
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persdocbench.content.blocks import (  # noqa: E402
    HEADING_MAX_WORDS,
    demote_long_headings,
    drop_empty_blocks,
)
from persdocbench.content.runs import run_records, shard_paths  # noqa: E402


def _shards(run: Path) -> list[Path]:
    """Shard files of a run, whatever its layout (one implementation, in the package)."""
    return shard_paths(run)


def load_accepted(run: Path) -> dict[str, dict[str, Any]]:
    """Accepted records by unit id, through the one shared reader (all layouts)."""
    return run_records(run)


def load_rejects(run: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(run.rglob("rejects.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                row.setdefault("source_run", run.name)
                rows.append(row)
    return rows


def merge(runs: list[Path]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    merged: dict[str, dict[str, Any]] = {}
    rejects: list[dict[str, Any]] = []
    for run in runs:
        for unit_id, rec in load_accepted(run).items():
            merged[unit_id] = {**rec, "source_run": run.name}
        rejects.extend(load_rejects(run))
    return merged, rejects


def demote_headings(merged: dict[str, dict[str, Any]]) -> int:
    """Re-type paragraph-length headings in every record; return the count.

    Applied *here* rather than in every reader, because the merge is where the corpus is
    materialised, and applied behind an explicit flag, because re-typing a block changes
    ground truth and must be visible in the command that produced the corpus.
    """
    changed = 0
    for rec in merged.values():
        roles = sorted(
            {
                str(b.get("role") or "heading")
                for b in rec.get("blocks", [])
                if b.get("type") == "heading"
                and len(str(b.get("text") or "").split()) > HEADING_MAX_WORDS
            }
        )
        if not roles:
            continue
        rec["blocks"] = [b.to_dict() for b in demote_long_headings(rec.get("blocks", []))]
        rec["heading_demoted"] = roles
        changed += len(roles)
    return changed


def drop_empties(merged: dict[str, dict[str, Any]]) -> tuple[int, int]:
    """Remove invisible blocks from every record; return (blocks dropped, records emptied).

    A record whose every block was invisible has no page to render, so it is dropped from
    the corpus and reported. This is a *label* correction, not a content edit: the model
    answered with an element label and no text, and an empty element is not ground truth.
    """
    dropped = 0
    emptied: list[str] = []
    for unit_id, rec in merged.items():
        cleaned, n = drop_empty_blocks(rec)
        merged[unit_id] = cleaned
        dropped += n
        if not cleaned.get("blocks"):
            emptied.append(unit_id)
    for unit_id in emptied:
        del merged[unit_id]
    return dropped, len(emptied)


def write(
    out: Path,
    merged: dict[str, dict[str, Any]],
    rejects: list[dict[str, Any]],
    *,
    demoted: int | None = None,
    dropped: int | None = None,
    emptied: int = 0,
) -> None:
    shard = out / "shards" / "shard-0000.jsonl"
    shard.parent.mkdir(parents=True, exist_ok=True)
    with shard.open("w", encoding="utf-8") as fh:
        for unit_id in sorted(merged):
            fh.write(json.dumps(merged[unit_id], ensure_ascii=False) + "\n")
    with (out / "rejects.jsonl").open("w", encoding="utf-8") as fh:
        for row in rejects:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_domain = Counter(str(r.get("domain")) for r in merged.values())
    by_register = Counter(str(r.get("register")) for r in merged.values())
    words = sorted(int(r.get("words") or 0) for r in merged.values())
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "source_runs": [p.name for p in sorted({Path(r["source_run"]) for r in rejects})]
        if rejects
        else sorted({str(r["source_run"]) for r in merged.values()}),
        "records": len(merged),
        "by_domain": dict(sorted(by_domain.items())),
        "by_register": dict(sorted(by_register.items())),
        "words_median": words[len(words) // 2] if words else 0,
        "heading_demoted": demoted,
        "heading_max_words": HEADING_MAX_WORDS if demoted is not None else None,
        "empty_blocks_dropped": dropped,
        "records_dropped_empty": emptied,
        "provenance": "synthetic_native",
        "note": (
            "Merged from several generation runs. Later runs win; rejects and failures "
            "are retained as evidence and never overwrite an accepted record."
        ),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"records     : {len(merged)}")
    print(f"by domain   : {dict(sorted(by_domain.items()))}")
    print(f"by register : {dict(sorted(by_register.items()))}")
    print(f"words median: {manifest['words_median']}")
    print(f"rejects kept: {len(rejects)}")
    if demoted is not None:
        print(
            f"headings demoted: {demoted} (a heading longer than {HEADING_MAX_WORDS} words)"
        )
    if dropped is not None:
        print(f"empty blocks dropped: {dropped} (blocks with no text, items or rows)")
        print(f"records dropped (no visible block left): {emptied}")
    print(f"out         : {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    ap.add_argument("--run", action="append", required=True, help="run dir (repeatable)")
    ap.add_argument("--out", required=True, help="merged run directory")
    ap.add_argument("--link", action="store_true", help="copy shards instead of writing")
    ap.add_argument(
        "--keep-empty-blocks",
        action="store_true",
        help=(
            "keep blocks that carry no text, items, rows, label or value (default: "
            "drop them, since an empty element is a label the model failed to fill)"
        ),
    )
    ap.add_argument(
        "--demote-headings",
        action="store_true",
        help=(
            "re-type a heading whose text is longer than HEADING_MAX_WORDS words as a "
            "paragraph (roles kept, flagged in heading_demoted)"
        ),
    )
    args = ap.parse_args(argv)

    runs = [Path(r) for r in args.run]
    missing = [str(r) for r in runs if not r.is_dir()]
    if missing:
        raise SystemExit(f"not a run directory: {missing}")
    out = Path(args.out)
    if out.exists() and not args.link and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite a non-empty directory: {out}")

    merged, rejects = merge(runs)
    if not merged:
        raise SystemExit("no accepted records found")
    demoted = demote_headings(merged) if args.demote_headings else None
    dropped = emptied = None
    if not args.keep_empty_blocks:
        n_dropped, n_emptied = drop_empties(merged)
        dropped, emptied = n_dropped, n_emptied
        if not merged:
            raise SystemExit("every record lost all of its blocks")
    write(out, merged, rejects, demoted=demoted, dropped=dropped, emptied=emptied or 0)
    if args.link:
        for run in runs:
            for path in _shards(run):
                dst = out / "sources" / run.name / path.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
