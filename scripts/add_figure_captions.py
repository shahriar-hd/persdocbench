#!/usr/bin/env python3
"""Attach a figure block to image-slot records the generator returned without one.

Why this exists (D54)
---------------------
The plan gives 1,783 of the 5,399 accepted units an *image slot* (D37: the page holds a
real figure). For the fourteen prose domains, 728 of those pages came back with no figure
block at all: the model wrote every section it was asked for and silently dropped the
image. Three prompt variants were measured against the same units --

* a prose instruction that the page "must have a related image": 5/12 image slots filled;
* the same requirement appended to the JSON contract itself as a required member: 5/13;
* naming the image as one of the page's required *elements*: 4/16;

-- so asking for the image inside a 400-word page contract is not reliable. It is also
the wrong place to ask: a caption is one line, and a one-line turn answers it.

What this does
--------------
Reuses the plan (same unit ids, same seed) and reads the *already accepted* record, then
asks one small question per unit: "what does the image on this page show?". The answer is
sanitised, checked against the same banned-pattern and echo gates, and appended to the
record as a ``figure`` block. The page text is never touched:

* ``text``, ``words``, ``text_sha256`` and the original ``gate`` report stay as generated;
* the record gains ``has_figure``, ``figure_caption`` and ``figure_caption_model``;
* the caption's own gate result is kept as ``figure_gate``.

The unit ids in the output run are the same as the input run, so ``scripts/merge_runs.py``
merges this pass over the base run without renumbering anything.

Usage
-----
    python scripts/add_figure_captions.py --run <merged run> --units-file nofigure.txt \\
        --out data/interim/gen/captions-<stamp> --concurrency 24
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(_p))

from generate_content import (  # noqa: E402
    GEN,
    PRM,
    REG,
    Writer,
    _config_hashes,
    _read_env,
    build_plan,
    role_labels,
)

from persdocbench.content.dispatcher import (  # noqa: E402
    Dispatcher,
    MalformedOutput,
    Request,
    Response,
)
from persdocbench.content.figures import (  # noqa: E402
    augment,
    document_title,
    sanitize_caption,
)
from persdocbench.content.gates import GateReport, text_sha256  # noqa: E402
from persdocbench.content.keys import KeyPool, parse_keys  # noqa: E402
from persdocbench.content.ledger import Ledger  # noqa: E402
from persdocbench.content.nvidia import NvidiaClient  # noqa: E402
from persdocbench.content.runs import run_records  # noqa: E402


def caption_prompt(
    record: dict[str, Any], reg: dict[str, Any], prm: dict[str, Any]
) -> tuple[str, str]:
    """(system, user) for the one-line caption request. No randomness."""
    domain = str(record["domain"])
    domain_fa = prm["domain_labels"][domain]["fa"]
    field_fa = prm["subject_field_labels"][str(record["subject_field"])]
    user = str(prm["figure_caption_user"]).format(
        domain_fa=domain_fa,
        subject_field_fa=field_fa,
        title=document_title(record),
    )
    return str(prm["figure_caption_system"]), user


async def run_caption_pass(
    *,
    units: list[Any],
    records: dict[str, dict[str, Any]],
    models: list[str],
    gen: dict[str, Any],
    reg: dict[str, Any],
    prm: dict[str, Any],
    out_dir: Path,
    concurrency: int,
    max_attempts: int,
    request_timeout: float,
    rpm_override: float | None,
) -> dict[str, object]:
    pool = KeyPool.from_env(
        gen["provider"]["key_env"],
        rate_per_minute=float(
            rpm_override or gen["provider"]["requests_per_minute_per_key"]
        ),
        burst=int(gen["provider"]["burst_per_key"]),
        stagger_seconds=float(gen["dispatch"].get("stagger_seconds", 0.0)),
    )
    client = NvidiaClient(base_url=gen["provider"]["base_url"], timeout=request_timeout)
    ledger = Ledger(out_dir / "ledger.jsonl")
    writer = Writer(out_dir=out_dir, shard_size=int(gen["dispatch"]["shard_size"]))
    params = {
        "temperature": gen["generation"]["temperature"],
        "top_p": gen["generation"]["top_p"],
        "max_tokens": 120,  # one line: the page budget is not needed here
    }
    banned = list(reg["banned_patterns"]["fa"]) + list(
        reg["banned_patterns"]["definition_copulas_fa"]
    )

    def make(unit: Any, model: str) -> Request:
        system, user = caption_prompt(records[unit.unit_id], reg, prm)
        return Request(
            prompt=f"{user}\n[{unit.unit_id}]",
            model=model,
            params={
                **params,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            variant=unit.unit_id,
            meta={
                **unit.meta(),
                "system_sha256": text_sha256(system),
                # a caption is one line: the page floor must not apply to it
                "min_words": 3,
            },
        )

    def decode_answer(raw: str, req: Request) -> tuple[str, dict[str, Any] | None]:
        caption = sanitize_caption(raw)
        if caption is None:
            raise MalformedOutput("caption unusable", retry_after=None)
        return caption, augment(records[req.meta["unit_id"]], caption)  # type: ignore[index]

    def on_ok(req: Request, resp: Response, report: GateReport) -> None:
        record = dict(resp.payload or {})
        record.update(
            {
                "request_id": req.id,
                "figure_caption_model": req.model,
                "figure_caption_usage": resp.usage,
                "figure_gate": report.as_dict(),
                "figure_caption_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "source": "caption_pass",
            }
        )
        writer.accept(record)

    def on_reject(req: Request, resp: Response, report: GateReport) -> None:
        writer.reject(
            {
                "unit_id": req.meta["unit_id"],
                "request_id": req.id,
                "model": req.model,
                "domain": req.meta["domain"],
                "reason": ",".join(report.reasons),
                "gate": report.as_dict(),
                "text": resp.text,
                "kind": "figure_caption",
            }
        )

    rounds: list[dict[str, object]] = []
    remaining = {u.unit_id: u for u in units}
    for model in models:
        if not remaining:
            break
        reqs = [make(u, model) for u in remaining.values()]
        disp = Dispatcher(
            client,
            ledger,
            pool,
            decode=decode_answer,
            concurrency=concurrency,
            max_attempts=max_attempts,
            backoff_base=float(gen["dispatch"]["backoff_base"]),
            backoff_cap=float(gen["dispatch"]["backoff_cap"]),
            banned=banned,
            on_ok=on_ok,
            on_reject=on_reject,
        )
        stats = await disp.run(reqs)
        rounds.append({"model": model, "requests": len(reqs), **stats.summary()})
        # A rejected caption is still an answer about this unit: it never falls
        # through to the next model (same rule as the content dispatcher).
        done = {
            r.variant
            for r in reqs
            if (rec := ledger.get(r.id)) is not None
            and rec.status.value in ("ok", "rejected")
        }
        remaining = {k: v for k, v in remaining.items() if k not in done}
    return {
        "rounds": rounds,
        "accepted": len(writer.accepted),
        "rejected": len(writer.rejects),
        "keys": pool.snapshot(),
        "ledger": ledger.counts(),
    }


def load_run_records(run: Path) -> dict[str, dict[str, Any]]:
    """Accepted records by unit id, through the one shared reader (all layouts)."""
    return run_records(run)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", required=True, help="run holding the accepted records")
    ap.add_argument("--out", required=True, help="new run directory (same unit ids)")
    ap.add_argument("--units", action="append", help="unit id (repeatable)")
    ap.add_argument(
        "--units-file", help="file with one unit id per line (blank/# lines ignored)"
    )
    ap.add_argument(
        "--only-missing",
        action="store_true",
        help="select every image-slot record in --run that has no figure block",
    )
    ap.add_argument("--count", type=int, default=6000, help="plan size (default 6000)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model", default=None, help="override the candidate list")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--request-timeout", type=float, default=120.0)
    ap.add_argument("--rpm", type=float, default=None)
    args = ap.parse_args(argv)

    gen = yaml.safe_load(GEN.read_text(encoding="utf-8"))
    reg = yaml.safe_load(REG.read_text(encoding="utf-8"))
    prm = yaml.safe_load(PRM.read_text(encoding="utf-8"))

    run_dir = Path(args.run)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    records = load_run_records(run_dir)

    wanted: list[str] = list(args.units or [])
    if args.units_file:
        for line in Path(args.units_file).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                wanted.append(line)
    if args.only_missing:
        wanted += [
            uid
            for uid, rec in records.items()
            if rec.get("image_slot") and not rec.get("has_figure")
        ]

    wanted = [u for u in dict.fromkeys(wanted) if u in records]
    missing = [u for u in dict.fromkeys(args.units or []) if u not in records]
    if missing:
        raise SystemExit(f"unit(s) not in {run_dir.name}: {missing[:10]}")
    if not wanted:
        raise SystemExit("no units selected (--units / --units-file / --only-missing)")

    plan = {
        u.unit_id: u
        for u in build_plan(count=args.count, seed=args.seed, reg=reg, prm=prm)
    }
    unknown = [u for u in wanted if u not in plan]
    if unknown:
        raise SystemExit(f"unit(s) not in the plan: {unknown[:10]}")
    units = [plan[u] for u in wanted]

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    models = [args.model] if args.model else list(gen["provider"]["model_candidates"])

    print(f"run dir     : {out_dir.relative_to(ROOT)}")
    print(f"base run    : {run_dir.relative_to(ROOT)}")
    print(f"units       : {len(units)}")
    print(f"models      : {', '.join(models)}")

    _read_env()
    raw = os.environ.get(gen["provider"]["key_env"])
    if not parse_keys_or_exit(raw, gen):
        return 1

    result = asyncio.run(
        run_caption_pass(
            units=units,
            records=records,
            models=models,
            gen=gen,
            reg=reg,
            prm=prm,
            out_dir=out_dir,
            concurrency=args.concurrency,
            max_attempts=args.max_attempts,
            request_timeout=args.request_timeout,
            rpm_override=args.rpm,
        )
    )
    manifest = {
        "run_id": out_dir.name,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "kind": "figure_caption_pass",
        "base_run": run_dir.name,
        "config_sha256": _config_hashes(),
        "seed": args.seed,
        "units_requested": len(units),
        "accepted": result["accepted"],
        "rejected": result["rejected"],
        "rounds": result["rounds"],
        "ledger": result["ledger"],
        "keys_used": [k["id"] for k in result["keys"]["keys"]],  # type: ignore[index]
        "role_labels": role_labels(units[0].domain, reg, prm),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"accepted    : {result['accepted']}")
    print(f"rejected    : {result['rejected']}")
    print(f"ledger      : {result['ledger']}")
    print(f"manifest    : {(out_dir / 'manifest.json').relative_to(ROOT)}")
    return 0


def parse_keys_or_exit(raw: str | None, gen: dict[str, Any]) -> list[str]:
    try:
        keys = parse_keys(raw)
    except ValueError:
        raise SystemExit(
            f"{gen['provider']['key_env']} is empty: export it or pass --units 0"
        ) from None
    print(f"keys        : {len(keys)}")
    return keys


if __name__ == "__main__":
    raise SystemExit(main())
