#!/usr/bin/env python3
"""Embed real image metadata and rank it against generated document titles."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persdocbench.content.dispatcher import AuthError, Retryable  # noqa: E402
from persdocbench.content.dotenv import load_dotenv  # noqa: E402
from persdocbench.content.keys import KeyPool  # noqa: E402
from persdocbench.content.nvidia import ModelForbidden, NvidiaClient  # noqa: E402
from persdocbench.content.runs import run_records  # noqa: E402
from persdocbench.render import image_index as ix  # noqa: E402
from persdocbench.render import real_images as ri  # noqa: E402

DEFAULT_MODEL = "nvidia/nemotron-3.5-embed-1b"


async def embed(
    texts: list[str],
    *,
    model: str,
    input_type: str,
    batch_size: int,
) -> list[list[float]]:
    if not texts:
        return []
    load_dotenv(ROOT / ".env")
    pool = KeyPool.from_env(
        "NVIDIA_EMBEDDING_API_KEY"
        if os.getenv("NVIDIA_EMBEDDING_API_KEY")
        else "NVIDIA_API_KEY"
    )
    client = NvidiaClient(
        base_url=os.getenv("NVIDIA_BASE_URL") or NvidiaClient.base_url, timeout=60
    )
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        for attempt in range(4 + len(pool.keys)):
            if not pool.active:
                raise RuntimeError(f"no NVIDIA key can access {model}")
            key = await pool.acquire()
            try:
                vectors.extend(
                    await asyncio.to_thread(
                        client.embed_sync,
                        key=key,
                        model=model,
                        texts=batch,
                        input_type=input_type,
                    )
                )
                break
            except (AuthError, ModelForbidden) as exc:
                pool.quarantine(key, reason=str(exc))
            except Retryable as exc:
                if attempt == 3 + len(pool.keys):
                    raise
                if exc.rate_limited:
                    pool.report_rate_limited(key, exc.retry_after or 60.0)
                else:
                    await asyncio.sleep(min(15.0, exc.retry_after or 2.0**attempt))
        else:
            raise RuntimeError(f"embedding batch starting at row {start} failed")
    return vectors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=16)
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("build")
    build.add_argument("--manifest", required=True, type=Path)
    build.add_argument("--out", required=True, type=Path)
    build.add_argument("--model", default=DEFAULT_MODEL)
    match = sub.add_parser("match")
    match.add_argument("--run", required=True, type=Path)
    match.add_argument("--index", required=True, type=Path)
    match.add_argument("--out", required=True, type=Path)
    match.add_argument("--top-k", type=int, default=10)
    match.add_argument("--min-score", type=float, default=0.40)
    args = parser.parse_args(argv)
    if not 1 <= args.batch_size <= 32:
        parser.error("--batch-size must be between 1 and 32")
    if args.action == "build":
        manifest = ri.load_manifest(args.manifest)
        entries = {
            ix.image_key(img): ix.indexed_text(img)
            for images in manifest.images.values()
            for img in images
            if img.description
        }
        if not entries:
            parser.error("manifest has no image descriptions")
        keys = tuple(sorted(entries))
        vectors = asyncio.run(
            embed(
                [entries[key] for key in keys],
                model=args.model,
                input_type="passage",
                batch_size=args.batch_size,
            )
        )
        ix.ImageIndex(args.model, keys, ix.normalized(vectors)).save(args.out)
        print(f"Indexed {len(keys)} image titles and descriptions in {args.out}")
        return 0
    if args.top_k < 1 or not -1 <= args.min_score <= 1:
        parser.error("--top-k must be positive and --min-score within [-1, 1]")
    index = ix.ImageIndex.load(args.index)
    records = run_records(args.run)
    if not records:
        parser.error(f"no accepted documents under {args.run}")
    queries = {
        f"{uid}:b{slot}": query
        for uid, row in sorted(records.items())
        for slot, query in ix.slot_queries(row).items()
    }
    vectors = asyncio.run(
        embed(
            list(queries.values()),
            model=index.model,
            input_type="query",
            batch_size=args.batch_size,
        )
    )
    hits = (
        index.search(vectors, limit=args.top_k, minimum=args.min_score) if queries else []
    )
    matches = {
        uid: {
            "query_sha256": ix.query_hash(query),
            "candidates": [{"image_key": key, "score": score} for key, score in ranked],
        }
        for (uid, query), ranked in zip(queries.items(), hits, strict=True)
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "model": index.model,
                "index_sha256": ri.sha256_file(args.index),
                "minimum_score": args.min_score,
                "matches": matches,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Ranked {len(index.keys)} images for {len(queries)} figure slots in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
