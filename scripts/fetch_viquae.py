#!/usr/bin/env python3
"""Build a licensed image manifest from a ViQuAE sample or all pinned splits."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

from fetch_real_images import (
    PLACEABLE_MIME,
    USER_AGENT,
    download,
    file_info,
    meta,
    strip_html,
)

from persdocbench.render import real_images as ri

DATASET = "PaulLerner/viquae_dataset"
REVISION = "779bec48cd16da60a0f217c39cb6b57f16cbc06b"
SPLITS = ("train", "validation", "test")
POOL = "viquae"
EXCLUDED_SUBJECT = re.compile(
    r"\b(?:portraits?|selfies?|logos?|trademarks?)\b", re.IGNORECASE
)


def rows(sample: Path | None) -> Iterator[tuple[str, dict[str, Any]]]:
    if sample is not None:
        with sample.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    item = json.loads(line)
                    yield item["split"], item["row"]
        return
    for split in SPLITS:
        url = (
            f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{split}.jsonl"
        )
        with urlopen(
            Request(url, headers={"User-Agent": USER_AGENT}), timeout=60
        ) as handle:
            for line_bytes in handle:
                if line_bytes.strip():
                    yield split, json.loads(line_bytes)


def commons_title(url: str) -> str:
    parts = urlsplit(url)
    path = parts.path.split("/")
    if parts.hostname != "upload.wikimedia.org" or path[1:3] != ["wikipedia", "commons"]:
        raise ValueError("row has no Wikimedia Commons file")
    name = path[-2] if path[3:4] == ["thumb"] else path[-1]
    if not name:
        raise ValueError("row has no Commons file title")
    return f"File:{unquote(name).replace('_', ' ')}"


def acquire(
    split: str,
    row: dict[str, Any],
    info: dict[str, Any],
    out: Path,
    max_bytes: int,
) -> ri.RealImage:
    title = str(info["title"])
    ext = info.get("extmetadata") or {}
    licence = ri.classify_licence(meta(ext, "LicenseShortName") or meta(ext, "License"))
    description = strip_html(meta(ext, "ImageDescription"))
    if not description:
        raise ValueError("Commons description missing")
    if EXCLUDED_SUBJECT.search(" ".join((title, description, meta(ext, "Categories")))):
        raise ri.ForbiddenImage("excluded subject in Commons metadata")
    mime = info.get("mime")
    if mime not in PLACEABLE_MIME:
        raise ValueError("non-JPEG/PNG image")
    author = strip_html(meta(ext, "Artist"))
    licence_url = meta(ext, "LicenseUrl")
    page_url = str(info.get("descriptionurl") or "")
    if not page_url or (licence.startswith("CC-BY") and not (author and licence_url)):
        raise ValueError("incomplete Commons attribution")

    row_id = str(row["id"])
    if not re.fullmatch(r"[0-9a-f]{32}", row_id):
        raise ValueError("invalid ViQuAE row ID")
    suffix = ".jpg" if mime == "image/jpeg" else ".png"
    path = Path("bitmaps") / f"{row_id}{suffix}"
    dest = out / path
    temporary = dest.with_suffix(".part")
    original = str(info.get("url") or "")
    thumb = str(info.get("thumburl") or "")
    # Some historical ViQuAE thumbnails have moved. Prefer the current Commons
    # derivative, and only try the original when its stated size fits the same budget.
    urls = [thumb] if thumb and thumb != original else []
    if original and 0 < int(info.get("size") or 0) <= max_bytes:
        urls.append(original)
    try:
        for url in urls:
            try:
                width, height = download(url, temporary, max_bytes=max_bytes)
            except (OSError, URLError, ValueError):
                continue
            image = ri.RealImage(
                title=title,
                path=path.as_posix(),
                source="wikimedia_commons",
                page_url=page_url,
                licence=licence,
                licence_url=licence_url,
                author=author or "n/v",
                width=width,
                height=height,
                sha256=ri.sha256_file(temporary),
                credit=strip_html(meta(ext, "Credit")),
                fetched_url=url,
                source_sha1=str(info.get("sha1") or ""),
                description=description,
                dataset_id=DATASET,
                dataset_revision=REVISION,
                dataset_split=split,
                dataset_row_id=row_id,
            )
            temporary.replace(dest)
            return image
        raise ValueError("no usable bitmap within the download limit")
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--rows", type=Path, help="local sample JSONL with split and row keys"
    )
    mode.add_argument(
        "--all", action="store_true", help="stream every pinned ViQuAE split"
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--limit", type=int, help="maximum saved images (default sample: 8)"
    )
    parser.add_argument(
        "--max-width", type=int, default=512, help="requested thumbnail width"
    )
    parser.add_argument(
        "--max-bytes", type=int, default=2_000_000, help="per-bitmap byte limit"
    )
    parser.add_argument(
        "--sleep", type=float, default=1.5, help="pause between Commons requests"
    )
    args = parser.parse_args(argv)
    limit = args.limit if args.limit is not None else (None if args.all else 8)
    if (
        (limit is not None and limit < 1)
        or min(args.max_width, args.max_bytes) < 1
        or args.sleep < 0
    ):
        parser.error("limits must be positive and sleep nonnegative")
    (args.out / "bitmaps").mkdir(parents=True, exist_ok=True)
    manifest_file = args.out / "manifest.json"
    manifest = (
        ri.load_manifest(manifest_file)
        if manifest_file.exists()
        else ri.RealImageManifest(source=DATASET, root=args.out)
    )
    if manifest.source != DATASET or set(manifest.images) - {POOL}:
        parser.error("--out must be a ViQuAE manifest directory")
    pool = manifest.images.setdefault(POOL, [])
    pool[:] = [
        img
        for img in pool
        if img.dataset_revision == REVISION
        and manifest.resolve(img).is_file()
        and ri.sha256_file(manifest.resolve(img)) == img.sha256
    ]
    seen = {img.title.casefold() for img in pool}
    checksums = {key for img in pool for key in (img.sha256, img.source_sha1) if key}
    skipped: Counter[str] = Counter()
    try:
        if limit is None or len(pool) < limit:
            for split, row in rows(args.rows):
                try:
                    title = commons_title(row["url"])
                    if title.casefold() in seen:
                        continue
                    seen.add(title.casefold())
                    time.sleep(args.sleep)
                    info = file_info(title, args.max_width)
                    if not info:
                        raise ValueError("Commons file unavailable")
                    if info.get("sha1") in checksums:
                        continue
                    image = acquire(split, row, info, args.out, args.max_bytes)
                except ri.ForbiddenImage:
                    skipped["licence_or_subject"] += 1
                    continue
                except (KeyError, ValueError) as exc:
                    skipped[str(exc)] += 1
                    continue
                except OSError as exc:
                    skipped[f"commons_{type(exc).__name__}"] += 1
                    print(f"{row.get('id')}: {exc}", file=sys.stderr)
                    if not pool:
                        raise
                    continue
                if image.sha256 in checksums:
                    manifest.resolve(image).unlink()
                    continue
                checksums.update(key for key in (image.sha256, image.source_sha1) if key)
                pool.append(image)
                print(f"{len(pool):>4} {image.title} ({image.licence})", flush=True)
                if len(pool) % 25 == 0:
                    manifest.skipped = dict(skipped)
                    ri.write_manifest(manifest, args.out)
                if limit is not None and len(pool) >= limit:
                    break
    finally:
        manifest.skipped = dict(skipped)
        ri.write_manifest(manifest, args.out)
    print(json.dumps({"images": len(pool), "skipped": skipped}, ensure_ascii=False))
    return 0 if pool else 1


if __name__ == "__main__":
    raise SystemExit(main())
