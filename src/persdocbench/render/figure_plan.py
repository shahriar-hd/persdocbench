"""Place requested figures and reserve distinct photos across the render batch."""

from __future__ import annotations

import math
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from persdocbench.content.figures import (
    MULTI_FIGURE_DOMAINS,
    allowed_kinds,
    document_title,
    figure_kind,
)

from . import document_graphics, image_index, real_images


@dataclass(frozen=True)
class Placement:
    index: int
    image: real_images.RealImage | None = None
    path: Path | None = None
    graphic: document_graphics.Graphic | None = None
    score: float | None = None


def plan_figures(
    units: list[dict[str, Any]],
    *,
    target: int,
    seed: int,
    manifest: real_images.RealImageManifest | None,
    matches: dict[str, Any],
) -> dict[str, tuple[Placement, ...]]:
    if target <= 0:
        return {}
    ordered = sorted(units, key=lambda row: (zlib.crc32(f"{seed}|{row['unit_id']}".encode()), str(row["unit_id"])))
    cap = {str(row["unit_id"]): 3 if row.get("domain") in MULTI_FIGURE_DOMAINS else 1 for row in ordered}
    placements: dict[str, dict[int, Placement]] = defaultdict(dict)
    used: set[str] = set()
    valid_files: dict[str, Path | None] = {}
    slots: list[tuple[dict[str, Any], int]] = []
    ranked: list[tuple[float, str, int, str]] = []
    files: dict[str, real_images.RealImage] = {}

    def room(uid: str, slot: int, *, extras: bool) -> bool:
        current = placements.get(uid)
        if current:
            return extras and len(current) < cap[uid] and slot not in current
        return len(placements) < target and not extras

    def reserve(uid: str, slot: int, img: real_images.RealImage, score: float | None) -> bool:
        assert manifest is not None
        identity = {key for key in (img.identity, img.source_sha1, img.sha256) if key}
        if used & identity:
            return False
        if img.path not in valid_files:
            candidate_path = manifest.resolve(img)
            valid_files[img.path] = None
            try:
                if real_images.sha256_file(candidate_path) == img.sha256:
                    with Image.open(candidate_path) as bitmap:
                        bitmap.verify()
                    valid_files[img.path] = candidate_path
            except (OSError, ValueError):
                pass
        path = valid_files[img.path]
        if path is None:
            return False
        used.update(identity)
        placements[uid][slot] = Placement(slot, img, path, score=score)
        return True

    if manifest is not None:
        files = {image_index.image_key(img): img for pool in manifest.images.values() for img in pool}
        for row in ordered:
            domain = str(row.get("domain") or "")
            if "photo" not in allowed_kinds(domain):
                continue
            uid = str(row["unit_id"])
            queries = image_index.slot_queries(row)
            first_query = next(iter(queries), None)
            for index, block in enumerate(row.get("blocks") or []):
                if block.get("type") != "figure" or not (
                    figure_kind(block) == "photo" or (row.get("image_topic") and not block.get("figure_kind"))
                ):
                    continue
                slots.append((row, index))
                match = matches.get(f"{uid}:b{index}")
                if match is None and index == first_query:
                    match = matches.get(uid)
                query = queries.get(index)
                if not query or not match or match.get("query_sha256") != image_index.query_hash(query):
                    continue
                for hit in match.get("candidates") or []:
                    score = float(hit["score"])
                    if math.isfinite(score) and -1 <= score <= 1:
                        ranked.append((-score, uid, index, str(hit["image_key"])))
        ranked.sort()

    def place_photos(*, extras: bool) -> None:
        if manifest is None:
            return
        for negative, uid, index, key in ranked:
            if room(uid, index, extras=extras) and (img := files.get(key)):
                reserve(uid, index, img, -negative)
        for row, index in slots:
            uid = str(row["unit_id"])
            if not room(uid, index, extras=extras):
                continue
            domain = str(row.get("domain") or "")
            block = row["blocks"][index]
            context = f"{document_title(row)} {block.get('caption') or ''}"
            excluded = set(used)
            while img := real_images.pick_for_slot(
                manifest, domain, index=index, context=context,
                seed=zlib.crc32(uid.encode()), topic=row.get("image_topic"), excluded=excluded,
            ):
                if reserve(uid, index, img, None):
                    break
                excluded.add(img.identity)

    graphics = {str(row["unit_id"]): document_graphics.graphics_for_document(row) for row in ordered}
    for extras in (False, True):
        place_photos(extras=extras)
        for uid, figures in graphics.items():
            for index, graphic in figures:
                if room(uid, index, extras=extras):
                    placements[uid][index] = Placement(index, graphic=graphic)
    return {uid: tuple(slots[index] for index in sorted(slots)) for uid, slots in placements.items()}
