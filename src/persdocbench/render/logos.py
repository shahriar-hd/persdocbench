"""Place distinct, attributed PNG marks from a local TheSVG snapshot."""

from __future__ import annotations

import csv
import hashlib
import random
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image

from .real_images import sha256_file


@dataclass(frozen=True)
class Logo:
    asset_id: str
    path: Path
    source_url: str
    licence: str
    author: str
    pixel_sha256: str
    sha256: str = ""

    def credit(self) -> dict[str, str]:
        return {
            "asset_id": self.asset_id,
            "source_url": self.source_url,
            "licence": self.licence,
            "author": self.author,
            "sha256": self.sha256,
            "pixel_sha256": self.pixel_sha256,
            "collection": "glincker/thesvg",
        }


def assign_logos(
    root: Path, unit_ids: Iterable[str], *, seed: int, licences: Iterable[str]
) -> dict[str, Logo]:
    inventory = root / "logos.csv"
    attribution = root / "attribution.csv"
    if not inventory.is_file() or not attribution.is_file():
        return {}
    allowed = set(licences)
    with attribution.open(encoding="utf-8-sig", newline="") as handle:
        credits = {
            row["File_Name"]: row
            for row in csv.DictReader(handle)
            if row["File_Name"].startswith("png/")
        }
    candidates = []
    with inventory.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            path = (root / row["png_path"]).resolve()
            credit = credits.get(row["png_path"], {})
            if (
                path.parent != (root / "png").resolve()
                or path.suffix.lower() != ".png"
                or credit.get("License") != row["license"]
                or row["license"] not in allowed
                or not credit.get("Source", "").startswith(
                    "https://github.com/glincker/thesvg/blob/"
                )
                or not 0.67 <= float(row["aspect_ratio"]) <= 1.45
                or len(row["png_sha256"]) != 64
            ):
                continue
            candidates.append(
                Logo(
                    row["logo_id"],
                    path,
                    credit["Source"],
                    row["license"],
                    credit["Author"],
                    row["png_sha256"],
                )
            )
    random.Random(seed).shuffle(candidates)
    used: set[str] = set()
    picked = {}
    candidate_iter = iter(candidates)
    for unit_id in sorted(set(unit_ids)):
        for logo in candidate_iter:
            if logo.pixel_sha256 in used or logo.asset_id in used:
                continue
            try:
                with Image.open(logo.path) as bitmap:
                    if (
                        bitmap.format != "PNG"
                        or hashlib.sha256(bitmap.tobytes()).hexdigest()
                        != logo.pixel_sha256
                    ):
                        continue
                file_sha = sha256_file(logo.path)
            except (OSError, ValueError):
                continue
            used.update((logo.pixel_sha256, logo.asset_id))
            picked[unit_id] = replace(logo, sha256=file_sha)
            break
        else:
            break
    return picked
