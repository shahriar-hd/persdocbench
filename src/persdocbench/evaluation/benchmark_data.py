"""Resolve frozen preflight inputs for a workstation benchmark."""

from __future__ import annotations

import hashlib
import io
import json
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .pilot_data import file_sha256, inside, jsonl_rows, read_object


@dataclass
class Page:
    id: str
    document: str
    dataset: str
    condition: str
    image: Path | bytes
    image_sha256: str
    text: str
    size: tuple[int, int]
    annotation: dict[str, Any] = field(default_factory=dict)
    markdown: str | None = None
    questions: list[dict[str, Any]] = field(default_factory=list)
    strata: tuple[str, ...] = ()

    def open_image(self) -> Image.Image:
        data = self.image.read_bytes() if isinstance(self.image, Path) else self.image
        if digest(data) != self.image_sha256:
            raise ValueError(f"Frozen image changed for {self.id}")
        with Image.open(io.BytesIO(data)) as opened:
            return opened.convert("RGB")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def question_digest(question: dict[str, Any]) -> str:
    return digest(
        json.dumps(question, sort_keys=True, ensure_ascii=False).encode("utf-8")
    )


def reviewed_questions(
    labels: dict[str, dict[str, Any]],
    path: Path | None,
) -> dict[str, list[dict[str, Any]]]:
    if path is None:
        return {}
    originals = {
        item["question_id"]: (unit, item)
        for unit, row in labels.items()
        for item in row["questions"]
    }
    output: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    for approval in jsonl_rows(path):
        key = approval["question_id"]
        if key not in originals or key in seen:
            raise ValueError(f"Unknown or duplicate reviewed VQA item {key}")
        seen.add(key)
        unit, original = originals[key]
        if approval["question_sha256"] != question_digest(original):
            raise ValueError(f"Reviewed VQA item changed since audit: {key}")
        if (
            approval.get("review_status") not in {"human_reviewed", "adjudicated"}
            or approval.get("prompt_echo_passed") is not True
            or not approval.get("reviewer")
        ):
            raise ValueError(f"VQA item lacks review or prompt-echo check: {key}")
        output[unit].append(original)
    return dict(output)


def render_pages(
    report: dict[str, Any],
    limit: int | None,
    approvals: Path | None,
) -> list[Page]:
    root = Path(report["root"])
    recipes_path = root / "recipes.jsonl"
    manifest = root / "manifest.json"
    if (
        file_sha256(recipes_path) != report["recipes_sha256"]
        or file_sha256(manifest) != report["manifest_sha256"]
    ):
        raise ValueError("Frozen render manifest or recipes changed")
    labels_path = read_object(manifest).get("draft_labels")
    labels: dict[str, dict[str, Any]] = {}
    if labels_path:
        path = inside(root, labels_path)
        if file_sha256(path) != report["draft_labels_sha256"]:
            raise ValueError("Frozen render draft labels changed")
        labels = {item["unit_id"]: item for item in jsonl_rows(path)}
    verified = reviewed_questions(labels, approvals)
    recipes = list(jsonl_rows(recipes_path))
    units = set(sorted({recipe["unit_id"] for recipe in recipes})[:limit])
    sidecars: dict[str, str] = {}
    pages = []
    for recipe in recipes:
        unit = recipe["unit_id"]
        condition = recipe["condition"]
        sidecar = inside(root, recipe["annotation_file"])
        source = sidecar.read_bytes()
        sidecars[recipe["annotation_file"]] = digest(source)
        if unit not in units:
            continue
        annotation = json.loads(source)
        ordered = sorted(annotation["blocks"], key=lambda block: block["reading_order"])
        text = "\n".join(block["text_raw"] for block in ordered if block["text_raw"])
        image = recipe["image"]
        width, height = image["width"], image["height"]
        strata = [recipe["domain"]]
        if recipe.get("typography", {}).get("columns", 1) > 1:
            strata.append("multi-column")
        if any(block.get("direction") == "rtl" for block in ordered):
            strata.append("rtl")
        if annotation.get("tables") and any(
            block["type"] == "caption" for block in ordered
        ):
            strata.append("table-with-caption")
        pages.append(
            Page(
                id=annotation["page_id"],
                document=unit,
                dataset="render",
                condition=condition,
                image=inside(root, f"pages/{condition}/{image['file']}"),
                image_sha256=image["sha256"],
                text=text,
                size=(width, height),
                annotation=annotation,
                markdown=labels.get(unit, {}).get("markdown"),
                questions=verified.get(unit, []),
                strata=tuple(strata),
            )
        )
    if (
        digest(json.dumps(sidecars, sort_keys=True).encode("utf-8"))
        != report["sidecar_index_sha256"]
    ):
        raise ValueError("Frozen render sidecars changed")
    return pages


def persian_pixel_pages(report: dict[str, Any], limit: int | None) -> list[Page]:
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    root = Path(report["root"])
    chosen = report["sample"][:limit]
    by_shard: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for entry in chosen:
        by_shard[entry["shard"]][entry["row"]] = entry
    selected: dict[str, Page] = {}
    for shard, indexes in by_shard.items():
        with closing(pq.ParquetFile(inside(root, shard))) as parquet:
            offset = 0
            for group in range(parquet.num_row_groups):
                end = offset + parquet.metadata.row_group(group).num_rows
                found = [index for index in indexes if offset <= index < end]
                if found:
                    batch = parquet.read_row_group(group, columns=["text", "image"])
                    for index in found:
                        selection = indexes[index]
                        ref = batch["text"][index - offset].as_py()
                        cell = batch["image"][index - offset].as_py()
                        data = cell["bytes"] if isinstance(cell, dict) else cell
                        key = selection["sample_id"]
                        if (
                            digest(data) != selection["image_sha256"]
                            or digest(ref.encode("utf-8"))
                            != selection["reference_sha256"]
                        ):
                            raise ValueError(f"Frozen Persian Pixel row changed: {key}")
                        with Image.open(io.BytesIO(data)) as opened:
                            size = opened.size
                        selected[key] = Page(
                            key,
                            key,
                            "persian_pixel",
                            "page",
                            data,
                            selection["image_sha256"],
                            ref,
                            size,
                        )
                offset = end
    return [selected[entry["sample_id"]] for entry in chosen]
