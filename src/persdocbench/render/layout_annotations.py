"""Read synthetic annotations from the same layout tree that produces the page."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

Box = tuple[float, float, float, float]
_OWNED = re.compile(r"(?:b\d+(?:-lead)?|decor-[a-z-]+|signature)$")
_TEXT_NORMALIZATION = str.maketrans(
    {"ي": "ی", "ى": "ی", "ك": "ک", "ـ": "", ",": "،", ";": "؛", "?": "؟"}
)


def normalized_persian(text: str) -> str:
    return unicodedata.normalize("NFC", text).translate(_TEXT_NORMALIZATION)


def _box(node: Any, *, border: bool = False) -> Box:
    if border:
        left, top = node.border_box_x(), node.border_box_y()
        width, height = node.border_width(), node.border_height()
    else:
        left, top, width, height = (
            node.position_x,
            node.position_y,
            node.width,
            node.height,
        )
    return float(left), float(top), float(left + width), float(top + height)


def _union(parts: Sequence[Box]) -> Box:
    return (
        min(part[0] for part in parts),
        min(part[1] for part in parts),
        max(part[2] for part in parts),
        max(part[3] for part in parts),
    )


def _direction(text: str) -> str:
    bidi = {unicodedata.bidirectional(char) for char in text}
    rtl = bool(bidi & {"AL", "R"})
    ltr = "L" in bidi
    return "mixed" if rtl and ltr else "rtl" if rtl else "ltr" if ltr else "unknown"


def _children(box: Any) -> Iterator[Any]:
    yield from box.all_children()


def _text_nodes(box: Any) -> Iterator[Any]:
    if hasattr(box, "text"):
        yield box
    else:
        for child in _children(box):
            yield from _text_nodes(child)


def _region_type(source: dict[str, Any], fallback: str = "paragraph") -> str:
    role = source.get("role")
    if role in {"letterhead", "running_head", "nav_header"}:
        return "header"
    if role in {"letter_footer", "footer", "fine_print"}:
        return "footer"
    kind = str(source.get("type") or fallback)
    if kind in {"field", "dialogue", "quote", "code"}:
        return "paragraph"
    return {"heading": "section_header", "subtitle": "section_header"}.get(kind, kind)


def read_layout(page: Any, content: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Return CSS-pixel boxes and logical Persian text prior to rasterisation."""
    sources = {f"b{index}": block for index, block in enumerate(content)}
    regions: dict[str, dict[str, Any]] = {}
    cells: dict[str, dict[str, Any]] = {}

    def region(key: str, kind: str | None = None) -> dict[str, Any]:
        source = sources.get(key.removesuffix("-lead"), {})
        return regions.setdefault(
            key,
            {
                "id": key,
                "type": kind or _region_type(source),
                "role": source.get("role"),
                "fragments": [],
                "lines": [],
                "images": [],
                "latex": source.get("latex") if source.get("type") == "formula" else None,
            },
        )

    def walk(box: Any, owner: str = "", cell: str = "") -> None:
        name = type(box).__name__
        element = getattr(box, "element", None)
        tag = getattr(box, "element_tag", None)
        owned = (element.get("id") or "") if element is not None else ""
        if _OWNED.fullmatch(owned) and owned != owner:
            owner = owned
            semantic = (
                owned.removeprefix("decor-")
                if owned.startswith("decor-") or owned == "signature"
                else None
            )
            current = region(owner, semantic)
            current["fragments"].append(_box(box, border=True))
        elif name == "BlockBox" and owner and owner == owned:
            current = region(owner)
            bounds = _box(box, border=True)
            if bounds not in current["fragments"]:
                current["fragments"].append(bounds)
        if owner and tag == "figcaption" and name == "BlockBox":
            owner += "-caption"
            region(owner, "caption")["fragments"].append(_box(box, border=True))
        if (
            owner
            and name == "TableCellBox"
            and element is not None
            and (position := element.get("data-cell"))
        ):
            row, column = (int(part) for part in position.split("-"))
            cell = f"{owner}-r{row:02d}-c{column:02d}"
            cells[cell] = {
                "id": cell,
                "table_id": owner,
                "row": row,
                "column": column,
                "rowspan": int(getattr(box, "rowspan", 1)),
                "colspan": int(getattr(box, "colspan", 1)),
                "is_header": tag == "th",
                "bbox": _box(box, border=True),
                "line_ids": [],
                "text": [],
            }
        if owner and name.endswith("ReplacedBox"):
            region(owner)["images"].append(_box(box, border=True))
        if owner and name == "LineBox":
            leaves = [leaf for leaf in _text_nodes(box) if getattr(leaf, "text", "")]
            raw = unicodedata.normalize(
                "NFC", "".join(leaf.text for leaf in leaves)
            ).strip()
            spans = [
                {"text_raw": leaf.text, "bbox": _box(leaf)}
                for leaf in leaves
                if leaf.width > 0 and leaf.height > 0
            ]
            if raw and spans:
                current = region(owner)
                line_id = f"{owner}-l{len(current['lines']) + 1:03d}"
                current["lines"].append(
                    {
                        "id": line_id,
                        "bbox": _union([span["bbox"] for span in spans]),
                        "text_raw": raw,
                        "text_normalized": normalized_persian(raw),
                        "direction": _direction(raw),
                        "spans": spans,
                    }
                )
                if cell:
                    cells[cell]["line_ids"].append(line_id)
                    cells[cell]["text"].append(raw)
        for child in _children(box):
            walk(child, owner, cell)

    walk(page._page_box)
    blocks: list[dict[str, Any]] = []
    for entry in regions.values():
        lines, images, fragments = (
            entry.pop(key) for key in ("lines", "images", "fragments")
        )
        layout_regions = images or [line["bbox"] for line in lines] or fragments
        if not layout_regions:
            continue
        raw = "\n".join(line["text_raw"] for line in lines)
        blocks.append(
            {
                **entry,
                "bbox": _union(layout_regions),
                "fragments": fragments or layout_regions,
                "lines": lines,
                "text_raw": raw,
                "text_normalized": normalized_persian(raw),
                "direction": _direction(raw),
                "ordinal": len(blocks),
            }
        )
    for member in cells.values():
        member["text_raw"] = "\n".join(member.pop("text"))
        member["text_normalized"] = normalized_persian(member["text_raw"])
    return {"blocks": blocks, "cells": list(cells.values())}


def _points(bounds: Sequence[float]) -> np.ndarray:
    left, top, right, bottom = bounds
    xs = np.linspace(left, right, 5)
    ys = np.linspace(top, bottom, 5)
    return np.array(
        [
            *((x, top) for x in xs),
            *((right, y) for y in ys[1:]),
            *((x, bottom) for x in xs[-2::-1]),
            *((left, y) for y in ys[-2:0:-1]),
        ]
    )


def _project(
    points: np.ndarray, effects: Sequence[dict[str, Any]], size: tuple[int, int]
) -> np.ndarray:
    width, height = size
    for effect in effects:
        if not effect["applied"]:
            continue
        params = effect["params"]
        name = effect["effect"]
        if name == "perspective_warp" and "output_from_source" in params:
            matrix = np.array(params["output_from_source"], dtype=float)
            homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
            points = homogeneous[:, :2] / homogeneous[:, 2:]
        elif name == "rotation":
            angle = math.radians(params["degrees"])
            cosine, sine = math.cos(angle), math.sin(angle)
            middle = np.array([width, height]) / 2
            points = (points - middle) @ np.array(
                [[cosine, -sine], [sine, cosine]]
            ) + middle
        elif name == "page_curl" and "phase_rad" in params:
            sign = -1 if params["direction"] == "left" else 1
            points[:, 0] += np.ceil(
                sign
                * params["amplitude_px"]
                * np.sin(2 * math.pi * points[:, 1] / height + params["phase_rad"])
            )
        elif name == "downscale":
            points = points * (np.array(params["size_after"]) / [width, height])
            width, height = params["size_after"]
    return points


def export_layout(
    layout: dict[str, Any],
    *,
    page_id: str,
    render_dpi: int,
    base_size: tuple[int, int],
    image: dict[str, Any],
    effects: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    scale = render_dpi / 96
    target = [image["width"], image["height"]]

    def convert(bounds: Sequence[float]) -> tuple[list[float], list[list[float]]]:
        points = _project(_points(bounds) * scale, effects, base_size)
        points = np.clip(points, [0, 0], target)
        left, top = np.min(points, axis=0)
        right, bottom = np.max(points, axis=0)
        return [
            round(float(value), 2) for value in (left, top, right, bottom)
        ], points.round(2).tolist()

    def geometry(item: dict[str, Any], *, outline: bool = True) -> dict[str, Any]:
        bbox, polygon = convert(item["bbox"])
        return {**item, "bbox": bbox, **({"polygon": polygon} if outline else {})}

    def on_page(item: dict[str, Any]) -> bool:
        left, top, right, bottom = item["bbox"]
        return bool(left < right and top < bottom)

    blocks: list[dict[str, Any]] = []
    line_order = 0
    for member in layout["blocks"]:
        block = geometry(member)
        if not on_page(block):
            continue
        block["fragments"] = [convert(fragment)[0] for fragment in member["fragments"]]
        lines = []
        for line in member["lines"]:
            projected = geometry(line)
            if on_page(projected):
                projected["reading_order"] = line_order
                projected["spans"] = [
                    geo
                    for span in line["spans"]
                    if on_page(geo := geometry(span, outline=False))
                ]
                lines.append(projected)
                line_order += 1
        block["lines"] = lines
        block["reading_order"] = len(blocks)
        block["review_status"] = "machine_proposed"
        blocks.append(block)
    line_ids = {line["id"] for member in blocks for line in member["lines"]}
    tables: dict[str, list[dict[str, Any]]] = {}
    for source in layout["cells"]:
        cell = geometry(source)
        if on_page(cell):
            cell["line_ids"] = [
                line_id for line_id in cell["line_ids"] if line_id in line_ids
            ]
            tables.setdefault(cell["table_id"], []).append(cell)
    return {
        "page_id": page_id,
        "coordinate_system": "pixel_top_left_xy",
        "image_sha256": image["sha256"],
        "image_size": target,
        "normalization_profile": "fa_L2",
        "annotation_provenance": {
            "source": "weasyprint_layout",
            "status": "machine_proposed",
            "capture_transform": bool(effects),
        },
        "blocks": blocks,
        "tables": [{"id": key, "cells": value} for key, value in tables.items()],
        "figures": [
            {"id": block["id"], "bbox": block["bbox"]}
            for block in blocks
            if block["type"] == "figure"
        ],
    }
