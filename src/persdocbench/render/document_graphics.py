"""Graphs and diagrams with data and labels taken from the document."""

from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from persdocbench.content.figures import allowed_kinds, figure_kind, is_billing_measure
from persdocbench.content.gates import find_echo

_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫٬−", "01234567890123456789.,-")
_PERSIAN = str.maketrans("0123456789.,", "۰۱۲۳۴۵۶۷۸۹٫٬")
_NUMBER = re.compile(
    r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?:\s*(?:\(([^\d()]{1,26})\)|([^\d\s/][^\d()]{0,25})))?"
)
_COLOURS = ("#175e83", "#b34b2e")
_INK = "#203447"
_RULE = "#d5e0e6"


@dataclass(frozen=True)
class Chart:
    kind: str
    labels: tuple[str, ...]
    series: tuple[tuple[str, tuple[float, ...]], ...]
    source_block: int
    note: str = ""


@dataclass(frozen=True)
class Flowchart:
    steps: tuple[str, ...]
    source_block: int
    layout: str = "vertical"
    shapes: tuple[str, ...] = ()
    edges: tuple[tuple[int, int, str], ...] = ()


Graphic = Chart | Flowchart


def _numbers(cells: list[str]) -> tuple[tuple[float, ...], str] | None:
    values = [_NUMBER.fullmatch(str(cell).strip().translate(_DIGITS)) for cell in cells]
    if any(m is None for m in values):
        return None
    units = {
        str(m.group(2) or m.group(3) or "").strip().replace("٪", "%").replace("درصد", "%")
        for m in values
        if m is not None
    }
    if len(units) != 1:
        return None
    parsed = tuple(float(m.group(1).replace(",", "")) for m in values if m is not None)
    if not all(math.isfinite(val) for val in parsed):
        return None
    return parsed, units.pop()


def table_chart(block: dict[str, Any], source: int, *, kind: str) -> Chart | None:
    header = [str(cell).strip() for cell in block.get("header") or []]
    rows = (block.get("rows") or [])[:5]
    if len(header) < 2 or len(rows) < 2 or any(len(row) != len(header) for row in rows):
        return None
    labels = tuple(str(row[0]).strip() for row in rows)
    if not all(labels) or len(set(labels)) != len(labels):
        return None
    if is_billing_measure(" ".join([*header, *labels, str(block.get("caption") or "")])):
        return None
    # A unit column describes each row. Mixed-unit measurements share no axis.
    unit_col = next((i for i, name in enumerate(header) if name.startswith("واحد")), None)
    units = {str(row[unit_col]).strip() for row in rows} if unit_col is not None else {""}
    if len(units) != 1:
        return None
    unit = units.pop()
    series: list[tuple[str, tuple[float, ...]]] = []
    for i in range(1, len(header)):
        name = header[i]
        if i == unit_col or not name or name.startswith(("ردیف", "کد", "شماره", "تاریخ")):
            continue
        result = _numbers([row[i] for row in rows])
        if result is None:
            continue
        values, cell_unit = result
        if kind != "line" and len(set(values)) < 2:
            continue
        if unit or cell_unit:
            suffix = unit or cell_unit
            if suffix not in name:
                name = f"{name} ({suffix})"
        if name.startswith("اندازه (") and block.get("caption"):
            measure = re.sub(r"^جدول\s*[\d۰-۹]*\s*[:：]\s*", "", str(block["caption"]))
            measure = re.sub(r"^(?:روند\s+)?(?:فرضی\s+)?(?:اندازه‌گیری\s+)?", "", measure)
            label = f"{measure} ({unit or cell_unit})" if unit or cell_unit else measure
            name = label if measure and "فرضی" not in header[i] else f"{label} · فرضی"
        series.append((name, values))
        # The declared two-series figure shares a unit. Arbitrary numeric columns
        # from a table may represent different quantities, so use a single column.
        if block.get("type") != "figure" or len(series) == 2:
            break
    if not series:
        return None
    return Chart(kind, labels, tuple(series), source, str(block.get("label") or ""))


def diagram_from_block(block: dict[str, Any], index: int) -> Flowchart | None:
    raw = block.get("diagram")
    if not isinstance(raw, dict):
        steps = tuple(dict.fromkeys(str(step).strip() for step in block.get("items") or []))
        if 2 <= len(steps) <= 5 and all(1 <= len(step) <= 100 and not find_echo(step) for step in steps):
            layout = ("vertical", "horizontal")[zlib.crc32("|".join(steps).encode()) % 2]
            return Flowchart(steps, index, layout=layout)
        return None
    nodes, edges = raw.get("nodes"), raw.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return None
    if not 2 <= len(nodes) <= 6 or not 1 <= len(edges) <= 9:
        return None
    lookup: dict[str, int] = {}
    labels: list[str] = []
    shapes: list[str] = []
    for node in nodes:
        if not isinstance(node, dict):
            return None
        name = str(node.get("id") or "")
        label = str(node.get("label") or "").strip()
        if name in lookup or not re.fullmatch(r"[\w-]{1,16}", name) or not 1 <= len(label) <= 48 or find_echo(label):
            return None
        lookup[name] = len(labels)
        labels.append(label)
        shape = str(node.get("shape") or "round")
        shapes.append(shape if shape in {"box", "round", "ellipse", "diamond"} else "round")
    links: list[tuple[int, int, str]] = []
    for edge in edges:
        if not isinstance(edge, dict):
            return None
        start, end = (lookup.get(str(edge.get(key))) for key in ("from", "to"))
        if start is None or end is None or start == end:
            return None
        label = str(edge.get("label") or "").strip()
        if len(label) > 22 or find_echo(label):
            return None
        links.append((start, end, label))
    if len({node for start, end, _ in links for node in (start, end)}) != len(labels):
        return None
    layout = str(raw.get("layout") or "vertical")
    if layout not in {"vertical", "horizontal", "branch", "cycle"}:
        return None
    return Flowchart(tuple(labels), index, layout, tuple(shapes), tuple(links))


def graphics_for_document(record: dict[str, Any]) -> list[tuple[int, Graphic]]:
    allowed = allowed_kinds(str(record.get("domain") or ""))
    blocks = record.get("blocks") or []
    graphics: list[tuple[int, Graphic]] = []
    for index, block in enumerate(blocks):
        if block.get("type") != "figure" or (kind := figure_kind(block)) not in allowed:
            continue
        if is_billing_measure(str(block.get("caption") or "")):
            continue
        if kind in ("bar", "line"):
            tables = [
                (abs(j - index), j, table)
                for j, table in enumerate(blocks)
                if table.get("type") == "table" and table.get("role") == "chart_data"
                and abs(j - index) <= 2
            ]
            for source, data in [(index, block), *((j, table) for _, j, table in sorted(tables))]:
                if chart := table_chart(data, source, kind=kind):
                    graphics.append((index, chart))
                    break
        elif (kind in ("diagram", "flowchart") and (diagram := diagram_from_block(block, index))
              and not is_billing_measure(" ".join(diagram.steps))):
            graphics.append((index, diagram))
    return graphics


def for_document(record: dict[str, Any]) -> tuple[int, Graphic] | None:
    return next(iter(graphics_for_document(record)), None)


def _diagram_centres(layout: str, count: int) -> tuple[list[tuple[float, float]], float, float]:
    if layout == "cycle":
        angles = [2 * math.pi * index / count for index in range(count)]
        return [(0.5 + 0.34 * math.sin(a), 0.5 - 0.33 * math.cos(a)) for a in angles], 0.26, 0.19
    if layout == "branch":
        leaves = count - 1
        return [(0.5, 0.21), *[(1 - (index + 0.5) / leaves, 0.76) for index in range(leaves)]], min(0.37, 0.89 / leaves), 0.29
    if layout == "horizontal":
        return [(1 - (index + 0.5) / count, 0.50) for index in range(count)], 0.84 / count, 0.47
    return [(0.50, (index + 0.5) / count) for index in range(count)], 0.76, 0.70 / count


def _draw_diagram(graphic: Flowchart, font_path: str, width: int, height: int) -> Image.Image:
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    count = len(graphic.steps)
    positions, size_x, size_y = _diagram_centres(graphic.layout, count)
    centres = [(x * width, y * height) for x, y in positions]
    half_w, half_h = size_x * width / 2, size_y * height / 2
    palettes = (
        ("#e7f2fb", "#235b81", "#e9eef1"), ("#ebf3e8", "#3d674c", "#fbf0cf"),
        ("#f1eafd", "#634987", "#fce9ef"), ("#fceadf", "#89472e", "#fff6dc"),
    )
    shade, ink, alternate = palettes[zlib.crc32("|".join(graphic.steps).encode()) % len(palettes)]
    pen = max(2, round(min(width, height) / 175))
    links = graphic.edges or tuple((index, index + 1, "") for index in range(count - 1))
    edge_font = ImageFont.truetype(font_path, max(12, round(min(width, height) * 0.042)))
    for start, end, label in links:
        x0, y0 = centres[start]
        x1, y1 = centres[end]
        dx, dy = x1 - x0, y1 - y0
        offset = 1 / max(abs(dx) / half_w, abs(dy) / half_h)
        tail = (x0 + dx * offset, y0 + dy * offset)
        tip = (x1 - dx * offset, y1 - dy * offset)
        draw.line((tail, tip), fill=ink, width=pen)
        angle = math.atan2(dy, dx)
        draw.polygon([tip, *[(tip[0] - 4 * pen * math.cos(angle + wing), tip[1] - 4 * pen * math.sin(angle + wing)) for wing in (-0.5, 0.5)]], fill=ink)
        if label:
            point = ((tail[0] + tip[0]) / 2, (tail[1] + tip[1]) / 2 - pen * 2)
            bounds = draw.textbbox(point, label, font=edge_font, anchor="mm", direction="rtl")
            draw.rectangle(bounds, fill="white")
            draw.text(point, label, font=edge_font, fill=ink, anchor="mm", direction="rtl")
    shape_names = graphic.shapes or ("round",) * count
    for index, (label, shape, (cx, cy)) in enumerate(zip(graphic.steps, shape_names, centres, strict=True)):
        bounds = (cx - half_w, cy - half_h, cx + half_w, cy + half_h)
        fill = alternate if index % 2 else shade
        if shape == "ellipse":
            draw.ellipse(bounds, fill=fill, outline=ink, width=pen)
        elif shape == "diamond":
            draw.polygon([(cx, cy - half_h), (cx + half_w, cy), (cx, cy + half_h), (cx - half_w, cy)], fill=fill, outline=ink, width=pen)
        else:
            draw.rounded_rectangle(bounds, radius=half_h * 0.24 if shape == "round" else 0, fill=fill, outline=ink, width=pen)
        font_size = max(11, int(min(half_h * 0.64, width * 0.045)))
        room = half_w * (1.10 if shape == "diamond" else 1.65)
        words = label.split()
        middle = min(range(1, len(words)), key=lambda pos: abs(len(" ".join(words[:pos])) - len(" ".join(words[pos:]))), default=0)
        font = ImageFont.truetype(font_path, font_size)
        lines = [label] if not middle or draw.textlength(label, font=font, direction="rtl") <= room else [" ".join(words[:middle]), " ".join(words[middle:])]
        while font_size > 8 and max(draw.textlength(line, font=font, direction="rtl") for line in lines) > room:
            font_size -= 1
            font = ImageFont.truetype(font_path, font_size)
        draw.multiline_text((cx, cy), "\n".join(lines), font=font, fill=ink, anchor="mm", align="center", direction="rtl", spacing=2)
    return image


def draw_graphic(
    graphic: Graphic, font_path: str, width: int, height: int
) -> Image.Image:
    if isinstance(graphic, Flowchart):
        return _draw_diagram(graphic, font_path, width, height)
    image = Image.new("RGB", (width, height), "#f7fbfd")
    draw = ImageDraw.Draw(image)
    scale = min(width / 900, height / 530)
    font = ImageFont.truetype(font_path, max(13, round(40 * scale)))
    small = ImageFont.truetype(font_path, max(11, round(33 * scale)))

    def write(
        point: tuple[float, float],
        label: str,
        *,
        anchor: str = "mm",
        colour: str = _INK,
        compact: bool = False,
    ) -> None:
        draw.text(
            point,
            label,
            font=small if compact else font,
            anchor=anchor,
            fill=colour,
            direction="rtl",
        )

    def fit(text: str, room: float, *, compact: bool = False) -> str:
        face = small if compact else font
        if draw.textlength(text, font=face) <= room:
            return text
        while text and draw.textlength(text + "…", font=face) > room:
            text = text[:-1]
        return text.rstrip() + "…"

    def num(value: float) -> str:
        if value.is_integer():
            return f"{value:,.0f}".translate(_PERSIAN)
        return f"{value:,.4f}".rstrip("0").rstrip(".").translate(_PERSIAN)

    if graphic.note:
        write((width / 2, 0.085 * height), fit(graphic.note, 0.9 * width))
    all_values = [val for _, series in graphic.series for val in series]
    low, high = min(0.0, *all_values), max(0.0, *all_values)
    span = (high - low) or 1.0
    if graphic.kind == "line":
        left, right = width * 0.16, width * 0.95
        top, bottom = height * (0.28 if graphic.note else 0.20), height * 0.83
        for fraction in np.linspace(0, 1, 5):
            y = bottom - fraction * (bottom - top)
            draw.line((left, y, right, y), fill=_RULE, width=2)
            write(
                (left - 8 * scale, y),
                num(low + span * fraction),
                anchor="rm",
                compact=True,
            )
        xs = np.linspace(left + 15 * scale, right - 15 * scale, len(graphic.labels))
        for tick, label in zip(xs, graphic.labels, strict=True):
            write(
                (float(tick), height * 0.91),
                fit(label, width / len(xs) * 0.73, compact=True),
                compact=True,
            )
        for j, (name, values) in enumerate(graphic.series):
            colour = _COLOURS[j]
            points = [
                (float(x), bottom - (v - low) / span * (bottom - top))
                for x, v in zip(xs, values, strict=True)
            ]
            draw.line(points, fill=colour, width=max(3, round(7 * scale)))
            radius = max(3, 7 * scale)
            for x, point_y in points:
                draw.ellipse(
                    (x - radius, point_y - radius, x + radius, point_y + radius), fill=colour
                )
            legend_width = width / len(graphic.series)
            write(
                ((j + 0.5) * legend_width, height * (0.18 if graphic.note else 0.09)),
                fit(name, 0.9 * legend_width, compact=True),
                colour=colour,
                compact=True,
            )
        return image

    name, values = graphic.series[0]
    divisor = 1.0
    if max(abs(v) for v in values) >= 10_000_000 and ("ریال" in name or "تومان" in name):
        divisor = 1_000_000.0
        name = name.replace("ریال", "میلیون ریال").replace("تومان", "میلیون تومان")
    write((width / 2, height * (0.20 if graphic.note else 0.10)), fit(name, width * 0.92))
    left, right = width * 0.19, width * 0.65
    zero = left - low / span * (right - left)
    y0 = 0.31 if graphic.note else 0.23
    gap = height * (0.95 - y0) / len(values)
    for i, (label, value) in enumerate(zip(graphic.labels, values, strict=True)):
        bar_y = height * y0 + (i + 0.5) * gap
        end = left + (value - low) / span * (right - left)
        draw.line((left, bar_y, right, bar_y), fill=_RULE, width=max(2, round(gap * 0.32)))
        draw.line((zero, bar_y, end, bar_y), fill=_COLOURS[0], width=max(2, round(gap * 0.32)))
        write((left - width * 0.02, bar_y), num(value / divisor), anchor="rm", compact=True)
        write(
            (width * 0.96, bar_y),
            fit(label, width * 0.29, compact=True),
            anchor="rm",
            compact=True,
        )
    return image
