#!/usr/bin/env python
"""Render Gate-4 pages: HTML -> one-page PDF -> P0/P1a/P1b images + recipes.

This is the Gate-4 replacement for the placeholder renderer in
``scripts/render_samples.py``. For every unit it

1. builds the page from the unit's structured blocks using
   :mod:`persdocbench.render.templates` (role -> CSS class, never role text);
2. fills every image slot -- with a real, attributed image from a
   :mod:`persdocbench.render.real_images` manifest when one was sourced for that
   slot, otherwise with a generated illustration from
   :mod:`persdocbench.render.figures`, and otherwise with nothing at all. The
   recipe records which of the three it was (``real_source`` /
   ``generated_illustration`` / ``none``) because a sourced photograph and a drawn
   stand-in are not the same evidence (D40, D69/A4);
3. fits the content onto exactly one page (D45) by walking a bounded
   typographic ladder -- content is never truncated;
4. rasterises at the configured DPI and applies the configured degradation
   profile for each requested condition (:mod:`persdocbench.render.augment`);
5. validates the image (size, DPI, not blank, ink plausible) and writes a
   provenance recipe per image (:mod:`persdocbench.render.recipe`).

What it does not do: it never writes a page whose render config is still
``status: proposed`` unless ``--allow-proposed`` is passed explicitly, because a
gallery for approval and a corpus for a benchmark are not the same thing.

Example (Gate-4 review gallery):

    uv run --python .venv/bin/python scripts/render_pages.py \\
        --run data/interim/gen/merged-corpus3-20261121T181105Z \\
        --per-domain 3 --conditions P0,P1a,P1b --seed 7 --allow-proposed \\
        --out artifacts/render/2026-11-22_gallery
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import UTC, datetime
from functools import cache, partial
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fitz  # noqa: E402  (PyMuPDF: rasterise + box extraction, render extra)
import numpy as np  # noqa: E402
import weasyprint  # noqa: E402  (render extra)
import yaml  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from persdocbench.content.blocks import flatten_markdown, page_words  # noqa: E402
from persdocbench.content.figures import PLACEMENTS, REFILL_DOMAINS, printed_caption  # noqa: E402
from persdocbench.content.formulas import latex_fragment  # noqa: E402
from persdocbench.content.questions import (  # noqa: E402
    combine_questions,
    make_question,
    model_questions_for,
    typed_questions,
    visible_fragments,
)
from persdocbench.content.runs import run_records  # noqa: E402
from persdocbench.render import assets as ast  # noqa: E402
from persdocbench.render import augment as aug  # noqa: E402
from persdocbench.render import designs, fit, logos, stationery  # noqa: E402
from persdocbench.render import fonts as fnt  # noqa: E402
from persdocbench.render import layout_annotations as labels  # noqa: E402
from persdocbench.render import real_images as ri  # noqa: E402
from persdocbench.render import recipe as rc  # noqa: E402
from persdocbench.render import style as sty  # noqa: E402
from persdocbench.render import templates as tpl  # noqa: E402
from persdocbench.render.document_graphics import Chart, draw_graphic  # noqa: E402
from persdocbench.render.figure_plan import Placement, plan_figures  # noqa: E402


def config_path() -> Path:
    return ROOT / "configs/content/rendering_v1.yaml"


# The Gate-2 benchmark config is read for one thing only: the layout-family target the
# realised cross-tab is reported against. It is not an input to how a page is rendered.
BENCHMARK_CONFIG = ROOT / "configs/benchmark/benchmark_v1.yaml"
REGISTER_CONFIG = ROOT / "configs/content/register_v1.yaml"


def load_config() -> dict:
    return yaml.safe_load(config_path().read_text(encoding="utf-8"))


@cache
def installed_family_file(family: str) -> str | None:
    """Resolve only an actual match, since fontconfig also returns generic fallbacks."""
    try:
        result = subprocess.run(
            ["fc-match", "-f", "%{family}\n%{file}", family],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    name, _, path = result.stdout.partition("\n")
    return path if family.casefold() in {n.casefold() for n in name.split(",")} else None


# --------------------------------------------------------------------------- #
# per-unit choices, all seeded
# --------------------------------------------------------------------------- #
def _rng_for(salt: str, unit_id: str, seed: int) -> np.random.Generator:
    """A stream keyed by ``(salt, unit_id, seed)``, the same way ``render.augment`` does it.

    Never Python's ``hash()``: it is salted per process, so a font or a page size would
    change between two runs of the same command and the render would not be auditable.
    """
    return np.random.default_rng([int(seed), zlib.crc32(f"{salt}|{unit_id}".encode())])


def _size_choices(fixed: dict) -> list[str]:
    return [str(k) for k in fixed["page_sizes"]]


def _size_weights(fixed: dict) -> list[float]:
    return [float(v) for v in fixed["page_sizes"].values()]


# --------------------------------------------------------------------------- #
# page building
# --------------------------------------------------------------------------- #
def figure_display(
    block: dict[str, Any], *, size: str, margin_cm: float, font_pt: float,
    columns: int, scale: float, aspect: float, src: str, domain: str, seed: int,
    design: dict[str, Any] | None = None, border: bool = False,
) -> tuple[tpl.FigureDisplay, dict[str, Any]]:
    low, high = tpl.MULTI_COLUMN_FIGURE_PCT if columns > 1 else tpl.SINGLE_COLUMN_FIGURE_PCT
    rng = np.random.default_rng(seed)
    percent = float(np.clip(rng.uniform(low + 2, high) * scale, low, high))
    page_width, _ = tpl.page_dimensions_pt(size)
    working_width = page_width - 2 * margin_cm / 2.54 * 72 - (27 if border else 0)
    column_width = (working_width - (columns - 1) * 1.2 * font_pt) / columns
    requested = str(block.get("placement") or "inline")
    placement = requested if requested in PLACEMENTS else "inline"
    side = str(rng.choice(["right", "left", "center"]))
    if placement in {"square", "tight", "through"}:
        side = str(rng.choice(["right", "left"]))
        if columns > 1:
            placement = "top_bottom"
    layout = (design or {}).get("layout")
    if domain in {"poster", "website"}:
        placement, side = "inline", "center"
        percent = min(96.0, 71.0 * scale)
        split = float(str((design or {}).get("hero-width") or "44%").rstrip("%")) / 100
        if layout in {"web-product", "web-reverse"}:
            column_width = (working_width - 43) * split
            percent = 95.0
        elif layout == "web-sidebar":
            column_width = (working_width - 9) * 0.75 - 28
        elif domain == "website":
            column_width = working_width - 28
        elif layout == "poster-art-split":
            column_width = (working_width - 14) * split
            percent = 95.0
        elif layout == "poster-frame":
            column_width = working_width - 26
    max_height = tpl.figure_max_height_pt(size, margin_cm) * (0.88 if columns > 1 else 1.0)
    width = max(1.0, min(column_width * percent / 100, max_height * aspect))
    caption = printed_caption(block, domain)
    return (
        tpl.FigureDisplay(src, width, placement, side, caption),
        {"placement_requested": requested, "placement": placement, "side": side,
         "width_pct": round(width / max(1.0, column_width) * 100, 2),
         "width_pt": round(width, 2), "aspect_ratio": round(aspect, 4),
         "caption_visible": bool(caption),
         "wrap_geometry": "rectangle" if placement in {"square", "tight", "through"} else None},
    )


def formula_image(latex: str, path: Path) -> tuple[int, int] | None:
    if not latex:
        return None
    if not path.is_file():
        from matplotlib.font_manager import FontProperties
        from matplotlib.mathtext import math_to_image

        try:
            math_to_image(f"${latex}$", str(path), prop=FontProperties(size=16), dpi=240, color="#111111")
        except ValueError:
            path.unlink(missing_ok=True)
            return None
    with Image.open(path) as image:
        return image.size


def build_page(
    rec: dict,
    *,
    out_dir: Path,
    unit_id: str,
    size: str,
    template: str,
    family: str,
    font_pt: float,
    margin_cm: float,
    domain: str,
    style: dict[str, Any] | None = None,
    design: dict[str, Any] | None = None,
    figure_scale: float = 1.0,
    leading: float = 1.55,
    signature_src: str | None = None,
    signature_width_pct: float = 22.0,
    placements: tuple[Placement, ...] = (),
) -> tuple[str, dict[str, int], dict[str, Any]]:
    """Return ``(html_document, render_counts, figure_report)``.

    ``figure_report`` says what actually went into the figure slots -- a drawn
    illustration, a real attributed image, or nothing -- because a page that draws a
    stand-in and a page that shows a sourced photograph are different evidence and
    the recipe must not describe them with one word (D40, D69/A4).
    """
    fig_dir = out_dir / "assets" / unit_id
    report: dict[str, Any] = {
        "slots": 0,
        "generated": 0,
        "real": 0,
        "placeholder": 0,
        "kinds": [],
        "credits": [],
        "placed_sha256": {},
        "details": [],
        "formulas": [],
    }

    blocks = list(rec.get("blocks") or [])
    block_index = {id(block): index for index, block in enumerate(blocks)}
    selected = {item.index: item for item in placements}
    columns = int((style or {}).get("columns") or 1)

    def figure_src(block: dict) -> tpl.FigureDisplay | None:
        report["slots"] += 1
        index = block_index[id(block)]
        if (placement := selected.get(index)) is None:
            report["placeholder"] += 1
            report["kinds"].append("none")
            return None
        fig_dir.mkdir(parents=True, exist_ok=True)
        detail: dict[str, Any] = {"block_id": f"b{index}"}
        if placement.image is not None and placement.path is not None:
            img = placement.image
            path = fig_dir / f"figure-{index}-{img.sha256[:12]}.png"
            try:
                if not path.is_file():
                    with Image.open(placement.path) as original:
                        handle = ImageOps.exif_transpose(original).convert("RGB")
                        handle.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
                        handle.save(path, "PNG")
            except (OSError, ValueError):
                report["placeholder"] += 1
                report["kinds"].append("none")
                return None
            report["real"] += 1
            report["kinds"].append("real_source")
            report["credits"].append(img)
            report["placed_sha256"][img.path] = ri.sha256_file(path)
            detail.update(kind="photo", match_score=placement.score, source_sha256=img.sha256,
                          visible_object_fa=img.visible_object_fa if img.subject_verified_by else "")
        elif graphic := placement.graphic:
            font_path = installed_family_file("Vazirmatn") or installed_family_file(family)
            if font_path is None:
                report["placeholder"] += 1
                report["kinds"].append("none")
                return None
            default_shape = "portrait" if not isinstance(graphic, Chart) and graphic.layout == "vertical" else "landscape"
            shape = str(block.get("aspect") or default_shape)
            height = {"portrait": 970, "square": 840, "landscape": 540}.get(shape, 540)
            asset_id = aug.sha256_bytes(repr((graphic, height, font_path)).encode())[:12]
            path = fig_dir / f"figure-{index}-{asset_id}.png"
            if not path.is_file():
                draw_graphic(graphic, font_path, 900, height).save(path)
            report["generated"] += 1
            kind = graphic.kind if isinstance(graphic, Chart) else str(block.get("figure_kind") or "diagram")
            report["kinds"].append(kind)
            detail.update(kind=kind, data=asdict(graphic))
        else:
            return None
        with Image.open(path) as handle:
            aspect = handle.width / handle.height
        display, geometry = figure_display(
            block, size=size, margin_cm=margin_cm, font_pt=font_pt, columns=columns,
            scale=figure_scale, aspect=aspect, src=f"assets/{unit_id}/{path.name}",
            domain=domain, seed=zlib.crc32(f"{unit_id}|{index}".encode()),
            design=design, border=bool((style or {}).get("border_css")),
        )
        report["details"].append({**detail, **geometry})
        return display

    def formula_src(block: dict) -> tuple[str, float] | None:
        index = block_index[id(block)]
        fig_dir.mkdir(parents=True, exist_ok=True)
        latex = latex_fragment(block.get("latex"))
        formula_id = aug.sha256_bytes(latex.encode())[:12]
        path = fig_dir / f"formula-{index}-{formula_id}.png"
        if drawing := formula_image(latex, path):
            report["formulas"].append({"block_id": f"b{index}", "latex": latex})
            return f"assets/{unit_id}/{path.name}", (drawing[0] * 72 / 240) * font_pt / 11
        report.setdefault("invalid_formulas", []).append(f"b{index}")
        return None

    # `block_ids` writes a stable id per content block: Gate-5's ground truth is derived
    # from the layout tree, and the id is what ties a box back to the block it came from.
    body, counts = tpl.render_blocks(
        blocks, figure_src=figure_src, formula_src=formula_src,
        block_ids=True, template=template, design=design,
        omit_missing_figures=True,
    )
    if signature_src:
        # A signature is page furniture: it is placed at the foot of the sheet, carries no
        # text box, and is recorded in the recipe so the page's provenance is complete.
        body = body + tpl.signature_html(
            signature_src, width_pct=signature_width_pct, alt=""
        )
        counts["signature"] = 1
    css = tpl.page_css(
        size=size,
        margin_cm=margin_cm,
        font_pt=font_pt,
        family=family,
        template=template,
        style=style,
        design=design,
        leading=leading,
    )
    doc = tpl.document_html(body, css=css, title=unit_id)
    report["files"] = report["real"] + report["generated"]
    report["rendered"] = counts.get("figure", 0)
    report["source"] = figure_source_label(report)
    if report["credits"]:
        sidecar = ri.attribution_sidecar(
            list(report["credits"]),
            unit_id=unit_id,
            placed_sha256=dict(report["placed_sha256"]),
        )
        (fig_dir / "figure_attribution.json").write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        report["attribution_file"] = f"assets/{unit_id}/figure_attribution.json"
    return doc, counts, report


def figure_source_label(report: dict[str, Any]) -> str:
    """One word for what the figure slots of a page actually hold.

    ``generated_illustration`` and ``real_source`` are not interchangeable, and a page
    that holds both is neither: it is ``mixed``. Reporting ``mixed`` as
    ``generated_illustration`` would tell a later reader that a sourced photograph was
    drawn, which is the one thing this field exists to prevent.
    """
    generated = int(report.get("generated") or 0)
    real = int(report.get("real") or 0)
    if real and generated:
        return "mixed"
    if real:
        return "real_source"
    if generated:
        return "generated_illustration"
    return "none"


# --------------------------------------------------------------------------- #
# PDF -> PNG with a one-page fit ladder (D45)
# --------------------------------------------------------------------------- #
def _render_pdf(doc: str, base_url: Path) -> tuple[bytes, Any]:
    result = weasyprint.HTML(string=doc, base_url=str(base_url)).render()
    return result.write_pdf(), result.pages[0]


def occupancy(page: fitz.Page, margin_cm: float, columns: int, visuals: list[tuple[float, ...]]) -> tuple[float, float]:
    """Measure vertical content use per text column in the PDF."""
    margin = margin_cm * 72 / 2.54
    width, height = page.rect.width, page.rect.height
    lane_width = max(1.0, (width - 2 * margin) / columns)
    working_height = max(1.0, height - 2 * margin)
    boxes = [block[:4] for block in page.get_text("blocks") if block[6] == 0 and block[4].strip()]
    boxes.extend(visuals)
    total = 0.0
    for lane in range(columns):
        start, end = margin + lane * lane_width, margin + (lane + 1) * lane_width
        intervals = sorted(
            (max(margin, y0 - 1.8), min(height - margin, y1 + 1.8))
            for x0, y0, x1, y1 in boxes
            if min(x1, end) - max(x0, start) > min(12.0, lane_width * 0.16)
            and y1 > margin and y0 < height - margin
        )
        previous = margin
        for lo, hi in intervals:
            total += max(0.0, hi - max(lo, previous))
            previous = max(previous, hi)
    return float(np.clip(total / (working_height * columns), 0, 1)), min(height, max((box[3] for box in boxes), default=margin))


def measured_page_pt(pdf: bytes) -> tuple[float, float]:
    """The actual page box of a rendered PDF, in points.

    This is the measurement A2 was missing: the recipe recorded the page size the render
    *asked for*, and nothing ever read the page the PDF actually has, so an invalid
    ``@page`` rule left every page A4 while every recipe claimed otherwise.
    """
    with fitz.open(stream=pdf, filetype="pdf") as handle:
        rect = handle[0].rect
    return round(float(rect.width), 2), round(float(rect.height), 2)


def fit_one_page(
    rec: dict,
    *,
    out_dir: Path,
    unit_id: str,
    base_url: Path,
    page_opts: dict[str, Any],
    placements: tuple[Placement, ...] = (),
) -> tuple[bytes, dict[str, Any], dict[str, int], dict[str, Any]]:
    """Walk the ladder until the document occupies exactly one page.

    Returns ``(pdf_bytes, geometry, counts, figure_report)``, where ``geometry`` carries the
    nominal size, the rung reached and whether the size was promoted, so the caller
    records a measurement rather than an intention.
    """
    nominal = str(page_opts.get("size") or "A4_portrait")
    opts = dict(page_opts)
    # The ladder's third element is the fit pressure; the page style's scale is the drawn
    # size of *this* page's figure. They compose (a small figure on a cramped page is
    # smaller still), which is why the recipe records the product, not either input.
    style_scale = float(opts.pop("style_figure_scale", 1.0))
    margin_scale = float(opts.pop("margin_scale", 1.0))
    height_growth = float(opts.pop("height_growth", 1.0))
    minimum_fill = float(opts.pop("minimum_fill", 0.60))
    columns = int(opts.get("style", {}).get("columns") or 1)
    flexible_height = bool(opts.pop("compact_canvas", False))
    promotion = None
    if height_growth > 1:
        width, height = tpl.page_dimensions_pt(nominal)
        promotion = {}
        current = nominal
        for _ in range(fit.MAX_SIZE_PROMOTIONS):
            height *= height_growth
            grown = f"{width:g}x{height:g}pt"
            promotion[current] = grown
            current = grown
    plan = fit.fit_plan(nominal, promotion=promotion)
    first_spill = 0
    last = b""
    render_errors: list[str] = []
    counts: dict[str, int] = {}
    fig_report: dict[str, Any] = {
        "slots": 0,
        "generated": 0,
        "real": 0,
        "placeholder": 0,
        "kinds": [],
        "credits": [],
        "source": "none",
    }
    attempts = 0
    reached: tuple[str, float, float, float] = (
        nominal,
        fit.FIT_LADDER[-1][0],
        fit.FIT_LADDER[-1][1],
        fit.FIT_LADDER[-1][2],
    )
    def attempt(size: str, font_pt: float, margin_cm: float, scale: float, leading: float) -> tuple[bytes, int, float, dict, dict]:
        try:
            doc, rendered, report = build_page(
                rec, out_dir=out_dir, unit_id=unit_id, font_pt=font_pt,
                margin_cm=margin_cm, figure_scale=max(fit.MIN_FIGURE_SCALE, scale * style_scale),
                leading=leading, placements=placements, **{**opts, "size": size},
            )
            pdf, layout_page = _render_pdf(doc, base_url)
            anchors = layout_page.anchors
            visuals = [
                tuple(value * 0.75 for value in anchors[item["block_id"]])
                for item in [*report["details"], *report["formulas"]]
                if item["block_id"] in anchors
            ]
            with fitz.open(stream=pdf, filetype="pdf") as handle:
                pages = handle.page_count
                fill, bottom = occupancy(handle[0], margin_cm, columns, visuals) if pages == 1 else (0.0, 0.0)
        except Exception as exc:  # a layout engine failure is data, not a crash
            render_errors.append(f"{size}:{type(exc).__name__}: {str(exc)[:140]}")
            return b"", 0, 0.0, {}, {}
        report.update(html=doc, anchors=anchors, layout_page=layout_page, content_bottom_pt=bottom)
        return pdf, pages, fill, rendered, report

    for attempts, (size, font_pt, margin_cm, figure_scale) in enumerate(plan, start=1):
        margin_cm = round(margin_cm * margin_scale, 3)
        pdf, pages, fill, counts, fig_report = attempt(size, font_pt, margin_cm, figure_scale, 1.55)
        if not pdf:
            reached = (size, font_pt, margin_cm, figure_scale)
            continue
        reached = (size, font_pt, margin_cm, figure_scale)
        if attempts == 1:
            first_spill = 0 if pages == 1 else pages
        if pages == 1:
            initial_fill = fill
            refits = 0
            leading_used = 1.55
            compacted = False
            if fill < minimum_fill:
                choices = [(size, font_pt + 1.5, margin_cm, figure_scale * 1.09, 1.60),
                           (size, font_pt + 2.5, margin_cm, figure_scale * 1.17, 1.68)]
                for new_size, new_font, new_margin, new_scale, leading in choices:
                    refits += 1
                    candidate, page_total, score, new_counts, new_report = attempt(new_size, new_font, new_margin, new_scale, leading)
                    if page_total == 1 and score > fill:
                        pdf, fill, counts, fig_report = candidate, score, new_counts, new_report
                        reached = (new_size, new_font, new_margin, new_scale)
                        leading_used = leading
                    if fill >= minimum_fill:
                        break
            if flexible_height:
                current_size, current_font, current_margin, current_scale = reached
                width, height = tpl.page_dimensions_pt(current_size)
                bottom = fig_report["content_bottom_pt"]
                trailing = (height - bottom) / height
                if fill < minimum_fill or trailing > 0.34:
                    reserve = max(18.0, current_margin * 72 / 2.54) + 12
                    ideal = max(width * 0.43, 126, bottom + reserve)
                    for compact_height in (round(ideal, 2), round(ideal * 1.12, 2)):
                        if compact_height >= height * 0.97:
                            continue
                        candidate_size = f"{width:g}x{compact_height:g}pt"
                        refits += 1
                        candidate, page_total, score, new_counts, new_report = attempt(candidate_size, current_font, current_margin, current_scale, leading_used)
                        if page_total == 1 and score >= fill - 0.015:
                            pdf, fill, counts, fig_report = candidate, score, new_counts, new_report
                            reached = (candidate_size, current_font, current_margin, current_scale)
                            compacted = True
                            break
            geometry = fit.geometry_meta(nominal, len(plan), attempts, reached)
            geometry.update(occupied_fraction=round(fill, 4), initial_occupied_fraction=round(initial_fill, 4),
                            fill_attempts=refits, needs_more_text=fill < minimum_fill, leading=leading_used,
                            canvas_compacted=compacted,
                            trailing_empty_fraction=round(1 - fig_report["content_bottom_pt"] / tpl.page_dimensions_pt(reached[0])[1], 4))
            if render_errors:
                # A page that only fits after a failed rung is still a page, but the
                # failure is recorded: it is the only trace that the ladder stepped around
                # a layout the engine could not build at all.
                geometry["render_errors"] = render_errors
            return pdf, geometry, counts, fig_report
        last = pdf
    geometry = fit.geometry_meta(
        nominal, len(plan), attempts, reached, spilled=first_spill or 2
    )
    if render_errors:
        geometry["render_errors"] = render_errors
    if not last:
        # Every rung failed to lay out at all: there is no page to write. The caller must
        # drop the unit rather than write an empty PDF.
        geometry["render_failed"] = True
    return (
        last,
        geometry,
        counts,
        fig_report,
    )


def boxes_from_pdf(pdf_path: Path, dpi: int) -> tuple[list[dict], list[dict], list[dict]]:
    """LINE / PARAGRAPH / FIGURE / TABLE boxes (D38) for a review overlay."""
    lines: list[dict] = []
    paras: list[dict] = []
    figs: list[dict] = []
    tables: list[dict] = []
    scale = dpi / 72.0
    with fitz.open(pdf_path) as doc:
        page = doc[0]
        for block in page.get_text("dict")["blocks"]:
            x0, y0, x1, y1 = block["bbox"]
            box = {
                "bbox": [
                    round(x0 * scale, 2),
                    round(y0 * scale, 2),
                    round(x1 * scale, 2),
                    round(y1 * scale, 2),
                ]
            }
            if block.get("type") == 1:
                figs.append({"kind": "image", **box})
                continue
            if block.get("type") != 0:
                continue
            text = " ".join(
                span["text"]
                for line in block.get("lines", [])
                for span in line.get("spans", [])
            )
            if not text.strip():
                continue
            paras.append(
                {"kind": "paragraph", "n_lines": len(block.get("lines", [])), **box}
            )
            for line in block.get("lines", []):
                lx0, ly0, lx1, ly1 = line["bbox"]
                lines.append(
                    {
                        "kind": "line",
                        "bbox": [
                            round(lx0 * scale, 2),
                            round(ly0 * scale, 2),
                            round(lx1 * scale, 2),
                            round(ly1 * scale, 2),
                        ],
                    }
                )
        try:
            found = page.find_tables()
        except Exception:  # pragma: no cover - PyMuPDF has raised on odd pages before
            found = None
        for table in getattr(found, "tables", []) or []:
            tx0, ty0, tx1, ty1 = table.bbox
            tables.append(
                {
                    "kind": "table",
                    "rows": len(table.rows),
                    "cols": len(table.header.cells) if table.header else 0,
                    "bbox": [
                        round(tx0 * scale, 2),
                        round(ty0 * scale, 2),
                        round(tx1 * scale, 2),
                        round(ty1 * scale, 2),
                    ],
                }
            )
    return lines, paras, figs + tables, tables


def write_overlay(png_path: Path, boxes: list[dict], out_path: Path) -> None:
    img = Image.open(png_path).convert("RGB")
    from PIL import ImageDraw

    dr = ImageDraw.Draw(img)
    colours = {
        "line": (220, 40, 40),
        "paragraph": (30, 110, 220),
        "image": (30, 160, 70),
        "table": (200, 140, 20),
    }
    for box in boxes:
        x0, y0, x1, y1 = box["bbox"]
        colour = colours.get(str(box.get("kind")), (120, 120, 120))
        dr.rectangle([x0, y0, x1, y1], outline=colour, width=2)
    img.save(out_path, "PNG")


# --------------------------------------------------------------------------- #
# unit -> images
# --------------------------------------------------------------------------- #
def signature_for(
    domain: str, unit_id: str, seed: int, cfg: dict, out_dir: Path
) -> tuple[str | None, float, dict[str, Any] | None]:
    """Decide this unit's signature and write its alpha PNG.

    Returns ``(src, width_pct, asset_record)``. A signature is drawn only on the domains
    the config lists as signed in reality, and only for the share the config allows, so a
    signed page is a fact about the domain rather than a random ornament. The stroke is a
    UTSig *genuine* sample: personal data, local research use, never redistributed, and
    recorded as such in the recipe.
    """
    spec = dict((cfg.get("proposed") or {}).get("signatures") or {})
    domains = {str(d) for d in (spec.get("domains") or [])}
    if not domains or domain not in domains:
        return None, 0.0, None
    rng = _rng_for("signature", unit_id, seed)
    if float(rng.random()) >= float(spec.get("share", 0.0)):
        return None, 0.0, None
    ref = ast.pick_signature(unit_id, seed)
    if ref is None:
        return None, 0.0, None
    path = out_dir / "assets" / unit_id / "signature.png"
    record = ast.write_signature_png(ref, path, ghost=float(spec.get("ghost", 0.55)))
    if not record.get("ink_share"):
        # A blank stroke carries no signature; drawing an empty box would put page
        # furniture on the sheet that means nothing.
        return None, 0.0, None
    lo, hi = (float(v) for v in (spec.get("width_frac") or [0.16, 0.28]))
    width_pct = round(float(rng.uniform(lo, hi)) * 100.0, 2)
    return f"assets/{unit_id}/{path.name}", width_pct, {**record, "width_pct": width_pct}


def wants_logo(rec: dict, template: str, seed: int) -> bool:
    if template == "letter":
        return rec.get("domain") == "administrative_letter"
    return (template in {designs.INVOICE, designs.RECEIPT}
            and _rng_for("invoice-logo", str(rec["unit_id"]), seed).random() < 0.50
            and any(block.get("role") == "seller" and block.get("value") for block in rec.get("blocks") or []))


def stationery_for(rec: dict, template: str, out_dir: Path, seed: int, archive_logo: logos.Logo | None) -> dict[str, Any]:
    if template not in {"letter", designs.INVOICE, designs.RECEIPT}:
        return {}
    uid = str(rec["unit_id"])
    rng = _rng_for("stationery", uid, seed)
    directory = out_dir / "assets" / uid
    blocks = rec.get("blocks") or []
    letter = template == "letter"
    data: dict[str, Any] = {}
    if letter:
        data["layout"] = ("letter-start", "letter-centered", "letter-reverse", "letter-banded")[int(rng.integers(4))]
    if wants_logo(rec, template, seed):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "logo.png"
        if archive_logo is not None:
            path.write_bytes(archive_logo.path.read_bytes())
            mark = archive_logo.asset_id
            data["logo_credit"] = archive_logo.credit()
        else:
            mark = stationery.write_logo(path, rng)
        data.update(logo_src=path.relative_to(out_dir).as_posix(), logo_kind=mark, logo_sha256=ri.sha256_file(path))
    holder = designs.invoice_stamp_holder(blocks) if template == designs.INVOICE else None
    if holder is not None:
        data["stamp_holder"] = holder
    if holder is not None or (letter and any(block.get("role") == "signatory_block" for block in blocks)):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "stamp.png"
        stamp = stationery.write_stamp(path, rng)
        data.update(stamp_src=path.relative_to(out_dir).as_posix(), stamp={**stamp, "sha256": ri.sha256_file(path)})
    return data


def letter_blocks(rec: dict) -> dict:
    blocks = list(rec.get("blocks") or [])
    for role, text in (("letterhead", "دبیرخانهٔ امور اداری"), ("letter_footer", "بایگانی مکاتبات")):
        if not any(block.get("role") == role for block in blocks):
            blocks.append({"type": "paragraph", "role": role, "text": text})
    return {**rec, "blocks": blocks}


def paper_without_text(pdf_path: Path, dpi: int, mode: str) -> Image.Image:
    with fitz.open(pdf_path) as document:
        page = document[0]
        if page.get_texttrace():
            page.add_redact_annot(page.rect, fill=False, cross_out=False)
            page.apply_redactions(images=0, graphics=0, text=0)
        pixels = page.get_pixmap(dpi=dpi)
        result = Image.frombytes("RGB", (pixels.width, pixels.height), pixels.samples)
    return result.convert("L").convert("RGB") if mode == "grayscale" else result


def write_condition(
    base: Image.Image,
    page: dict,
    *,
    out_dir: Path,
    condition: str,
    cfg: dict,
    seed: int,
    clean_dir: Path | None = None,
    back: dict | None = None,
    native_layout: dict | None = None,
    clean_annotation: dict | None = None,
) -> dict:
    unit_id = page["unit_id"]
    dpi = page["geometry"]["render_dpi"]
    mode = page["image"]["colour"]
    context: dict[str, Any] = {"unit_id": unit_id, "seed": seed, "condition": condition}
    if condition == "P1a":
        context["text_ink_reference"] = partial(paper_without_text, out_dir / "pdfs" / f"{unit_id}.pdf", dpi, mode)
    if back is not None and clean_dir is not None:
        context.update(
            back_page=aug.load_image(clean_dir / back["image"]["file"]),
            back_unit_id=back["unit_id"],
            back_image_sha256=back["image"]["sha256"],
            back_split=back.get("split"),
        )
    aug_seed = int(_rng_for(f"augment|{condition}", unit_id, seed).integers(0, 2**31 - 1))
    result = aug.apply_profile(
        base,
        cfg["proposed"]["profiles"][condition],
        seed=aug_seed,
        base_dpi=dpi,
        context=context,
    )
    image = result.image
    if mode == "grayscale":
        image = image.convert("L").convert("RGB")
    destination = (
        clean_dir if condition == "P0" and clean_dir else out_dir / "pages" / condition
    )
    record = aug.save_png(
        image, destination / f"{unit_id}_p0.png", dpi=result.effective_dpi
    )
    recipe = rc.build_recipe(
        unit_id=unit_id,
        domain=page["domain"],
        condition=condition,
        content_origin=page["provenance"]["content_origin"],
        geometry={**page["geometry"], "dpi": result.effective_dpi},
        typography=page["typography"],
        content_link=page["content_link"],
        augmentation={"profile": condition, "seed": aug_seed, "effects": result.effects},
        image={**record, "colour": mode},
        validation=aug.validate_image(image),
    )
    annotation = None
    if native_layout is not None:
        annotation = labels.export_layout(native_layout, page_id=f"{unit_id}_{condition}",
                                         render_dpi=dpi, base_size=base.size, image=record,
                                         effects=result.effects)
    elif clean_annotation is not None and condition == "P1a" and base.size == image.size:
        annotation = {**clean_annotation, "page_id": f"{unit_id}_{condition}", "image_sha256": record["sha256"]}
    if annotation is not None:
        path = out_dir / "annotations" / condition / f"{unit_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(annotation, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        temporary.replace(path)
        recipe["annotation_file"] = path.relative_to(out_dir).as_posix()
        recipe["annotation_counts"] = {"blocks": len(annotation["blocks"]),
                                       "lines": sum(len(block["lines"]) for block in annotation["blocks"])}
    return recipe


def rendered_labels(rec: dict, report: dict, layout: dict) -> tuple[list[dict], list[dict]]:
    source = rec.get("blocks") or []
    evidence = {}
    blocks = []
    for region in layout["blocks"]:
        block_id = region["id"]
        if not re.fullmatch(r"b\d+", block_id):
            continue
        block = source[int(block_id[1:])]
        text = visible_fragments(block)
        if caption := printed_caption(block, str(rec.get("domain") or "")) if block.get("type") == "figure" else "":
            text = [caption]
        bounds = [round(value * 0.75, 2) for value in region["bbox"]]
        evidence[block_id] = {"block_id": block_id, "role": block.get("role") or block.get("type"),
                              "fragments": text, "bbox_pt": bounds}
        blocks.append({"id": block_id, "block_id": block_id, "bbox_pt": bounds, **block})
    uid = str(rec["unit_id"])
    drafts = typed_questions(uid, rec.get("facts"), blocks, include_title=True)
    figures = [item for item in report.get("details", []) if item["block_id"] in evidence]
    figure_ids = [item["block_id"] for item in figures]
    if figure_ids:
        drafts.append(make_question("چند شکل یا تصویر در این صفحه آمده است؟", str(len(figures)), "number", figure_ids,
                                    source="visible_layout", kind="figure_count", normalized=len(figures)))
    photos = [item for item in figures if item["kind"] == "photo"]
    if len(photos) == 1 and photos[0].get("visible_object_fa"):
        picture = photos[0]
        drafts.append(make_question("چه چیزی در عکس این صفحه دیده می‌شود؟", picture["visible_object_fa"], "entity",
                                    [picture["block_id"]], source="verified_photo_label", kind="image_object"))
    model_items = model_questions_for(rec, blocks)
    questions = [
        {**question, "page_id": f"{uid}_P0",
         "evidence": [evidence[block_id] for block_id in question["evidence_ids"]]}
        for question in combine_questions(uid, drafts, model_items)
        if question.get("evidence_ids") and all(block_id in evidence for block_id in question["evidence_ids"])
    ]
    return blocks, questions


def render_unit(
    rec: dict,
    *,
    out_dir: Path,
    cfg: dict,
    conditions: list[str],
    seed: int,
    dpi: int,
    pools: dict[str, list[str]],
    nastaliq_cap: float,
    overlays: bool,
    placements: tuple[Placement, ...] = (),
    clean_dir: Path | None = None,
    draft_labels: bool = False,
    annotations: bool = True,
    archive_logo: logos.Logo | None = None,
) -> dict:
    unit_id = str(rec["unit_id"])
    domain = str(rec.get("domain") or "unknown")
    rng = _rng_for("layout", unit_id, seed)
    fixed = cfg["fixed"]
    sizes = _size_choices(fixed)
    weights = np.asarray(_size_weights(fixed), dtype=float)
    weights = weights / weights.sum()
    size = sizes[int(rng.choice(len(sizes), p=weights))]
    template = tpl.template_for(domain)
    if template == "letter" and domain == "administrative_letter":
        rec = letter_blocks(rec)
    if domain == "financial_invoice" and rec.get("document_variant") == designs.RECEIPT:
        template = designs.RECEIPT
    formats = cfg["proposed"].get("document_formats", {}).get(template, {})
    custom_sizes = formats.get("size_choices_px") or []
    if custom_sizes:
        w_px, h_px = custom_sizes[int(rng.integers(0, len(custom_sizes)))]
        size = tpl.custom_page_key(w_px, h_px, int(fixed["dpi_render"]))
    family, font_role = fnt.choose_font(domain, unit_id, seed, pools, nastaliq_cap)
    # Per-page typographic variation (weight, ink, columns, figure scale, page border). Its
    # `instance_id` is the cell Gate-5 allocates splits on: template *and* style variant.
    page_style = sty.page_style(
        domain,
        unit_id,
        seed,
        template=template,
        base_columns=tpl.TEMPLATE_COLUMNS.get(template, 1),
        cfg=cfg,
    )
    if 1 <= int(rec.get("columns") or 0) <= 3:
        page_style = replace(page_style, columns=int(rec["columns"]))
    design: dict[str, Any] = stationery_for(rec, template, out_dir, seed, archive_logo) if domain == "administrative_letter" or template in {designs.INVOICE, designs.RECEIPT} else {}
    if template in designs.DESIGNED_TEMPLATES:
        design_rng = _rng_for("design", unit_id, seed)
        width, height = tpl.page_dimensions_pt(size)
        unit_number = unit_id.rsplit("_", 1)[-1]
        design_variant = (int(unit_number) + seed) % designs.DISPLAY_LAYOUT_COUNT if unit_number.isdigit() else int(design_rng.integers(designs.DISPLAY_LAYOUT_COUNT))
        design = designs.choose_design(
            template,
            variant=design_variant,
            palette=int(design_rng.integers(len(designs.PALETTES))),
            width=width,
            height=height,
        ) | design
        page_style = replace(
            page_style, columns=1, border=0, font_style="normal", font_weight=400,
        )
        if template in {designs.POSTER, designs.WEBSITE}:
            page_style = replace(page_style, variant=design_variant)
        if template == designs.POSTER:
            body_pool = pools.get(fnt.FALLBACK_ROLE) or [family]
            family = body_pool[int(design_rng.integers(len(body_pool)))]
            font_role = fnt.FALLBACK_ROLE
            local_faces = [
                (name, ROOT / font_path)
                for name, font_path in formats.get("display_fonts", {}).items()
                if (ROOT / font_path).is_file()
            ]
            if local_faces:
                heading, font_path = local_faces[
                    int(design_rng.integers(len(local_faces)))
                ]
                design["heading_family"] = heading
                design["heading_url"] = font_path.as_uri()
            else:
                display_pool = pools.get("display_titr") or [family]
                design["heading_family"] = display_pool[
                    int(design_rng.integers(len(display_pool)))
                ]
            emoji = {
                "mountain_landscape": "🏔️",
                "night_observatory": "🔭",
                "library_shelves": "📚",
                "battery_circuit": "💡",
            }.get(str(rec.get("image_topic")), "✨")
            path = out_dir / "assets" / unit_id / "decoration.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            if designs.write_emoji(
                path, emoji, installed_family_file("Noto Color Emoji")
            ):
                design["emoji_src"] = path.relative_to(out_dir).as_posix()
                design["emoji"] = emoji
                design["emoji_sha256"] = ri.sha256_file(path)
    signature_src, signature_pct, signature_record = signature_for(
        domain, unit_id, seed, cfg, out_dir
    ) if not design.get("stamp") else (None, 0.0, None)
    # The ladder owns font size, margin and figure scale (D45); the config range is the
    # envelope the ladder must stay inside, checked by validate_rendering_config.
    pdf_bytes, geometry, counts, fig_report = fit_one_page(
        rec,
        out_dir=out_dir,
        unit_id=unit_id,
        base_url=out_dir,
        page_opts={
            "size": size,
            "template": template,
            "family": family,
            "domain": domain,
            "style": page_style.as_css_style(),
            "design": design,
            "style_figure_scale": page_style.figure_scale,
            "margin_scale": float(formats.get("margin_scale", 1.0)),
            "height_growth": float(formats.get("height_growth", 1.0)),
            "minimum_fill": cfg["proposed"]["proportions"].get("minimum_content_fill", 0.60),
            "compact_canvas": template == designs.RECEIPT or domain not in cfg["proposed"]["proportions"].get("fixed_paper_domains", []),
            "signature_src": signature_src,
            "signature_width_pct": signature_pct,
        },
        placements=placements,
    )
    size_used = str(geometry["page"])
    fit_pt = float(geometry["fit_font_pt"])
    fit_margin = float(geometry["fit_margin_cm"])
    spilled = int(geometry["spilled_pages"])
    attempts = int(geometry["fit_attempts"])
    if not pdf_bytes:
        # No rung produced a page at all. Dropping the unit is the only honest outcome: a
        # fabricated blank sheet would enter the corpus as a page with no layout tree.
        return {
            "unit_id": unit_id,
            "domain": domain,
            "size": size,
            "size_realised": size_used,
            "size_promoted": bool(geometry.get("size_promoted")),
            "template": template,
            "style_instance": page_style.instance_id,
            "family": family,
            "font_role": font_role,
            "fit_attempts": attempts,
            "spilled_pages": spilled,
            "figure_slots": 0,
            "figure_files": 0,
            "figure_real": 0,
            "figure_generated": 0,
            "figure_placeholder": 0,
            "figure_source": "none",
            "figure_attribution": None,
            "figure_licences": [],
            "render_failed": True,
            "render_errors": list(geometry.get("render_errors") or []),
            "recipes": [],
        }
    pdf_path = out_dir / "pdfs" / f"{unit_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(pdf_bytes)
    html_path = None
    if design and fig_report.get("html"):
        html_path = out_dir / "html" / f"{unit_id}.html"
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(
            fig_report["html"].replace("<head>", '<head><base href="../">', 1),
            encoding="utf-8",
        )

    # A2 check 1: the page the PDF actually has must be the page the recipe claims. This is
    # the assertion whose absence let an invalid @page rule make all 4,500 images A4.
    measured_pt = measured_page_pt(pdf_bytes)
    expected_pt = tpl.page_dimensions_pt(size_used)
    page_size_ok = all(
        abs(a - b) <= 1.0 for a, b in zip(measured_pt, expected_pt, strict=True)
    )

    gray_share = float(cfg["proposed"]["colours"]["grayscale_share"])
    mode = str(rng.choice(["rgb", "grayscale"], p=[1.0 - gray_share, gray_share]))
    if template in {designs.POSTER, designs.WEBSITE}:
        mode = "rgb"
    with fitz.open(pdf_path) as doc:
        pix = doc[0].get_pixmap(dpi=dpi)
        base = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    if mode == "grayscale":
        base = base.convert("L").convert("RGB")
    base.info["dpi"] = (float(dpi), float(dpi))
    # A2 check 2: the rasterised pixel box must agree with the page box at this DPI.
    page_px = [int(pix.width), int(pix.height)]
    expected_px = [round(pt / 72.0 * dpi) for pt in expected_pt]
    page_px_ok = all(abs(a - b) <= 1 for a, b in zip(page_px, expected_px, strict=True))

    content = rec.get("text_sha256") or (
        (rec.get("blocks") or [{}])[0].get("sha256") if rec.get("blocks") else None
    )
    page = rc.build_recipe(
        unit_id=unit_id,
        domain=domain,
        condition="P0",
        content_origin=str(rec.get("content_origin") or "nvidia_generated"),
        geometry={
            "page": tpl.page_setup(size_used)[0],
            "orientation": tpl.page_setup(size_used)[1],
            "page_nominal": str(geometry["page_nominal"]),
            "size_promoted": bool(geometry["size_promoted"]),
            "page_pt": [measured_pt[0], measured_pt[1]],
            "page_px": page_px,
            "page_size_ok": bool(page_size_ok and page_px_ok),
            "dpi": dpi,
            "render_dpi": dpi,
            "spilled_pages": spilled,
            "fit_attempts": attempts,
            "figure_scale": float(geometry["figure_scale"]),
            "occupied_fraction": geometry.get("occupied_fraction"),
            "initial_occupied_fraction": geometry.get("initial_occupied_fraction"),
            "fill_attempts": geometry.get("fill_attempts", 0),
            "needs_more_text": geometry.get("needs_more_text", False),
            "canvas_compacted": geometry.get("canvas_compacted", False),
            "trailing_empty_fraction": geometry.get("trailing_empty_fraction"),
        },
        typography={
            "family": family,
            "role": font_role,
            "pt": fit_pt,
            "margin_cm": fit_margin,
            "template": template,
            "columns": page_style.columns,
            "ink": page_style.colour,
            "weight": page_style.font_weight,
            "font_style": page_style.font_style,
            "border": page_style.border,
            "style_instance": page_style.instance_id,
            "style_source": page_style.source,
            "design": design or None,
        },
        content_link={
            "text_sha256": content or "n/v",
            # The stored `words` is measured on the raw answer, not on the page, and
            # must not be used as a rendering check (D59); `page_words` counts the
            # fields the page actually carries.
            "words": int(rec.get("words") or 0),
            "page_words": page_words(rec, include_figure_captions=False),
            "figure_captions_visible": any(item["caption_visible"] for item in fig_report.get("details", [])),
            "blocks": len(rec.get("blocks") or []),
            "image_topic": rec.get("image_topic"),
            "document_variant": rec.get("document_variant"),
            "figure_slots": int(fig_report["slots"]),
            # What the slot *holds*, not what the pipeline can draw: a sourced
            # photograph, a drawn illustration, both, or nothing (D40/D69).
            "figure_source": str(fig_report["source"]),
            "figure_kinds": list(fig_report["kinds"]),
            "figures": fig_report.get("details", []),
            "formulas": fig_report.get("formulas", []),
            "invalid_formulas": fig_report.get("invalid_formulas", []),
            # A `real_source` claim is checkable only if the licence and the
            # attribution sidecar travel with the page.
            "figure_real": int(fig_report["real"]),
            "figure_generated": int(fig_report["generated"]),
            "figure_placeholder": int(fig_report["placeholder"]),
            "figure_attribution": fig_report.get("attribution_file"),
            "figure_licences": sorted(
                {img.licence for img in fig_report.get("credits") or []}
            ),
            "signature": signature_record,
            "stamp": design.get("stamp"),
            "logo_sha256": design.get("logo_sha256"),
            "logo_credit": design.get("logo_credit"),
            "render_counts": counts,
        },
        image={"colour": mode},
    )
    layout = labels.read_layout(fig_report["layout_page"], rec.get("blocks") or [])
    recipes = [
        write_condition(
            base,
            page,
            out_dir=out_dir,
            condition=condition,
            cfg=cfg,
            seed=seed,
            clean_dir=clean_dir,
            native_layout=layout if annotations and not spilled else None,
        )
        for condition in conditions
    ]
    visible_blocks, questions = rendered_labels(rec, fig_report, layout)
    out: dict[str, Any] = {
        "unit_id": unit_id,
        "domain": domain,
        "size": size,
        "size_realised": size_used,
        "size_promoted": bool(geometry["size_promoted"]),
        "page_pt": [measured_pt[0], measured_pt[1]],
        "page_px": page_px,
        "page_size_ok": bool(page_size_ok and page_px_ok),
        "template": template,
        "style_instance": page_style.instance_id,
        "style": page_style.as_dict(),
        "design": design or None,
        "html": html_path.relative_to(out_dir).as_posix() if html_path else None,
        "family": family,
        "font_role": font_role,
        "font_pt": round(fit_pt, 2),
        "margin_cm": round(fit_margin, 2),
        "figure_scale": float(geometry["figure_scale"]),
        "colour": mode,
        "fit_attempts": attempts,
        "occupied_fraction": geometry.get("occupied_fraction"),
        "initial_occupied_fraction": geometry.get("initial_occupied_fraction"),
        "fill_attempts": geometry.get("fill_attempts", 0),
        "needs_more_text": geometry.get("needs_more_text", False),
        "canvas_compacted": geometry.get("canvas_compacted", False),
        "trailing_empty_fraction": geometry.get("trailing_empty_fraction"),
        "spilled_pages": spilled,
        "render_errors": list(geometry.get("render_errors") or []),
        "figure_slots": int(fig_report["slots"]),
        "figure_files": int(fig_report.get("files") or 0),
        "figure_real": int(fig_report["real"]),
        "figure_generated": int(fig_report["generated"]),
        "figure_placeholder": int(fig_report["placeholder"]),
        "figure_source": str(fig_report["source"]),
        "figure_attribution": fig_report.get("attribution_file"),
        "figure_licences": sorted(
            {img.licence for img in fig_report.get("credits") or []}
        ),
        "signature": (signature_record or {}).get("asset_id")
        if signature_record
        else None,
        "recipes": recipes,
        "questions": questions,
    }
    if draft_labels and not spilled:
        text_blocks = []
        for block in visible_blocks:
            if block.get("type") != "figure":
                text_blocks.append(block)
            elif caption := printed_caption(block, domain):
                text_blocks.append({"type": "paragraph", "text": caption})
        out["draft_labels"] = {
            "unit_id": unit_id, "domain": domain, "review_status": "machine_proposed",
            "content_origin": page["provenance"]["content_origin"],
            "images": {}, "markdown": flatten_markdown(text_blocks),
            "blocks": visible_blocks, "questions": questions,
        }
    if overlays:
        clean = next(recipe for recipe in recipes if recipe["condition"] == "P0")
        if clean.get("annotation_file"):
            annotation = json.loads((out_dir / clean["annotation_file"]).read_text(encoding="utf-8"))
            boxes = [{"kind": block["type"], "bbox": block["bbox"]} for block in annotation["blocks"]]
            lines = [{"kind": "line", "bbox": line["bbox"]} for block in annotation["blocks"] for line in block["lines"]]
            paras = [box for box in boxes if box["kind"] == "paragraph"]
            tables = annotation["tables"]
        else:
            lines, paras, boxes, tables = boxes_from_pdf(pdf_path, dpi)
        overlay_path = out_dir / "overlays" / f"{unit_id}_p0.png"
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        p0_dir = clean_dir or out_dir / "pages" / "P0"
        write_overlay(p0_dir / f"{unit_id}_p0.png", [*boxes, *lines], overlay_path)
        out["overlay"] = overlay_path.relative_to(out_dir).as_posix()
        out["boxes"] = {
            "lines": len(lines),
            "paragraphs": len(paras),
            "figures_or_tables": len(boxes),
            "tables": len(tables),
            "bbox_source": "weasyprint_layout" if clean.get("annotation_file") else "render_time_pdf_boxes",
        }
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def severity_variation(recipe_lines: list[str]) -> dict[str, dict[str, int]]:
    """Distinct realised parameter sets per (condition, effect) — a self-check.

    Degradation that does not vary across pages is a broken benchmark: every page in the
    condition would carry the same skew and the same stain, and a model could memorise it.
    This census is written into the manifest so the property is visible in the artefact
    rather than assumed, and a single distinct set over many pages is printed as a warning.
    """
    seen: dict[str, dict[str, set[str]]] = {}
    for line in recipe_lines:
        recipe = json.loads(line)
        if not recipe["augmentation"].get("seed"):
            continue
        per = seen.setdefault(recipe["condition"], {})
        for effect in recipe["augmentation"]["effects"]:
            if effect.get("applied"):
                key = json.dumps(
                    effect.get("params") or {}, sort_keys=True, ensure_ascii=False
                )
                per.setdefault(effect["effect"], set()).add(key)
    return {
        condition: {effect: len(sets) for effect, sets in sorted(per.items())}
        for condition, per in sorted(seen.items())
    }


def figure_source_census(recipe_lines: list[str]) -> dict[str, Any]:
    """What the figure slots of the corpus actually hold, by condition and template.

    ``generated_illustration`` means drawn, ``real_source`` means sourced and
    attributed, ``mixed`` means a page with both, ``none`` means no figure was needed.
    This is written into the manifest because the distinction is the whole point of
    D40/D69 and a claim about it should be readable off the artefact: a run that says
    ``real_source`` anywhere must also carry an attribution sidecar for that page.
    """
    by_source: dict[str, int] = {}
    by_template: dict[str, dict[str, int]] = {}
    by_domain: dict[str, dict[str, int]] = {}
    licences: dict[str, int] = {}
    missing_attribution: list[str] = []
    for line in recipe_lines:
        recipe = json.loads(line)
        link = recipe.get("content_link") or {}
        source = str(link.get("figure_source") or "none")
        template = str((recipe.get("typography") or {}).get("template") or "unknown")
        domain = str(recipe.get("domain") or "unknown")
        by_source[source] = by_source.get(source, 0) + 1
        by_template.setdefault(template, {})[source] = (
            by_template.setdefault(template, {}).get(source, 0) + 1
        )
        by_domain.setdefault(domain, {})[source] = (
            by_domain.setdefault(domain, {}).get(source, 0) + 1
        )
        for lic in link.get("figure_licences") or []:
            licences[str(lic)] = licences.get(str(lic), 0) + 1
        if source in ("real_source", "mixed") and not link.get("figure_attribution"):
            missing_attribution.append(str(recipe.get("unit_id")))
    return {
        "by_source": dict(sorted(by_source.items())),
        "by_template": {
            k: dict(sorted(v.items())) for k, v in sorted(by_template.items())
        },
        "by_domain": {k: dict(sorted(v.items())) for k, v in sorted(by_domain.items())},
        "licences": dict(sorted(licences.items())),
        "pages_claiming_real_without_attribution": sorted(missing_attribution),
    }


def family_census(rows: list[dict], benchmark_path: Path) -> dict:
    """Realised Gate-2 layout families vs the benchmark's target, at core scale.

    A domain-per-template renderer gives every page of a domain the same layout family,
    which is not the eleven-family portfolio ``benchmark_v1.layout_families`` declares.
    The projection below multiplies each domain's benchmark quota by its template's
    nearest structural family, so the comparison is at core scale (1,500 pages) rather
    than at whatever slice this run happens to render; the sampled counts are recorded
    beside it. Turning that caveat into a measurement makes the Gate-2 reconciliation
    (D61) checkable; it does not make the deviation disappear.
    """
    sampled: dict[str, int] = dict.fromkeys(tpl.LAYOUT_FAMILIES, 0)
    for row in rows:
        if row.get("render_failed"):
            continue
        family = tpl.layout_family(str(row["template"]))
        sampled[family] = sampled.get(family, 0) + 1
    target: dict[str, int] = {}
    projected: dict[str, int] = dict.fromkeys(tpl.LAYOUT_FAMILIES, 0)
    try:
        bench = yaml.safe_load(benchmark_path.read_text(encoding="utf-8"))
        target = {
            str(f["id"]): int(f["pages"]) for f in bench.get("layout_families") or []
        }
        for domain in bench.get("domains") or []:
            family = tpl.layout_family(tpl.template_for(str(domain["id"])))
            projected[family] = projected.get(family, 0) + int(domain["pages"])
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        target = {}
    return {
        "note": (
            "projection = each domain's benchmark quota under its template's nearest "
            "structural family; a domain-per-template renderer cannot realise the "
            "Gate-2 portfolio target, so the delta is a Gate-2 amendment item (D61)"
        ),
        "target": target,
        "projected": projected,
        "delta": {
            name: projected.get(name, 0) - target.get(name, 0)
            for name in sorted(projected)
        },
        "projected_core_pages": sum(projected.values()),
        "sampled_this_run": sampled,
        "target_core_pages": sum(target.values()),
    }


def style_census(rows: list[dict], recipe_lines: list[str]) -> dict:
    """Realised page geometry and typographic variation, as measurements.

    Two of the four things recorded here are the ones A2 exists because of: the nominal
    page-size mix is compared with the *realised* one (they were identical only in the
    recipe text before this amendment), and a page that needed a second sheet is counted
    rather than inferred from the ladder's rung. The rest is the D62 mitigation in numbers
    -- how many layout instances the run used and how many pages are two-column, which was
    zero when every page was one column of one template.
    """
    # A unit no rung could lay out has no page, so it contributes to no geometry census; it
    # is reported as its own count instead of being silently mixed into the page statistics.
    live = [r for r in rows if not r.get("render_failed")]
    total = len(live) or 1

    def histogram(values: list[Any]) -> dict[str, int]:
        out: dict[str, int] = {}
        for value in values:
            out[str(value)] = out.get(str(value), 0) + 1
        return dict(sorted(out.items()))

    scales = [float(r["figure_scale"]) for r in live] or [0.0]
    assets: dict[str, int] = {}
    for line in recipe_lines:
        recipe = json.loads(line)
        for effect in recipe["augmentation"].get("effects") or []:
            params = effect.get("params") or {}
            if params.get("texture"):
                key = f"texture:{params['texture']}"
                assets[key] = assets.get(key, 0) + 1
    return {
        "render_failed": sum(1 for r in rows if r.get("render_failed")),
        "page_size_nominal": histogram([r["size"] for r in live]),
        "page_size_realised": histogram([r["size_realised"] for r in live]),
        "size_promoted": sum(1 for r in live if r["size_promoted"]),
        "page_size_ok": sum(1 for r in live if r["page_size_ok"]),
        "page_size_failures": [
            {"unit_id": r["unit_id"], "size": r["size_realised"], "page_pt": r["page_pt"]}
            for r in live
            if not r["page_size_ok"]
        ][:20],
        "spilled": sum(1 for r in live if r["spilled_pages"]),
        "signatures": sum(1 for r in live if r.get("signature")),
        "signature_assets": len({r["signature"] for r in live if r.get("signature")}),
        "columns": histogram([r["style"]["columns"] for r in live]),
        "two_column_share": round(
            sum(1 for r in live if int(r["style"]["columns"]) >= 2) / total, 4
        ),
        "ink": histogram([r["style"]["colour"] for r in live]),
        "weight": histogram([r["style"]["font_weight"] for r in live]),
        "italic": sum(1 for r in live if r["style"]["font_style"] == "italic"),
        "border": histogram([r["style"]["border"] for r in live]),
        "layout_instances": len({str(r["style_instance"]) for r in live}),
        "layout_instance_histogram": histogram([r["style_instance"] for r in live]),
        "figure_scale": {
            "min": round(min(scales), 4),
            "mean": round(sum(scales) / len(scales), 4),
            "max": round(max(scales), 4),
        },
        "assets_used": assets,
        "asset_policy": ast.licence_summary(),
    }


def pick_units(records: dict[str, dict], per_domain: int | None, seed: int) -> list[dict]:
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for rec in records.values():
        by_domain[str(rec.get("domain") or "unknown")].append(rec)
    chosen: list[dict] = []
    for domain in sorted(by_domain):
        items = sorted(by_domain[domain], key=lambda r: str(r["unit_id"]))
        if per_domain is None:
            chosen.extend(items)
            continue
        rng = _rng_for("sample", domain, seed)
        idx = rng.choice(len(items), size=min(per_domain, len(items)), replace=False)
        chosen.extend(items[int(i)] for i in sorted(idx))
    return chosen


def reverse_pages(rows: list[dict], splits: dict[str, str], seed: int) -> dict[str, dict]:
    """Choose a distinct P0 from the same split, preferring the same canvas."""
    groups: dict[str | None, list[dict]] = defaultdict(list)
    for row in sorted(rows, key=lambda item: item["unit_id"]):
        clean = next((r for r in row["recipes"] if r["condition"] == "P0"), None)
        if (
            clean
            and clean["validation"]["ok"]
            and row["page_size_ok"]
            and not row["spilled_pages"]
        ):
            split = splits.get(row["unit_id"])
            groups[split].append({**clean, "split": split})

    backs = {}
    for row in rows:
        unit_id = row["unit_id"]
        candidates = [r for r in groups[splits.get(unit_id)] if r["unit_id"] != unit_id]
        if not candidates or row.get("render_failed"):
            continue
        exact = [r for r in candidates if r["geometry"]["page_px"] == row["page_px"]]
        width, height = row["page_px"]
        orientation = "landscape" if width > height else "portrait"
        similar = [r for r in candidates if r["geometry"]["orientation"] == orientation]
        pool = exact or similar or candidates
        index = int(_rng_for("reverse", unit_id, seed).integers(len(pool)))
        backs[unit_id] = pool[index]
    return backs


def render_job(job: tuple[dict, tuple[Placement, ...], logos.Logo | None], **options: Any) -> dict:
    record, placements, archive_logo = job
    return render_unit(record, placements=placements, archive_logo=archive_logo, **options)


def augment_job(job: tuple[dict, dict | None], *, conditions: list[str], paired: list[str],
                out_dir: Path, cfg: dict, seed: int, clean_dir: Path) -> list[dict]:
    row, back = job
    recipes = {recipe["condition"]: recipe for recipe in row["recipes"]}
    if paired and "P0" in recipes:
        clean = recipes["P0"]
        base = aug.load_image(clean_dir / clean["image"]["file"])
        annotation = json.loads((out_dir / clean["annotation_file"]).read_text(encoding="utf-8")) if clean.get("annotation_file") else None
        for condition in paired:
            recipes[condition] = write_condition(
                base, clean, out_dir=out_dir, condition=condition, cfg=cfg,
                seed=seed, clean_dir=clean_dir, back=back, clean_annotation=annotation,
            )
    return [recipes[condition] for condition in conditions if condition in recipes]


def map_jobs(executor: ProcessPoolExecutor | None, function: Any, jobs: Any) -> Any:
    if executor is None:
        yield from map(function, jobs)
        return
    iterator = iter(jobs)
    while batch := list(islice(iterator, 64)):
        yield from executor.map(function, batch)


def write_draft_labels(out_dir: Path, rows: list[dict], records: dict[str, dict]) -> int:
    nvidia_path = out_dir / "nvidia-vqa.jsonl"
    exported = 0
    with (
        (out_dir / "draft-labels.jsonl").open("w", encoding="utf-8") as labels_file,
        nvidia_path.open("w", encoding="utf-8") as nvidia_file,
    ):
        for row in rows:
            if not (draft := row.pop("draft_labels", None)):
                continue
            draft["images"] = {
                recipe["condition"]: f"pages/{recipe['condition']}/{recipe['image']['file']}"
                for recipe in row["recipes"]
                if recipe["validation"].get("ok")
            }
            if not draft["images"]:
                continue
            draft["annotations"] = {
                recipe["condition"]: recipe["annotation_file"]
                for recipe in row["recipes"]
                if recipe.get("annotation_file")
            }
            labels_file.write(json.dumps(draft, ensure_ascii=False) + "\n")

            source = records[row["unit_id"]]
            questions = [q for q in draft["questions"] if q["generation_source"] == "llm"]
            refresh = source.get("vqa_refresh")
            origin = refresh or source
            if origin.get("provider_output") and (refresh or questions):
                nvidia_file.write(json.dumps({
                    "unit_id": row["unit_id"],
                    "model": origin["model"],
                    "request_id": origin.get("request_id"),
                    "questions": questions,
                    "provider_output": origin["provider_output"],
                }, ensure_ascii=False) + "\n")
                exported += 1
    if not exported:
        nvidia_path.unlink()
    return exported


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="merged run directory")
    ap.add_argument(
        "--out", required=True, help="output directory (absolute or under ROOT)"
    )
    ap.add_argument("--per-domain", type=int, default=None)
    ap.add_argument("--units", nargs="*", default=None)
    ap.add_argument("--units-file", default=None)
    ap.add_argument(
        "--split-plan",
        type=Path,
        help="JSONL with unit_id and split for show-through pairing (also reads units.jsonl beside units.txt)",
    )
    ap.add_argument("--conditions", default="P0,P1a,P1b")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dpi", type=int, default=None, help="default: fixed.dpi_render")
    ap.add_argument("--overlays", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="number of CPU render processes")
    ap.add_argument("--logos", type=Path, help="local TheSVG snapshot directory")
    ap.add_argument("--draft-labels", action="store_true", help="export visible blocks, Markdown and draft VQA to JSONL")
    ap.add_argument("--annotations", action=argparse.BooleanOptionalAction, default=True,
                    help="export layout, line and table-cell annotations for each image")
    ap.add_argument("--figure-rate", type=float, help="target share of documents with a figure")
    ap.add_argument(
        "--real-images",
        default=None,
        help=(
            "directory holding a real-image manifest.json (scripts/fetch_real_images.py). "
            "Slots with a sourced image are drawn from it and recorded as real_source; "
            "photographic slots without a usable source are omitted."
        ),
    )
    ap.add_argument(
        "--image-matches", type=Path, help="semantic rankings from index_real_images.py match"
    )
    ap.add_argument(
        "--require-approved",
        action="store_true",
        help=(
            "only use real images a human has cleared (curator_approved, D67). "
            "Photographic slots without a usable match are omitted."
        ),
    )
    ap.add_argument("--allow-proposed", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config()
    figure_rate = (args.figure_rate if args.figure_rate is not None
                   else float(cfg["proposed"]["figures"]["coverage_target"]))
    if not 0 <= figure_rate <= 1:
        ap.error("--figure-rate must be between 0 and 1")
    if args.jobs < 1:
        ap.error("--jobs must be positive")
    if args.image_matches and not args.real_images:
        ap.error("--image-matches requires --real-images")
    status = str(cfg.get("status") or "unknown")
    if status != "approved" and not args.allow_proposed:
        print(
            f"rendering config status is {status!r}, not 'approved'.\n"
            "Gate 4 requires written approval of configs/content/rendering_v1.yaml before a\n"
            "corpus render. Pass --allow-proposed for a review gallery only.",
            file=sys.stderr,
        )
        return 2

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir = out_dir.resolve()
    if ROOT not in out_dir.parents:
        print(f"refusing to write outside the repository: {out_dir}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    conditions = list(
        dict.fromkeys(c.strip() for c in args.conditions.split(",") if c.strip())
    )
    if not conditions:
        ap.error("--conditions must name at least one profile")
    for condition in conditions:
        if condition not in cfg["proposed"]["profiles"]:
            print(f"unknown condition {condition!r}", file=sys.stderr)
            return 2

    records = run_records(Path(args.run))
    if not records:
        print(f"no records found under {args.run}", file=sys.stderr)
        return 2
    register = yaml.safe_load(REGISTER_CONFIG.read_text(encoding="utf-8"))
    manual = {
        name for name, spec in register["domains"].items() if spec.get("manual_source")
    }
    omitted = sorted(k for k, rec in records.items() if rec.get("domain") in manual)
    if omitted:
        print(
            f"excluded {len(omitted)} synthetic record(s) reserved for real-page import",
            file=sys.stderr,
        )
        records = {
            k: rec for k, rec in records.items() if rec.get("domain") not in manual
        }
    wanted = set(args.units or [])
    if args.units_file:
        wanted |= {
            line.strip()
            for line in Path(args.units_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    units = (
        [records[u] for u in sorted(wanted) if u in records]
        if wanted
        else pick_units(records, args.per_domain, args.seed)
    )
    if not units:
        print("no units selected", file=sys.stderr)
        return 2
    splits = {str(r["unit_id"]): str(r["split"]) for r in units if r.get("split")}
    split_plan = args.split_plan
    if split_plan is None and args.units_file:
        companion = Path(args.units_file).with_suffix(".jsonl")
        if companion.is_file():
            split_plan = companion
    if split_plan is not None:
        for line in split_plan.read_text(encoding="utf-8").splitlines():
            if line.strip():
                assignment = json.loads(line)
                if assignment.get("split"):
                    splits[str(assignment["unit_id"])] = str(assignment["split"])

    fonts_cfg = yaml.safe_load(
        (ROOT / str(cfg["fixed"]["fonts_inventory"])).read_text(encoding="utf-8")
    )
    # fonts_v1 groups *named OFL families* by typographic role; a family is usable only
    # when fontconfig resolves it to a file on this host (see persdocbench.render.fonts).
    pools = fnt.load_pools(fonts_cfg, installed_family_file)
    usable = fnt.usable_families(pools)
    if len(usable) < int(cfg["fixed"]["families_min"]):
        print(
            f"note: only {len(usable)} of the declared families resolve on this host "
            f"(families_min is {cfg['fixed']['families_min']}); pages name only families "
            "that resolve, so the recipe never disagrees with the pixels",
            file=sys.stderr,
        )
    if not usable:
        print("no usable font family found on this host", file=sys.stderr)
        return 2
    pools = {
        role: (pool or pools.get(fnt.FALLBACK_ROLE) or usable)
        for role, pool in pools.items()
    }
    nastaliq_cap = float(fonts_cfg.get("policy", {}).get("nastaliq_page_share_cap", 0.08))

    dpi = int(args.dpi or cfg["fixed"]["dpi_render"])
    real_images = None
    real_images_record: dict[str, Any] | None = None
    if args.real_images:
        real_images = ri.load_manifest(args.real_images)
        if args.require_approved:
            dropped = len(real_images.unapproved())
            real_images = real_images.approved_only()
            print(
                f"--require-approved: dropped {dropped} image(s) awaiting human clearance",
                file=sys.stderr,
            )
            if real_images.count == 0:
                print(
                    "No curator-approved real images remain.",
                    file=sys.stderr,
                )
        elif real_images.unapproved():
            # Not an error: a smoke-test render may use pending images. But it must say
            # so out loud, and the run record below carries the same fact, because a page
            # holding an unreviewed photograph is not release-eligible (D67) and the
            # render must not be able to look as though it were.
            print(
                f"note: {len(real_images.unapproved())} image(s) in this manifest have "
                "not been cleared by a human; this render is a rehearsal, records "
                "require_approved=false, and must not be released. Re-run with "
                "--require-approved once scripts/review_real_images.py has cleared them.",
                file=sys.stderr,
            )
        manifest_path = Path(args.real_images)
        if manifest_path.is_dir():
            manifest_path /= "manifest.json"
        real_images_record = {
            "manifest": str(manifest_path),
            "sha256": ri.sha256_file(manifest_path) if manifest_path.exists() else "n/v",
            "source": real_images.source,
            "images": real_images.count,
            "per_domain": {k: len(v) for k, v in sorted(real_images.images.items())},
            "curator_approved": real_images.count - len(real_images.unapproved()),
            "require_approved": bool(args.require_approved),
            "aspect_ratio_policy": real_images.aspect_ratio_policy,
        }
        print(
            f"real images: {real_images.count} sourced "
            f"({real_images.count - len(real_images.unapproved())} curator-approved) "
            f"from {real_images.source}",
            file=sys.stderr,
        )
    image_matches = (
        json.loads(args.image_matches.read_text(encoding="utf-8"))
        if args.image_matches else {}
    )
    figure_target = round(len(units) * figure_rate)
    placements = plan_figures(
        units, target=figure_target, seed=args.seed, manifest=real_images,
        matches=image_matches.get("matches") or {},
    )
    print(f"figure plan: {len(placements)}/{figure_target} documents")
    assets_config = cfg["proposed"]["assets"]
    logo_root = args.logos or ROOT / assets_config["roots"]["logos"]
    eligible_logos = (str(rec["unit_id"]) for rec in units if wants_logo(rec, tpl.template_for(str(rec.get("domain", ""))), args.seed))
    logo_plan = logos.assign_logos(logo_root, eligible_logos, seed=args.seed, licences=assets_config["logos_licences_admitted"]) if (args.logos or assets_config["logos_used"]) else {}
    profiles = cfg["proposed"]["profiles"]
    paired = [
        c
        for c in conditions
        if any(effect["name"] == "show_through" for effect in profiles[c]["effects"])
    ]
    initial_conditions = [c for c in conditions if c not in paired]
    if (paired or args.overlays) and "P0" not in initial_conditions:
        initial_conditions.insert(0, "P0")

    rows: list[dict] = []
    with ExitStack() as resources:
        temporary = resources.enter_context(TemporaryDirectory(prefix=".p0-", dir=out_dir))
        executor = resources.enter_context(ProcessPoolExecutor(max_workers=args.jobs)) if args.jobs > 1 else None
        clean_dir = out_dir / "pages" / "P0" if "P0" in conditions else Path(temporary)
        do_render = partial(
            render_job, out_dir=out_dir, cfg=cfg, conditions=initial_conditions,
            seed=args.seed, dpi=dpi, pools=pools, nastaliq_cap=nastaliq_cap,
            overlays=args.overlays, clean_dir=clean_dir, draft_labels=args.draft_labels,
            annotations=args.annotations,
        )
        jobs = ((rec, placements.get(str(rec["unit_id"]), ()), logo_plan.get(str(rec["unit_id"]))) for rec in units)
        for n, row in enumerate(map_jobs(executor, do_render, jobs), start=1):
            rows.append(row)
            if row.get("render_failed"):
                print(
                    f"[{n}/{len(units)}] {row['unit_id']:<28} RENDER FAILED "
                    f"(no rung laid out: {', '.join(row.get('render_errors') or []) or 'unknown'})",
                    file=sys.stderr,
                )
                continue
            flag = (
                "" if row["spilled_pages"] == 0 else f"  SPILLED({row['spilled_pages']})"
            )
            promoted = "" if not row["size_promoted"] else f"-> {row['size_realised']}"
            print(
                f"[{n}/{len(units)}] {row['unit_id']:<28} {row['domain']:<20} "
                f"{row['size']:<13}{promoted:<13} {row['style_instance']:<18} pt={row['font_pt']:<5} "
                f"fig={row['figure_files']}{flag}", flush=True,
            )

        backs = reverse_pages(rows, splits, args.seed) if paired else {}
        do_augment = partial(augment_job, conditions=conditions, paired=paired,
                             out_dir=out_dir, cfg=cfg, seed=args.seed, clean_dir=clean_dir)
        if paired:
            print(f"simulating paired art for {len(rows)} pages", flush=True)
        aug_jobs = ((row, backs.get(row["unit_id"])) for row in rows)
        for row, recipes in zip(rows, map_jobs(executor, do_augment, aug_jobs), strict=True):
            row["recipes"] = recipes

    underfilled = [row for row in rows if row.get("needs_more_text")]
    needs_text = [row for row in underfilled if row["domain"] in REFILL_DOMAINS]
    with (out_dir / "needs-more-text.jsonl").open("w", encoding="utf-8") as handle:
        for row in needs_text:
            fields = {key: row[key] for key in ("unit_id", "domain", "occupied_fraction")}
            handle.write(json.dumps(fields, ensure_ascii=False) + "\n")
    nvidia_exports = write_draft_labels(out_dir, rows, records) if args.draft_labels else 0
    recipe_lines = [json.dumps(recipe) for row in rows for recipe in row["recipes"]]

    (out_dir / "recipes.jsonl").write_text(
        "\n".join(recipe_lines) + "\n", encoding="utf-8"
    )
    figure_documents = sum(r["figure_source"] != "none" for r in rows)
    manifest = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run": str(args.run),
        "real_images": real_images_record,
        "image_matching": {
            "model": image_matches.get("model"),
            "matches_sha256": ri.sha256_file(args.image_matches),
            "minimum_score": image_matches.get("minimum_score"),
        } if args.image_matches else None,
        "rendering_config": str(config_path().relative_to(ROOT)),
        "rendering_config_status": status,
        "purpose": "review" if args.allow_proposed else "standard",
        "amendments": {
            entry["id"]: entry["status"] for entry in cfg.get("amendments", [])
        },
        "conditions": conditions,
        "seed": args.seed,
        "dpi": dpi,
        "jobs": args.jobs,
        "units": len(units),
        "manual_source_domains": sorted(manual),
        "reverse_page_source": {
            "split_plan": str(split_plan) if split_plan else None,
            "units_with_split": sum(r["unit_id"] in splits for r in rows),
            "eligible_pairs": len(backs),
            "p0_exported": "P0" in conditions,
        }
        if paired
        else None,
        "images": sum(len(r["recipes"]) for r in rows),
        "render_failed": sum(1 for r in rows if r.get("render_failed")),
        "spilled": sum(1 for r in rows if r["spilled_pages"]),
        "fit_errors": sum(1 for r in rows if r.get("render_errors")),
        "validation_failed": sum(
            1 for r in rows for rec in r["recipes"] if not rec["validation"].get("ok")
        ),
        "content_fit": {
            "target": cfg["proposed"]["proportions"].get("minimum_content_fill", 0.60),
            "refit_documents": sum(bool(row.get("fill_attempts")) for row in rows),
            "underfilled_documents": len(underfilled),
            "compacted_canvases": sum(bool(row.get("canvas_compacted")) for row in rows),
            "needs_more_text": len(needs_text),
            "queue": "needs-more-text.jsonl",
        },
        "draft_vqa_questions": sum(len(row.get("questions") or []) for row in rows),
        "draft_labels": "draft-labels.jsonl" if args.draft_labels else None,
        "nvidia_vqa": "nvidia-vqa.jsonl" if nvidia_exports else None,
        "nvidia_vqa_documents": nvidia_exports,
        "annotation_files": sum(bool(recipe.get("annotation_file")) for row in rows for recipe in row["recipes"]),
        "archive_logos": len(logo_plan),
        "severity_variation": severity_variation(recipe_lines),
        "figure_coverage": {
            "target_share": figure_rate,
            "target_documents": figure_target,
            "planned_documents": len(placements),
            "documents_with_figure": figure_documents,
            "figures": sum(row["figure_files"] for row in rows),
            "multi_figure_documents": sum(row["figure_files"] > 1 for row in rows),
            "share": figure_documents / len(units),
            "shortfall": max(0, figure_target - figure_documents),
        },
        "figure_source_census": figure_source_census(recipe_lines),
        "page_geometry_and_style": style_census(rows, recipe_lines),
        "layout_families": family_census(rows, BENCHMARK_CONFIG),
    }
    manifest["page_geometry_and_style"]["asset_policy"]["logos"] = {
        "used": bool(logo_plan), "assigned_units": len(logo_plan),
        "collection": "glincker/thesvg", "licences": sorted({logo.licence for logo in logo_plan.values()}),
    }
    for key in ("render_failed", "fit_errors"):
        if manifest[key]:
            print(
                f"WARNING: {key} = {manifest[key]} (see recipes.jsonl / rows.jsonl)",
                file=sys.stderr,
            )
    census = manifest["page_geometry_and_style"]
    if census["page_size_failures"]:
        print(
            f"warning: {len(census['page_size_failures'])} pages rasterised at a size other "
            "than the one their recipe records; the first few are in the manifest",
            file=sys.stderr,
        )
    if census["spilled"]:
        print(
            f"warning: {census['spilled']} pages did not fit one sheet even after the ladder "
            "and the size promotion -- D45 is violated for those units",
            file=sys.stderr,
        )
    if census["two_column_share"] == 0 and len(rows) >= 8:
        print(
            "warning: no page in this run is two-column; the layout axis is not moving "
            "(see the style block of the rendering config)",
            file=sys.stderr,
        )
    signature_share = float((cfg["proposed"].get("signatures") or {}).get("share", 0.0))
    if signature_share > 0 and census["signatures"] == 0 and len(rows) >= 8:
        print(
            "warning: the config admits signatures but none was drawn; either no unit in "
            "this selection belongs to a signed domain or the asset pool is empty",
            file=sys.stderr,
        )
    thin = [
        f"{condition}/{effect}={n}"
        for condition, per in manifest["severity_variation"].items()
        for effect, n in per.items()
        if n == 1 and len(rows) >= 8
    ]
    if thin:
        print(
            "warning: these effects realised one parameter set across every page "
            f"({', '.join(thin)}); degradation that does not vary is not a benchmark",
            file=sys.stderr,
        )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "index.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
