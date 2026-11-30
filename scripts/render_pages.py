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
import subprocess
import sys
import zlib
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, datetime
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

from persdocbench.content.blocks import page_words  # noqa: E402
from persdocbench.content.runs import run_records  # noqa: E402
from persdocbench.render import assets as ast  # noqa: E402
from persdocbench.render import augment as aug  # noqa: E402
from persdocbench.render import designs, fit  # noqa: E402
from persdocbench.render import figures as figs  # noqa: E402
from persdocbench.render import fonts as fnt  # noqa: E402
from persdocbench.render import real_images as ri  # noqa: E402
from persdocbench.render import recipe as rc  # noqa: E402
from persdocbench.render import style as sty  # noqa: E402
from persdocbench.render import templates as tpl  # noqa: E402


def config_path() -> Path:
    return ROOT / "configs/content/rendering_v1.yaml"


# The Gate-2 benchmark config is read for one thing only: the layout-family target the
# realised cross-tab is reported against. It is not an input to how a page is rendered.
BENCHMARK_CONFIG = ROOT / "configs/benchmark/benchmark_v1.yaml"
REGISTER_CONFIG = ROOT / "configs/content/register_v1.yaml"


def load_config() -> dict:
    return yaml.safe_load(config_path().read_text(encoding="utf-8"))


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
    dpi: int = 0,
    signature_src: str | None = None,
    signature_width_pct: float = 22.0,
    real_images: Any = None,
) -> tuple[str, dict[str, int], dict[str, Any]]:
    """Return ``(html_document, render_counts, figure_report)``.

    ``figure_report`` says what actually went into the figure slots -- a drawn
    illustration, a real attributed image, or nothing -- because a page that draws a
    stand-in and a page that shows a sourced photograph are different evidence and
    the recipe must not describe them with one word (D40, D69/A4).
    """
    fig_dir = out_dir / "assets" / unit_id
    fig_dir.mkdir(parents=True, exist_ok=True)
    made: dict[str, str] = {}
    report: dict[str, Any] = {
        "slots": 0,
        "generated": 0,
        "real": 0,
        "placeholder": 0,
        "kinds": [],
        "credits": [],
        "placed_sha256": {},
    }

    def use_real_image(block: dict, idx: int) -> str | None:
        """Place a sourced real image for this slot, or return ``None``.

        ``None`` is a legitimate answer and stays one: the slot is left empty and the
        recipe says ``none``. Falling back to a drawn illustration here would be
        exactly the substitution D69 forbids.
        """
        if real_images is None:
            return None
        caption = str(block.get("caption") or block.get("text") or "")
        title = next(
            (b.get("text") for b in rec.get("blocks", []) if b.get("type") == "title"),
            "",
        )
        img = ri.pick_for_slot(
            real_images,
            domain,
            index=idx,
            seed=zlib.crc32(unit_id.encode()),
            topic=rec.get("image_topic"),
            context=caption or str(title or ""),
        )
        if img is None:
            return None
        src = real_images.resolve(img)
        if not src.is_file() or ri.sha256_file(src) != img.sha256:
            return None
        max_w = max(160, round(900 * float(figure_scale)))
        drawn_h = figure_height(
            max_w, str(block.get("role") or ""), str(block.get("caption") or "")
        )
        try:
            with Image.open(src) as original:
                handle = ImageOps.exif_transpose(original).convert("RGB")
                fit_w, fit_h, _scaled = ri.aspect_policy_fit(
                    handle.width, handle.height, max_w, drawn_h
                )
                target = fig_dir / f"real-{idx}.png"
                handle.resize((fit_w, fit_h), Image.Resampling.LANCZOS).save(
                    target, "PNG"
                )
        except (OSError, ValueError):
            # A real image that cannot be decoded is dropped, not replaced: a decoder
            # failure is not a licence to draw something and call it sourced.
            return None
        rel = f"assets/{unit_id}/{target.name}"
        made[rel] = "real_source"
        report["real"] += 1
        report["kinds"].append("real_source")
        report["credits"].append(img)
        report["placed_sha256"][img.path] = ri.sha256_file(target)
        return rel

    def figure_src(block: dict) -> str | None:
        # Figures are a pure function of (kind, seed, width, height): a re-render must
        # produce the same pixels, so the seed is derived from the unit, not from the clock.
        # The kind rotates through the domain's pool so two figures on one page differ.
        idx = report["slots"]
        report["slots"] += 1
        real = use_real_image(block, idx)
        if real is not None:
            return real
        kind = figs.figure_kind_for(domain, index=idx)
        if kind == figs.NONE_KIND:
            # The caption remains part of the content and the slot is recorded as empty.
            report["placeholder"] += 1
            report["kinds"].append("none")
            return None
        caption = str(block.get("caption") or "")
        seed = zlib.crc32(f"{idx}|{unit_id}".encode())
        path = fig_dir / f"fig-{idx}.png"
        width = max(160, round(900 * float(figure_scale)))
        # The bound is a property of the sheet, so it is recomputed per rung: a page that
        # is promoted to a larger sheet may lawfully carry a taller figure.
        max_px = 0
        if dpi > 0:
            cap_pt = tpl.figure_max_height_pt(str(size), margin_cm)
            max_px = round(cap_pt / 72.0 * dpi)
        height = int(
            figure_height(width, str(block.get("role") or ""), caption, max_height=max_px)
        )
        figs.figure_image(kind, seed=seed, width=width, height=height).save(path, "PNG")
        made[str(path)] = kind
        report["generated"] += 1
        report["kinds"].append(kind)
        return f"assets/{unit_id}/{path.name}"

    blocks = list(rec.get("blocks") or [])
    # `block_ids` writes a stable id per content block: Gate-5's ground truth is derived
    # from the layout tree, and the id is what ties a box back to the block it came from.
    body, counts = tpl.render_blocks(
        blocks, figure_src=figure_src, block_ids=True, template=template, design=design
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
    )
    doc = tpl.document_html(body, css=css, title=unit_id)
    report["files"] = len(made)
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


def figure_height(width: int, role: str, caption: str, *, max_height: int = 0) -> int:
    """Figure aspect ratio, seeded by the caption so it is stable per figure.

    ``max_height`` is the pixel height of the page's declared figure bound
    (:func:`persdocbench.render.templates.figure_max_height_pt` at this render DPI). The
    bitmap is clipped to it so the drawn image is the laid-out image; the CSS bound stays
    in the stylesheet as the hard stop for any image the renderer does not draw itself.
    """
    r = zlib.crc32(f"{role}|{caption}".encode()) & 0xFFFF
    height = int(width * (0.42 + (r % 1000) / 1000.0 * 0.55))
    if max_height > 0:
        height = min(height, int(max_height))
    return max(32, height)


# --------------------------------------------------------------------------- #
# PDF -> PNG with a one-page fit ladder (D45)
# --------------------------------------------------------------------------- #
def _render_pdf(doc: str, base_url: Path) -> bytes:
    return weasyprint.HTML(string=doc, base_url=str(base_url)).write_pdf()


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
    real_images: Any = None,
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
    render_dpi = int(opts.pop("dpi", 0) or 0)
    margin_scale = float(opts.pop("margin_scale", 1.0))
    height_growth = float(opts.pop("height_growth", 1.0))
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
    for attempts, (size, font_pt, margin_cm, figure_scale) in enumerate(plan, start=1):
        margin_cm = round(margin_cm * margin_scale, 3)
        doc, counts, fig_report = build_page(
            rec,
            out_dir=out_dir,
            unit_id=unit_id,
            font_pt=font_pt,
            margin_cm=margin_cm,
            figure_scale=max(fit.MIN_FIGURE_SCALE, figure_scale * style_scale),
            dpi=render_dpi,
            real_images=real_images,
            **{**opts, "size": size},
        )
        try:
            pdf = _render_pdf(doc, base_url)
        except Exception as exc:  # a layout engine failure is data, not a crash
            # weasyprint can abort a page it cannot lay out (assert not page_is_empty). On
            # 2026-11-25 that ended a 1,500-unit run at unit 31. A rung that cannot be laid
            # out is a rung that failed: record it and walk on, so one degenerate page can
            # never destroy an unattended 4,500-image run.
            render_errors.append(f"{size}:{type(exc).__name__}")
            reached = (size, font_pt, margin_cm, figure_scale)
            continue
        with fitz.open(stream=pdf, filetype="pdf") as handle:
            pages = handle.page_count
        reached = (size, font_pt, margin_cm, figure_scale)
        if attempts == 1:
            first_spill = 0 if pages == 1 else pages
        if pages == 1:
            fig_report["html"] = doc
            geometry = fit.geometry_meta(nominal, len(plan), attempts, reached)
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
) -> dict:
    unit_id = page["unit_id"]
    dpi = page["geometry"]["render_dpi"]
    mode = page["image"]["colour"]
    context: dict[str, Any] = {"unit_id": unit_id, "seed": seed, "condition": condition}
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
    return rc.build_recipe(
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
    real_images: Any = None,
    clean_dir: Path | None = None,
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
    design: dict[str, Any] = {}
    if template in designs.DESIGNED_TEMPLATES:
        design_rng = _rng_for("design", unit_id, seed)
        width, height = tpl.page_dimensions_pt(size)
        design = designs.choose_design(
            template,
            variant=page_style.variant,
            palette=int(design_rng.integers(len(designs.PALETTES))),
            width=width,
            height=height,
        )
        page_style = replace(
            page_style, columns=1, border=0, font_style="normal", font_weight=400
        )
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
    )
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
            "dpi": dpi,
            "signature_src": signature_src,
            "signature_width_pct": signature_pct,
        },
        real_images=real_images,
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
            "page_words": page_words(rec),
            "blocks": len(rec.get("blocks") or []),
            "image_topic": rec.get("image_topic"),
            "document_variant": rec.get("document_variant"),
            "figure_slots": int(fig_report["slots"]),
            # What the slot *holds*, not what the pipeline can draw: a sourced
            # photograph, a drawn illustration, both, or nothing (D40/D69).
            "figure_source": str(fig_report["source"]),
            "figure_kinds": list(fig_report["kinds"]),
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
            "render_counts": counts,
        },
        image={"colour": mode},
    )
    recipes = [
        write_condition(
            base,
            page,
            out_dir=out_dir,
            condition=condition,
            cfg=cfg,
            seed=seed,
            clean_dir=clean_dir,
        )
        for condition in conditions
    ]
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
    }
    if overlays:
        lines, paras, boxes, tables = boxes_from_pdf(pdf_path, dpi)
        overlay_path = out_dir / "overlays" / f"{unit_id}_p0.png"
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        p0_dir = clean_dir or out_dir / "pages" / "P0"
        write_overlay(p0_dir / f"{unit_id}_p0.png", boxes, overlay_path)
        out["boxes"] = {
            "lines": len(lines),
            "paragraphs": len(paras),
            "figures_or_tables": len(boxes),
            "tables": len(tables),
            "bbox_source": "render_time_pdf_boxes",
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
    ap.add_argument(
        "--real-images",
        default=None,
        help=(
            "directory holding a real-image manifest.json (scripts/fetch_real_images.py). "
            "Slots with a sourced image are drawn from it and recorded as real_source; "
            "slots without one are left empty. Never falls back to a drawing (D40/D69)."
        ),
    )
    ap.add_argument(
        "--require-approved",
        action="store_true",
        help=(
            "only use real images a human has cleared (curator_approved, D67). "
            "An unapproved image is dropped, so its slot holds whatever the domain's "
            "kind allows instead -- a drawn stand-in, labelled generated_illustration, "
            "or nothing at all -- and never a photograph that has not been reviewed."
        ),
    )
    ap.add_argument("--allow-proposed", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config()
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
                    "no curator-approved real images remain; no slot will be filled from "
                    "this manifest. Each slot then holds its generated stand-in (recorded "
                    "as generated_illustration) or stays empty -- never an unreviewed "
                    "photograph, and never a drawing recorded as real_source",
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
    with TemporaryDirectory(prefix=".p0-", dir=out_dir) as temporary:
        clean_dir = out_dir / "pages" / "P0" if "P0" in conditions else Path(temporary)
        for n, rec in enumerate(units, start=1):
            row = render_unit(
                rec,
                out_dir=out_dir,
                cfg=cfg,
                conditions=initial_conditions,
                seed=args.seed,
                dpi=dpi,
                pools=pools,
                nastaliq_cap=nastaliq_cap,
                overlays=args.overlays,
                real_images=real_images,
                clean_dir=clean_dir,
            )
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
                f"fig={row['figure_slots']}{flag}"
            )

        backs = reverse_pages(rows, splits, args.seed) if paired else {}
        for row in rows:
            recipes = {r["condition"]: r for r in row["recipes"]}
            if paired and "P0" in recipes:
                clean = recipes["P0"]
                base = aug.load_image(clean_dir / clean["image"]["file"])
                print(f"reverse-page profiles: {row['unit_id']}", flush=True)
                for condition in paired:
                    recipes[condition] = write_condition(
                        base,
                        clean,
                        out_dir=out_dir,
                        condition=condition,
                        cfg=cfg,
                        seed=args.seed,
                        clean_dir=clean_dir,
                        back=backs.get(row["unit_id"]),
                    )
            row["recipes"] = [recipes[c] for c in conditions if c in recipes]
    recipe_lines = [json.dumps(recipe) for row in rows for recipe in row["recipes"]]

    (out_dir / "recipes.jsonl").write_text(
        "\n".join(recipe_lines) + "\n", encoding="utf-8"
    )
    manifest = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run": str(args.run),
        "real_images": real_images_record,
        "rendering_config": str(config_path().relative_to(ROOT)),
        "rendering_config_status": status,
        "purpose": "review" if args.allow_proposed else "standard",
        "amendments": {
            entry["id"]: entry["status"] for entry in cfg.get("amendments", [])
        },
        "conditions": conditions,
        "seed": args.seed,
        "dpi": dpi,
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
        "severity_variation": severity_variation(recipe_lines),
        "figure_source_census": figure_source_census(recipe_lines),
        "page_geometry_and_style": style_census(rows, recipe_lines),
        "layout_families": family_census(rows, BENCHMARK_CONFIG),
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
