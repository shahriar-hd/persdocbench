#!/usr/bin/env python
"""Render Gate-4 pages: HTML -> one-page PDF -> P0/P1a/P1b images + recipes.

This is the Gate-4 replacement for the placeholder renderer in
``scripts/render_samples.py``. For every unit it

1. builds the page from the unit's structured blocks using
   :mod:`persdocbench.render.templates` (role -> CSS class, never role text);
2. places a generated illustration in every image slot
   (:mod:`persdocbench.render.figures`), labelled ``generated_illustration``;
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
import sys
import zlib
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fitz  # noqa: E402  (PyMuPDF: rasterise + box extraction, render extra)
import numpy as np  # noqa: E402
import weasyprint  # noqa: E402  (render extra)
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

# Reuse the fontconfig resolver and the table-box reader from the Gate-3 script so
# the two renderers cannot disagree about what a font family resolves to.
from render_samples import font_file  # noqa: E402

from persdocbench.content.blocks import page_words  # noqa: E402
from persdocbench.content.runs import run_records  # noqa: E402
from persdocbench.render import augment as aug  # noqa: E402
from persdocbench.render import figures as figs  # noqa: E402
from persdocbench.render import fonts as fnt  # noqa: E402
from persdocbench.render import recipe as rc  # noqa: E402
from persdocbench.render import templates as tpl  # noqa: E402


def config_path() -> Path:
    return ROOT / "configs/content/rendering_v1.yaml"


# The Gate-2 benchmark config is read for one thing only: the layout-family target the
# realised cross-tab is reported against. It is not an input to how a page is rendered.
BENCHMARK_CONFIG = ROOT / "configs/benchmark/benchmark_v1.yaml"


def load_config() -> dict:
    return yaml.safe_load(config_path().read_text(encoding="utf-8"))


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


def _size_dimensions(name: str) -> tuple[str, str]:
    """``A4_landscape`` -> ``("A4", "landscape")``."""
    if name.endswith("_landscape"):
        return name[: -len("_landscape")], "landscape"
    if name.endswith("_portrait"):
        return name[: -len("_portrait")], "portrait"
    return name, "portrait"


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
) -> tuple[str, dict[str, int], int, int]:
    """Return ``(html_document, render_counts, n_figures, n_fig_files)``."""
    fig_dir = out_dir / "assets" / unit_id
    fig_dir.mkdir(parents=True, exist_ok=True)
    kind = figs.figure_kind_for(domain)
    made: dict[str, str] = {}

    def figure_src(block: dict) -> str | None:
        # Figures are a pure function of (kind, seed): a re-render must produce the same
        # pixels, so the seed is derived from the unit, not from the clock.
        idx = len(made)
        caption = str(block.get("caption") or "")
        seed = zlib.crc32(f"{idx}|{unit_id}".encode())
        path = fig_dir / f"fig-{idx}.png"
        width = 900
        height = int(figure_height(width, str(block.get("role") or ""), caption))
        figs.figure_image(kind, seed=seed, width=width, height=height).save(path, "PNG")
        made[str(path)] = kind
        return f"assets/{unit_id}/{path.name}"

    blocks = list(rec.get("blocks") or [])
    body, counts = tpl.render_blocks(blocks, figure_src=figure_src)
    css = tpl.page_css(
        size=size,
        orientation=_size_dimensions(size)[1],
        margin_cm=margin_cm,
        font_pt=font_pt,
        family=family,
        template=template,
    )
    doc = tpl.document_html(body, css=css, title=unit_id)
    return doc, counts, counts.get("figure", 0), len(made)


def figure_height(width: int, role: str, caption: str) -> int:
    """Figure aspect ratio, seeded by the caption so it is stable per figure."""
    r = zlib.crc32(f"{role}|{caption}".encode()) & 0xFFFF
    return int(width * (0.42 + (r % 1000) / 1000.0 * 0.55))


# --------------------------------------------------------------------------- #
# PDF -> PNG with a one-page fit ladder (D45)
# --------------------------------------------------------------------------- #
FIT_LADDER: tuple[tuple[float, float], ...] = (
    (11.0, 1.8),
    (10.5, 1.6),
    (10.0, 1.5),
    (9.5, 1.4),
    (9.0, 1.3),
    (8.5, 1.2),
)


def _render_pdf(doc: str, base_url: Path) -> bytes:
    return weasyprint.HTML(string=doc, base_url=str(base_url)).write_pdf()


def fit_one_page(
    rec: dict, *, out_dir: Path, unit_id: str, base_url: Path, page_opts: dict[str, Any]
) -> tuple[bytes, float, float, int, int, dict[str, int], int, int]:
    """Walk the ladder until the document occupies exactly one page."""
    first_spill = 0
    last = b""
    counts: dict[str, int] = {}
    nfig = nfiles = 0
    for attempts, (font_pt, margin_cm) in enumerate(FIT_LADDER, start=1):
        doc, counts, nfig, nfiles = build_page(
            rec,
            out_dir=out_dir,
            unit_id=unit_id,
            font_pt=font_pt,
            margin_cm=margin_cm,
            **page_opts,
        )
        pdf = _render_pdf(doc, base_url)
        with fitz.open(stream=pdf, filetype="pdf") as handle:
            pages = handle.page_count
        if attempts == 1:
            first_spill = 0 if pages == 1 else pages
        if pages == 1:
            return pdf, font_pt, margin_cm, 0, attempts, counts, nfig, nfiles
        last = pdf
    return (
        last,
        FIT_LADDER[-1][0],
        FIT_LADDER[-1][1],
        first_spill or 2,
        len(FIT_LADDER),
        counts,
        nfig,
        nfiles,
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
    family, font_role = fnt.choose_font(domain, unit_id, seed, pools, nastaliq_cap)
    # The ladder owns font size and margin (D45); the config range is the
    # envelope the ladder must stay inside, checked by validate_rendering_config.
    pdf_bytes, fit_pt, fit_margin, spilled, attempts, counts, nfig, nfiles = fit_one_page(
        rec,
        out_dir=out_dir,
        unit_id=unit_id,
        base_url=out_dir,
        page_opts={
            "size": size,
            "template": template,
            "family": family,
            "domain": domain,
        },
    )
    pdf_path = out_dir / "pdfs" / f"{unit_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(pdf_bytes)

    gray_share = float(cfg["proposed"]["colours"]["grayscale_share"])
    mode = str(rng.choice(["rgb", "grayscale"], p=[1.0 - gray_share, gray_share]))
    recipes: list[dict] = []
    with fitz.open(pdf_path) as doc:
        pix = doc[0].get_pixmap(dpi=dpi)
        base = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    if mode == "grayscale":
        base = base.convert("L").convert("RGB")
    base.info["dpi"] = (float(dpi), float(dpi))

    for condition in conditions:
        profile = cfg["proposed"]["profiles"][condition]
        # The augmentation seed must depend on the *unit*, not only on the run: keyed on the
        # run seed alone, every page in a condition receives the identical severity, and a
        # probability of 0.5 becomes a single global coin flip (measured: one param set over
        # 48 pages, and show_through never applied at all).
        aug_seed = int(
            _rng_for(f"augment|{condition}", unit_id, seed).integers(0, 2**31 - 1)
        )
        result = aug.apply_profile(base, profile, seed=aug_seed, base_dpi=dpi)
        image = result.image
        if mode == "grayscale":
            image = image.convert("L").convert("RGB")
        png_path = out_dir / "pages" / condition / f"{unit_id}_p0.png"
        png_path.parent.mkdir(parents=True, exist_ok=True)
        record = aug.save_png(image, png_path, dpi=result.effective_dpi)
        validation = aug.validate_image(image)
        content = rec.get("text_sha256") or (
            (rec.get("blocks") or [{}])[0].get("sha256") if rec.get("blocks") else None
        )
        recipes.append(
            rc.build_recipe(
                unit_id=unit_id,
                condition=condition,
                geometry={
                    "page": _size_dimensions(size)[0],
                    "orientation": _size_dimensions(size)[1],
                    "dpi": result.effective_dpi,
                    "render_dpi": dpi,
                    "spilled_pages": spilled,
                    "fit_attempts": attempts,
                },
                typography={
                    "family": family,
                    "role": font_role,
                    "pt": fit_pt,
                    "margin_cm": fit_margin,
                    "template": template,
                    "columns": tpl.TEMPLATE_COLUMNS.get(template, 1),
                },
                content_link={
                    "text_sha256": content or "n/v",
                    # The stored `words` is measured on the raw answer, not on the page, and
                    # must not be used as a rendering check (D59); `page_words` counts the
                    # fields the page actually carries.
                    "words": int(rec.get("words") or 0),
                    "page_words": page_words(rec),
                    "blocks": len(rec.get("blocks") or []),
                    "figure_slots": nfig,
                    "figure_source": "generated_illustration" if nfig else "none",
                    "render_counts": counts,
                },
                augmentation={
                    "profile": condition,
                    "seed": aug_seed,
                    "effects": result.effects,
                },
                image={**record, "colour": mode},
                validation=validation,
            )
        )
    out: dict[str, Any] = {
        "unit_id": unit_id,
        "domain": domain,
        "size": size,
        "template": template,
        "family": family,
        "font_role": font_role,
        "font_pt": round(fit_pt, 2),
        "margin_cm": round(fit_margin, 2),
        "colour": mode,
        "fit_attempts": attempts,
        "spilled_pages": spilled,
        "figure_slots": nfig,
        "figure_files": nfiles,
        "recipes": recipes,
    }
    if overlays:
        lines, paras, boxes, tables = boxes_from_pdf(pdf_path, dpi)
        overlay_path = out_dir / "overlays" / f"{unit_id}_p0.png"
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        write_overlay(out_dir / "pages" / "P0" / f"{unit_id}_p0.png", boxes, overlay_path)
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="merged run directory")
    ap.add_argument(
        "--out", required=True, help="output directory (absolute or under ROOT)"
    )
    ap.add_argument("--per-domain", type=int, default=None)
    ap.add_argument("--units", nargs="*", default=None)
    ap.add_argument("--units-file", default=None)
    ap.add_argument("--conditions", default="P0,P1a,P1b")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dpi", type=int, default=None, help="default: fixed.dpi_render")
    ap.add_argument("--overlays", action="store_true")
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

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for condition in conditions:
        if condition not in cfg["proposed"]["profiles"]:
            print(f"unknown condition {condition!r}", file=sys.stderr)
            return 2

    records = run_records(Path(args.run))
    if not records:
        print(f"no records found under {args.run}", file=sys.stderr)
        return 2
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

    fonts_cfg = yaml.safe_load(
        (ROOT / str(cfg["fixed"]["fonts_inventory"])).read_text(encoding="utf-8")
    )
    # fonts_v1 groups *named OFL families* by typographic role; a family is usable only
    # when fontconfig resolves it to a file on this host (see persdocbench.render.fonts).
    pools = fnt.load_pools(fonts_cfg, font_file)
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
    rows: list[dict] = []
    recipe_lines: list[str] = []
    for n, rec in enumerate(units, start=1):
        row = render_unit(
            rec,
            out_dir=out_dir,
            cfg=cfg,
            conditions=conditions,
            seed=args.seed,
            dpi=dpi,
            pools=pools,
            nastaliq_cap=nastaliq_cap,
            overlays=args.overlays,
        )
        rows.append(row)
        recipe_lines.extend(json.dumps(r) for r in row["recipes"])
        flag = "" if row["spilled_pages"] == 0 else f"  SPILLED({row['spilled_pages']})"
        print(
            f"[{n}/{len(units)}] {row['unit_id']:<28} {row['domain']:<20} {row['size']:<13} "
            f"{row['template']:<16} pt={row['font_pt']:<5} fig={row['figure_slots']}{flag}"
        )

    (out_dir / "recipes.jsonl").write_text(
        "\n".join(recipe_lines) + "\n", encoding="utf-8"
    )
    manifest = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run": str(args.run),
        "rendering_config": str(config_path().relative_to(ROOT)),
        "rendering_config_status": status,
        "conditions": conditions,
        "seed": args.seed,
        "dpi": dpi,
        "units": len(units),
        "images": sum(len(r["recipes"]) for r in rows),
        "spilled": sum(1 for r in rows if r["spilled_pages"]),
        "validation_failed": sum(
            1 for r in rows for rec in r["recipes"] if not rec["validation"].get("ok")
        ),
        "severity_variation": severity_variation(recipe_lines),
        "layout_families": family_census(rows, BENCHMARK_CONFIG),
    }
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
