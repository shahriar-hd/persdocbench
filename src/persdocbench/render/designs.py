"""RTL poster, website and sales-document layouts over the shared content blocks."""

from __future__ import annotations

from collections.abc import Mapping
from html import escape
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from persdocbench.content.invoices import TOTAL_ROLES

POSTER = "poster_display"
WEBSITE = "web_page"
INVOICE = "invoice_table"
RECEIPT = "roll_receipt"
DESIGNED_TEMPLATES = {POSTER, WEBSITE, INVOICE, RECEIPT}

# Name, pale background, gradient endpoint, ink and strong accent.
PALETTES = (
    ("terracotta", "#fff4df", "#ffb984", "#341710", "#8a301e"),
    ("jade", "#ecfae5", "#9edccb", "#0a3126", "#146452"),
    ("iris", "#fff0fe", "#ccbcff", "#2e1949", "#57298f"),
    ("saffron", "#fff9dc", "#f6d478", "#302205", "#754213"),
    ("cobalt", "#e5f5ff", "#9ac7ff", "#102d4f", "#154c91"),
)

POSTER_CSS = """
.design-poster { position: relative; padding: 3pt 0; }
.poster-head { border-top: 1.5pt solid var(--accent); padding-top: 16pt; }
.poster-head .doc-title { font-size: 3.5em; line-height: 1.06; margin: 4pt 0 7pt; }
.poster-head .doc-subtitle { color: var(--ink); font-size: 1.65em; line-height: 1.3; }
.poster-mark { display: inline-block; width: 26pt; height: 26pt; padding: 5pt;
    background: var(--accent); border: 2pt solid white; border-radius: 50%; }
.poster-mark img { width: 100%; height: auto; }
.poster-pictures .figure { margin: 14pt 0 8pt; }
.poster-pictures .figure img { max-width: 70%; border-radius: var(--radius); }
.poster-pictures .figcaption { color: var(--ink); font-size: .85em; }
.poster-copy { margin-top: 12pt; border-top: 1pt solid var(--accent); padding: 10pt 0 0; }
.poster-copy .role-body_copy { color: var(--ink); text-align: start; font-size: 1.25em; }
.poster-copy .role-event_details { font-size: 1.1em; }
.poster-copy .role-call_to_action { display: inline-block; background: var(--accent);
    color: white; font-size: 1.13em; border-radius: var(--radius); padding: 5pt 15pt;
    margin: 3pt 0; font-weight: 700; }
.poster-copy .role-fine_print { font-size: .84em; text-align: start; margin-top: 5pt; }
.poster-art-split .poster-hero { display: flex; gap: 14pt; align-items: center; }
.poster-art-split .poster-head { flex: 1; min-width: 0; }
.poster-art-split .poster-pictures { flex: 0 0 43%; min-width: 0; }
.poster-art-split .poster-pictures .figure img { max-width: 100%; }
.poster-gallery .poster-head, .poster-gallery .poster-copy { text-align: center; }
.poster-gallery .poster-copy .role-body_copy { text-align: center; }
.poster-gallery .poster-head { border-top-style: double; }
"""

WEBSITE_CSS = """
.web-shell { background: white; }
.web-nav { background: var(--accent); color: white; padding: 8pt 13pt;
    border-radius: var(--radius) var(--radius) 0 0; }
.web-nav p, .web-nav h2, .web-nav ul { margin: 0; padding: 0; }
.web-nav ul { display: flex; flex-wrap: wrap; gap: 6pt 13pt; list-style: none; }
.web-nav li { margin: 0; border-bottom: 0.6pt solid #ffffff99; }
.web-hero { background: linear-gradient(130deg,var(--pale),var(--wash));
    padding: 17pt 14pt; border-radius: 0 0 var(--radius) var(--radius); }
.web-hero .doc-title { color: var(--ink); font-size: 2.8em; line-height: 1.13; }
.web-hero .doc-subtitle { color: var(--accent); font-size: 1.24em; }
.web-hero .para { text-align: start; }
.web-hero .figure img { border-radius: var(--radius); max-height: 112pt; }
.web-product .web-hero { display: flex; align-items: center; gap: 13pt; }
.web-product .web-intro { flex: 1; min-width: 0; }
.web-product .web-photos { flex: 0 0 39%; min-width: 0; }
.web-product .web-photos .figure img { max-width: 100%; max-height: 140pt; }
.web-features { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 7pt; margin: 10pt 0; }
.web-card { box-sizing: border-box; min-width: 0; padding: 7pt;
    border: 0.8pt solid var(--wash); border-top: 3pt solid var(--accent);
    background: var(--pale); border-radius: var(--radius); }
.web-card h2 { margin-top: 0; color: var(--accent); }
.web-card .para, .web-details .para, .web-footer p { text-align: start; }
.web-details { display: flex; gap: 9pt; margin: 10pt 0; }
.web-details > section { flex: 1; min-width: 0; padding: 7pt 9pt;
    border-inline-start: 1.5pt solid var(--accent); }
.web-footer { background: var(--ink); color: white; padding: 7pt 13pt; }
.web-footer p { margin: 0; }
.web-stack .web-features { grid-template-columns: minmax(0, 1fr); }
.web-stack .web-hero .figure img { max-height: 88pt; }
.web-stack .web-details { display: block; }
@media screen and (max-width: 520px) {
  .web-product .web-hero, .web-details { display: block; }
  .web-features { grid-template-columns: minmax(0, 1fr); }
}
"""

INVOICE_CSS = """
.invoice-head { background: var(--pale); border-top: 3pt solid var(--accent);
    border-bottom: 0.6pt solid var(--accent); padding: 8pt 10pt; }
.invoice-head .doc-title { color: var(--ink); font-size: 2em; font-weight: 700; }
.invoice-head .doc-subtitle { color: var(--accent); margin-bottom: 0; }
.invoice-parties { display: flex; gap: 7pt; margin: 7pt 0; }
.invoice-parties > section { flex: 1; padding: 5pt 7pt; border: 0.6pt solid var(--wash); }
.invoice-meta { padding: 2pt 6pt; background: var(--pale); }
.invoice-lines table { table-layout: fixed; width: 100%; }
.invoice-lines th, .invoice-lines td { overflow-wrap: anywhere; }
.invoice-lines table.data th { background: var(--accent); color: white; }
.invoice-lines tr:nth-child(even) { background: var(--pale); }
.invoice-sheet .invoice-lines :is(td, th):nth-child(1) { width: 6%; }
.invoice-sheet .invoice-lines :is(td, th):nth-child(3) { width: 26%; }
.invoice-sheet .invoice-lines :is(td, th):nth-child(4) { width: 8%; }
.invoice-summary { margin-inline-start: auto; width: 53%; padding: 5pt 7pt;
    border: 0.6pt solid var(--wash); background: var(--pale); }
.invoice-summary .field { justify-content: space-between; }
.invoice-summary .fvalue { border: 0; flex: none; }
.invoice-summary .role-amount_due { background: var(--accent); color: white; padding: 3pt 5pt; }
.invoice-summary .role-amount_due .flabel { color: inherit; }
.invoice-notes { padding: 5pt 0; }
.invoice-notes .role-terms { text-align: start; }
.invoice-signatures ul { display: flex; padding: 0; list-style: none; gap: 8pt; }
.invoice-signatures li { flex: 1; border: 0.6pt dashed var(--accent); text-align: center;
    min-height: 29pt; padding: 4pt; }
"""

RECEIPT_CSS = """
.receipt .invoice-head { text-align: center; border: 0; border-bottom: 1pt dashed #333;
    padding: 3pt 0 5pt; }
.receipt .invoice-head .doc-title { font-size: 1.45em; }
.receipt .invoice-parties { display: block; text-align: center; }
.receipt .invoice-parties > section { border: none; padding: 0; }
.receipt .invoice-meta { border-block: 0.6pt dashed #555; padding: 3pt 0; }
.receipt .field .flabel { min-width: 0; }
.receipt .invoice-lines table.data :is(th, td) { padding: 2.3pt 1pt; font-size: .78em;
    border: none; border-bottom: 0.45pt solid #aaa; }
.receipt .invoice-lines table.data :is(th, td):first-child { width: 27%; }
.receipt .invoice-lines table.data :is(th, td):nth-child(2) { width: 8%; }
.receipt .invoice-lines tbody td:not(:first-child) { text-align: center; }
.receipt .invoice-summary { box-sizing: border-box; width: 100%; }
.receipt .invoice-notes { border-top: 1pt dashed #555; margin-top: 7pt; }
"""


def choose_design(
    template: str, *, variant: int, palette: int, width: float, height: float
) -> dict[str, str]:
    name, pale, wash, ink, accent = PALETTES[palette % len(PALETTES)]
    layout = {
        POSTER: "poster-art-split"
        if width > height
        else ("poster-gallery" if variant % 2 else "poster-vertical"),
        WEBSITE: "web-stack"
        if width < 400
        else ("web-product" if variant % 2 else "web-album"),
        INVOICE: "invoice-sheet",
        RECEIPT: "receipt",
    }[template]
    if template == RECEIPT:
        name, pale, wash, ink, accent = (
            "thermal",
            "#ffffff",
            "#dddddd",
            "#161616",
            "#262626",
        )
    return {
        "layout": layout,
        "theme": name,
        "pale": pale,
        "wash": wash,
        "ink": ink,
        "accent": accent,
        "radius": ("3pt", "8pt", "15pt", "0pt")[variant % 4],
    }


def design_css(template: str, style: Mapping[str, Any]) -> str:
    if template not in DESIGNED_TEMPLATES:
        return ""
    default = choose_design(template, variant=0, palette=0, width=595, height=842)
    design = default | dict(style)
    css = (
        ":root { "
        + " ".join(
            f"--{key}: {design[key]};"
            for key in ("pale", "wash", "ink", "accent", "radius")
        )
        + " }"
        "body { color: var(--ink); }"
    )
    if template == POSTER:
        gradient = (
            f"radial-gradient(circle at 8% 91%, {design['pale']} 0%, transparent 48%),"
            f" radial-gradient(circle at 91% 9%, {design['wash']} 0%, transparent 50%),"
            f" linear-gradient(145deg, {design['pale']}, {design['wash']})"
        )
        heading_family = design.get("heading_family")
        heading_url = design.get("heading_url")
        heading_css = ""
        if heading_family:
            heading_css = f'.poster-head .doc-title {{ font-family: "{heading_family}", sans-serif; }}'
            if heading_url:
                heading_css += f'@font-face {{ font-family: "{heading_family}"; src: url("{heading_url}"); }}'
        return (
            css
            + f"@page {{ background: {gradient}; }}"
            + f"@media screen {{ html {{ background: {gradient}; }} }}"
            + POSTER_CSS
            + heading_css
        )
    if template == WEBSITE:
        return css + WEBSITE_CSS
    return css + INVOICE_CSS + (RECEIPT_CSS if template == RECEIPT else "")


def compose(
    parts: list[tuple[str, str, str]], template: str, style: Mapping[str, Any]
) -> str:
    """Place existing blocks in named slots. Block IDs follow the content record."""
    remaining = list(parts)

    def take(*roles: str, types: tuple[str, ...] = ()) -> str:
        picked = [p for p in remaining if p[0] in roles or p[1] in types]
        remaining[:] = [p for p in remaining if p[0] not in roles and p[1] not in types]
        return "\n".join(markup for _, _, markup in picked)

    def rest() -> str:
        return "\n".join(markup for _, _, markup in remaining)

    layout = escape(str(style.get("layout") or ""), quote=True)
    head = take(types=("title", "subtitle"))
    if template == POSTER:
        emoji = style.get("emoji_src")
        mark = '<span class="poster-mark" aria-hidden="true">'
        if emoji:
            mark += f'<img src="{escape(str(emoji), quote=True)}" alt="">'
        mark += "</span>"
        photos = take(types=("figure",))
        return (
            f'<main class="design-poster {layout}"><div class="poster-hero">'
            f'<header class="poster-head">{mark}{head}</header>'
            + (f'<div class="poster-pictures">{photos}</div>' if photos else "")
            + f'</div><section class="poster-copy">{rest()}'
            "</section></main>"
        )
    if template == WEBSITE:
        nav = take("nav_header")
        intro = take("hero_section")
        photos = take(types=("figure",))
        cards: list[str] = []
        for role, btype, markup in parts:
            if role == "feature_blocks":
                if btype == "heading" or not cards:
                    cards.append(markup)
                else:
                    cards[-1] += markup
        take("feature_blocks")
        details, faq = take("product_details"), take("faq")
        footer = take("footer")
        return (
            f'<main class="web-shell {layout}">'
            + (f'<nav class="web-nav">{nav}</nav>' if nav else "")
            + f'<header class="web-hero"><div class="web-intro">{head}{intro}</div>'
            + (f'<div class="web-photos">{photos}</div>' if photos else "")
            + '</header><div class="web-features">'
            + "".join(f'<section class="web-card">{card}</section>' for card in cards)
            + '</div><div class="web-details">'
            + (f"<section>{details}</section>" if details else "")
            + (f"<section>{faq}</section>" if faq else "")
            + "</div>"
            + rest()
            + (f'<footer class="web-footer">{footer}</footer>' if footer else "")
            + "</main>"
        )

    seller, buyer = take("seller"), take("buyer")
    meta, items = take("invoice_details"), take("line_items")
    totals, notes = take(*TOTAL_ROLES), take("payment", "terms")
    signatures = take("signatures")
    return (
        f'<main class="{layout}"><header class="invoice-head">{head}</header>'
        '<div class="invoice-parties">'
        + (f"<section>{seller}</section>" if seller else "")
        + (f"<section>{buyer}</section>" if buyer else "")
        + f'</div><div class="invoice-meta">{meta}</div>'
        f'<section class="invoice-lines">{items}</section>'
        f'<section class="invoice-summary">{totals}</section>'
        f'<section class="invoice-notes">{notes}</section>'
        f'<section class="invoice-signatures">{signatures}</section>' + rest() + "</main>"
    )


def write_emoji(path: Path, emoji: str, font_path: str | None) -> bool:
    """Write a decorative bitmap so the emoji stays outside OCR transcription."""
    if not font_path:
        return False
    try:
        font = ImageFont.truetype(font_path, 109)
        if font.getname()[0] != "Noto Color Emoji":
            return False
        left, top, right, bottom = font.getbbox(emoji)
        image = Image.new("RGBA", (round(right - left), round(bottom - top)))
        ImageDraw.Draw(image).text((-left, -top), emoji, font=font, embedded_color=True)
        bbox = image.getbbox()
        if bbox:
            image.crop(bbox).save(path)
            return True
    except (OSError, ValueError):
        pass
    return False
