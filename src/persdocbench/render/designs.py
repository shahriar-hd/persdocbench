"""RTL poster, website and sales-document layouts over the shared content blocks."""

from __future__ import annotations

import re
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
POSTER_LAYOUTS = ("poster-vertical", "poster-art-split", "poster-gallery", "poster-art-first", "poster-banded", "poster-frame")
WEBSITE_LAYOUTS = ("web-album", "web-product", "web-stack", "web-sidebar", "web-reverse", "web-feature-first")
DISPLAY_LAYOUT_COUNT = 54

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
.poster-head .doc-title { font-size: var(--hero-type); line-height: 1.06; margin: 4pt 0 7pt; }
.poster-head .doc-subtitle { color: var(--ink); font-size: 1.65em; line-height: 1.3; }
.poster-mark { display: inline-block; width: 26pt; height: 26pt; padding: 5pt;
    background: var(--accent); border: 2pt solid white; border-radius: 50%; }
.poster-mark img { width: 100%; height: auto; }
.poster-pictures .figure { margin: 14pt 0 8pt; }
.poster-pictures .figure img { border-radius: var(--radius); }
.poster-copy { margin-top: 12pt; border-top: 1pt solid var(--accent); padding: 10pt 0 0; }
.poster-copy .role-body_copy { color: var(--ink); text-align: start; font-size: 1.25em; }
.poster-copy .role-event_details { font-size: 1.1em; }
.poster-copy .role-call_to_action { display: inline-block; background: var(--accent);
    color: white; font-size: 1.13em; border-radius: var(--radius); padding: 5pt 15pt;
    margin: 3pt 0; font-weight: 700; }
.poster-copy .role-fine_print { font-size: .84em; text-align: start; margin-top: 5pt; }
.poster-art-split .poster-hero { display: flex; gap: 14pt; align-items: center; }
.poster-art-split .poster-head { flex: 1; min-width: 0; }
.poster-art-split .poster-pictures { flex: 0 0 var(--hero-width); min-width: 0; }
.poster-gallery .poster-head, .poster-gallery .poster-copy { text-align: center; }
.poster-gallery .poster-copy .role-body_copy { text-align: center; }
.poster-gallery .poster-head { border-top-style: double; }
.poster-art-first .poster-hero { display: flex; flex-direction: column-reverse; }
.poster-art-first .poster-head { margin-top: 9pt; }
.poster-banded .poster-head { background: var(--accent); color:white; padding: 12pt 14pt; }
.poster-banded .poster-head .doc-subtitle { color: white; }
.poster-banded .poster-copy { background: var(--pale); padding-inline: 10pt; }
.poster-frame { border: 1.2pt solid var(--accent); padding: 12pt; }
.poster-frame .poster-head { border-top: 0; padding-top: 0; }
.poster-copy-grid .poster-copy { display: grid; grid-template-columns: 5fr 3fr; gap: 4pt 10pt; }
.poster-copy-grid .poster-copy .role-body_copy { grid-column: span 2; }
.poster-copy-rail .poster-copy { width: 76%; margin-inline-start: auto; border-inline-end: 3pt solid var(--accent); padding-inline-end: 9pt; }
.poster-hero { padding-block: var(--hero-pad); }
.poster-stack .poster-head { border:0; text-align:center; padding:18pt 12pt; }
.poster-stack .doc-title { font-size:calc(var(--hero-type) * 1.12); text-align:center; }
.poster-stack .poster-copy { width:auto; margin-left:0; margin-right:0;
    padding-left:8%; padding-right:8%; text-align:center; }
.poster-columns { display:flex; gap:14pt; align-items:stretch; }
.poster-columns .poster-rail { flex:0 0 var(--hero-width); background:var(--accent); padding:12pt 7pt; border-radius:0 40pt 4pt 0; }
.poster-columns .poster-rail figure { width:100%; margin:auto; }
.poster-columns .poster-main { flex:1; min-width:0; }
.poster-columns .poster-head { padding-top:5pt; }
.poster-cover .poster-hero { position:relative; display:block; padding:0; }
.poster-cover .poster-head { position:relative; width:75%; box-sizing:border-box; border:0; padding:16pt 13pt; }
.poster-cover-with-photo .poster-head { color:white; background:#141b25e8; }
.poster-cover-with-photo .doc-subtitle { color:white; }
.poster-cover .poster-backdrop { position:absolute; top:0; right:0; bottom:0; left:0; overflow:hidden; }
.poster-cover .poster-backdrop figure { position:absolute; top:0; right:0; bottom:0; left:0; margin:0; width:100%; height:100%; }
.poster-cover .poster-backdrop img { width:100%; height:100%; max-height:none; object-fit:cover; }
.poster-cover .poster-copy { background:var(--pale); padding:8pt 12pt; }
.poster-ribbon .poster-head { border:0; border-inline-start:9pt solid var(--accent); padding:12pt 14pt; }
.poster-ribbon .poster-copy { padding:6pt 12pt; background:var(--wash); }
.poster-ribbon .poster-details { display:flex; justify-content:space-between; gap:9pt; margin-top:9pt; }
.poster-ribbon .poster-details>* { flex:1; padding:5pt 8pt; border-bottom:2pt solid var(--accent); }
.poster-art-first .poster-panorama { background:var(--accent); padding:8pt; }
.poster-art-first .poster-panorama figure { width:92%; }
.poster-art-first .poster-head { border-top:0; border-bottom:2pt solid var(--accent); padding:8pt 0; }
.poster-shape { position:absolute; width:43%; height:85pt; z-index:-1; inset-inline-end:0; top:1pt; background:var(--wash); }
.poster-shape-arc { border-radius:0 48pt 48pt 0; }
.poster-shape-wedge { transform:skewX(-18deg); }
.poster-shape-disc { width:90pt; height:90pt; border-radius:50%; }
.poster-art-split .poster-hero, .poster-art-first .poster-hero { display:block; }
"""

WEBSITE_CSS = """
.web-shell { background: white; }
.web-nav { background: var(--accent); color: white; padding: 8pt 13pt;
    border-radius: var(--radius) var(--radius) 0 0; }
.web-nav p, .web-nav h2, .web-nav ul { margin: 0; padding: 0; }
.web-nav ul { display: flex; flex-wrap: wrap; gap: 6pt 13pt; list-style: none; }
.web-nav li { margin: 0; border-bottom: 0.6pt solid #ffffff99; }
.web-hero { background: linear-gradient(130deg,var(--pale),var(--wash));
    padding: var(--hero-pad) 14pt; border-radius: 0 0 var(--radius) var(--radius); }
.web-hero .doc-title { color: var(--ink); font-size: var(--hero-type); line-height: 1.13; }
.web-hero .doc-subtitle { color: var(--accent); font-size: 1.24em; }
.web-hero .para { text-align: start; }
.web-hero .figure img { border-radius: var(--radius); }
:is(.web-product, .web-reverse) .web-hero { display: flex; align-items: center; gap: 13pt; }
.web-reverse .web-hero { flex-direction: row-reverse; }
.web-product .web-intro { flex: 1; min-width: 0; }
:is(.web-product, .web-reverse) .web-photos { flex: 0 0 var(--hero-width); min-width: 0; }
.web-features { display: grid; grid-template-columns: repeat(var(--grid-count), minmax(0, 1fr));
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
.web-stack .web-hero { border-inline-start: 8pt solid var(--accent); background: var(--pale); }
.web-stack .web-details { display: block; }
.web-sidebar { display:grid; grid-template-columns: 1fr 3fr; gap: 9pt; }
.web-sidebar .web-nav { grid-column: 1; grid-row: 1 / span 2; }
.web-sidebar .web-nav ul { display:block; }
.web-sidebar .web-hero, .web-sidebar .web-features { grid-column:2; }
.web-sidebar .web-details, .web-sidebar .web-footer { grid-column:span 2; }
.web-feature-first .web-hero { border: 1pt solid var(--wash); background:white; }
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
.invoice-brand { display:flex; align-items:center; gap:9pt; }
.invoice-brand img { width:32pt; height:auto; }
.receipt .invoice-brand { justify-content:center; }
.receipt .invoice-brand img { width:24pt; }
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
.invoice-signatures .holder-stamp { display:block; width:42pt; height:auto; margin:2pt auto 0; }
"""

LETTER_CSS = """
.letter-head { display:flex; align-items:center; gap:9pt; border-bottom:1.2pt solid #425d6c;
   padding: 2pt 5pt 6pt; margin-bottom: 9pt; font-weight:700; }
.letter-head p, .letter-footer p { margin:0; text-align:inherit; }
.letter-head img { width:26pt; height:auto; }
.letter-centered .letter-head { justify-content:center; }
.letter-reverse .letter-head { flex-direction:row-reverse; }
.letter-banded .letter-head { background:#e6eef2; border-bottom-width:3pt; }
.letter-meta { display:grid; grid-template-columns: 1fr 1fr; gap:2pt 7pt; margin-block:5pt; }
.letter-meta .role-subject { grid-column:span 2; font-weight:700; }
.letter-signoff { display:flex; justify-content:space-between; align-items:center; break-inside:avoid; }
.letter-signoff .holder-stamp { width:50pt; height:auto; }
.letter-footer { border-top:0.7pt solid #63747b; margin-top:13pt; padding:4pt 5pt; font-size:.82em; }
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
    family, geometry, arrangement = variant % 6, (variant // 6) % 3, (variant // 18) % 3
    layout = {
        POSTER: POSTER_LAYOUTS[family],
        WEBSITE: WEBSITE_LAYOUTS[family],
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
    classes = (
        ("poster-copy-stack", "poster-copy-grid", "poster-copy-rail")[arrangement]
        if template == POSTER else ""
    )
    hero_width = (35, 44, 53)[geometry]
    type_scale = (2.7, 3.2, 3.7)[geometry] if template == POSTER else (2.1, 2.5, 2.9)[geometry]
    if width < 400:
        type_scale -= 0.25
    if width > height and template == POSTER:
        type_scale -= 0.20
    return {
        "layout": layout,
        "theme": name,
        "pale": pale,
        "wash": wash,
        "ink": ink,
        "accent": accent,
        "radius": ("3pt", "8pt", "15pt", "0pt")[variant % 4],
        "layout_id": f"{layout}-{geometry + 1}-{arrangement + 1}",
        "classes": classes,
        "hero-width": f"{hero_width}%",
        "hero-type": f"{type_scale:.2f}em",
        "hero-pad": ("6pt", "12pt", "18pt")[geometry],
        "grid-count": str(arrangement + 1),
        "shape": ("arc", "wedge", "disc")[geometry],
    }


def design_css(template: str, style: Mapping[str, Any]) -> str:
    if template == "letter" and style:
        return LETTER_CSS
    if template not in DESIGNED_TEMPLATES:
        return ""
    default = choose_design(template, variant=0, palette=0, width=595, height=842)
    design = default | dict(style)
    css = (
        ":root { "
        + " ".join(
            f"--{key}: {design[key]};"
            for key in ("pale", "wash", "ink", "accent", "radius", "hero-width",
                        "hero-type", "hero-pad", "grid-count")
        )
        + " }"
        "body { color: var(--ink); }"
    )
    if template == POSTER:
        pale, wash = design["pale"], design["wash"]
        gradients = {
            "poster-vertical": f"radial-gradient(ellipse at 35% 22%, white 0%, {pale} 46%, {wash} 100%)",
            "poster-art-split": f"linear-gradient(100deg,{wash} 0%,{wash} 24%,{pale} 24%,white 100%)",
            "poster-gallery": f"linear-gradient(140deg,{wash},{pale} 55%,white 100%)",
            "poster-art-first": f"linear-gradient(0deg,{wash} 0%,{pale} 49%,white 100%)",
            "poster-banded": f"linear-gradient(65deg,{pale} 0%,{pale} 62%,{wash} 62%)",
            "poster-frame": f"radial-gradient(circle at 82% 11%,{wash} 0%,{pale} 55%,white 100%)",
        }
        gradient = gradients[design["layout"]]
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
    classes = escape(str(style.get("classes") or ""), quote=True)
    head = take(types=("title", "subtitle"))
    if template == POSTER:
        emoji = style.get("emoji_src")
        mark = '<span class="poster-mark" aria-hidden="true">'
        if emoji:
            mark += f'<img src="{escape(str(emoji), quote=True)}" alt="">'
        mark += "</span>"
        photos = take(types=("figure",))
        header = f'<header class="poster-head">{mark}{head}</header>'
        shape = escape(str(style.get("shape") or "arc"), quote=True)
        ornament = f'<div class="poster-shape poster-shape-{shape}" aria-hidden="true"></div>'
        details = take("event_details", "fine_print") if layout == "poster-banded" else ""
        copy = f'<section class="poster-copy">{rest()}</section>'
        if layout == "poster-art-split":
            rail = f'<aside class="poster-rail">{photos}</aside>' if photos else ""
            content = f'<div class="poster-columns">{rail}<div class="poster-main">{header}{copy}</div></div>'
        elif layout == "poster-gallery":
            art = f'<div class="poster-backdrop">{photos}</div>' if photos else ""
            cover = "poster-cover poster-cover-with-photo" if photos else "poster-cover"
            content = f'<div class="{cover}"><div class="poster-hero">{art}{header}</div>{copy}</div>'
        elif layout == "poster-art-first":
            art = f'<div class="poster-panorama">{photos}</div>' if photos else ""
            content = art + header + copy
        elif layout == "poster-banded":
            art = f'<div class="poster-pictures">{photos}</div>' if photos else ""
            content = f'<div class="poster-ribbon">{header}{art}{copy}<div class="poster-details">{details}</div></div>'
        elif layout == "poster-frame":
            art = f'<div class="poster-pictures">{photos}</div>' if photos else ""
            content = ornament + header + art + copy
        else:
            art = f'<div class="poster-pictures">{photos}</div>' if photos else ""
            content = f'<div class="poster-stack">{ornament}{header}{copy}{art}</div>'
        return f'<main class="design-poster {layout} {classes}">{content}</main>'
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
        hero = (
            f'<header class="web-hero"><div class="web-intro">{head}{intro}</div>'
            + (f'<div class="web-photos">{photos}</div>' if photos else "")
            + "</header>"
        )
        features = '<div class="web-features">' + "".join(f'<section class="web-card">{card}</section>' for card in cards) + "</div>"
        return (
            f'<main class="web-shell {layout}">'
            + (f'<nav class="web-nav">{nav}</nav>' if nav else "")
            + (features + hero if layout == "web-feature-first" else hero + features)
            + '<div class="web-details">'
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
    brand = ""
    if seller and (logo := style.get("logo_src")):
        brand = f'<div class="invoice-brand">{_picture(logo, "logo")}{seller}</div>'
        seller = ""
    if stamp := style.get("stamp_src"):
        positions = [match.start() for match in re.finditer("</li>", signatures)]
        holder = int(style.get("stamp_holder", 0))
        if 0 <= holder < len(positions):
            closing = positions[holder]
            signatures = signatures[:closing] + _picture(stamp, "holder-stamp") + signatures[closing:]
    return (
        f'<main class="{layout}"><header class="invoice-head">{brand}{head}</header>'
        '<div class="invoice-parties">'
        + (f"<section>{seller}</section>" if seller else "")
        + (f"<section>{buyer}</section>" if buyer else "")
        + f'</div><div class="invoice-meta">{meta}</div>'
        f'<section class="invoice-lines">{items}</section>'
        f'<section class="invoice-summary">{totals}</section>'
        f'<section class="invoice-notes">{notes}</section>'
        f'<section class="invoice-signatures">{signatures}</section>' + rest() + "</main>"
    )


def _picture(src: Any, cls: str = "") -> str:
    identity = {"logo": "decor-logo", "holder-stamp": "decor-stamp"}.get(cls)
    identifier = f' id="{identity}"' if identity else ""
    return f'<img{identifier} class="{cls}" src="{escape(str(src), quote=True)}" alt="">'


def invoice_stamp_holder(blocks: list[dict[str, Any]]) -> int | None:
    holder = next((block for block in blocks if block.get("role") == "signatures"), {})
    return next((index for index, item in enumerate(holder.get("items") or [])
                 if "مهر" in item and "خریدار" not in item), None)


def compose_letter(parts: list[tuple[str, str, str]], design: Mapping[str, Any]) -> str:
    meta_roles = {"reference_line", "number", "date", "subject", "recipient"}
    fixed_roles = meta_roles | {"letterhead", "letter_footer", "signatory_block"}
    head = "".join(html for role, _, html in parts if role == "letterhead")
    foot = "".join(html for role, _, html in parts if role == "letter_footer")
    meta = "".join(html for role, _, html in parts if role in meta_roles)
    signoff = "".join(html for role, _, html in parts if role == "signatory_block")
    middle = "".join(html for role, btype, html in parts if role not in fixed_roles and btype not in {"title", "subtitle"})
    title = "".join(html for _, btype, html in parts if btype in {"title", "subtitle"})
    logo = _picture(design["logo_src"], "logo") if design.get("logo_src") else ""
    stamp = _picture(design["stamp_src"], "holder-stamp") if design.get("stamp_src") else ""
    label = escape(str(design.get("layout") or ""), quote=True)
    return (
        f'<main class="letter-document {label}"><div><header class="letter-head">{logo}{head}</header>'
        f'{title}<div class="letter-meta">{meta}</div>{middle}'
        f'<div class="letter-signoff">{signoff}{stamp}</div></div>'
        f'<footer class="letter-footer">{foot}</footer></main>'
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
