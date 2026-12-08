"""Page templates: HTML/CSS construction of a document page from its blocks.

One job: turn a record's blocks into an HTML body plus the CSS that lays it out
for a given domain template. It contains no rendering library calls, so CI can
assert the invariants that matter without WeasyPrint installed:

* **No scaffolding on the page.** A block's ``role`` is our prompt label
  ("تیتر اصلی پوستر", "حباب‌های گفتگو", ...). It becomes a CSS class and is never
  emitted as visible text. ``check_render_labels.py`` re-checks this on a real
  render; this module is where the rule is kept.
* **A table is a table.** ``header``/``rows`` become ``<table>``, never ``|``
  prose; a table that cannot be built is dropped and counted, not faked.
* **Decorations do not supply text.** Posters, sites and sales documents place
  the same blocks into more specific HTML layouts. Historical comic recipes
  retain their template names for inspection.

Templates are CSS fragments over one shared base. Adding a template is adding a
fragment; it cannot change the block mapping.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from html import escape
from typing import Any

from persdocbench.content.blocks import strip_inline_figure_markup

from . import designs

__all__ = [
    "DOMAIN_TEMPLATE",
    "LAYOUT_FAMILIES",
    "ROLE_CLASS",
    "TEMPLATES",
    "TEMPLATE_COLUMNS",
    "TEMPLATE_LAYOUT",
    "document_html",
    "layout_family",
    "page_css",
    "page_dimensions_pt",
    "page_setup",
    "render_blocks",
    "signature_html",
    "template_for",
]

# --------------------------------------------------------------------------- #
# roles -> classes (block mapping; independent of the template)
# --------------------------------------------------------------------------- #

ROLE_CLASS: dict[str, str] = {
    "title": "doc-title",
    "subtitle": "doc-subtitle",
    "heading": "h2",
    "paragraph": "para",
    "list": "list",
    "dialogue": "bubbles",
    "field": "fields",
    "table": "tableblock",
    "figure": "figure",
    "code": "codeblock",
    "quote": "pullquote",
    "caption": "figcaption",
    "note": "note",
    "footnote": "footnote",
    "footer": "footer",
    "header": "runninghead",
}

_TYPE_CLASS: dict[str, str] = {
    "title": "doc-title",
    "subtitle": "doc-subtitle",
    "heading": "h2",
    "paragraph": "para",
    "list": "list",
    "dialogue": "bubbles",
    "field": "fields",
    "table": "tableblock",
    "figure": "figure",
    "code": "codeblock",
}

_SLUG_RE = re.compile(r"[^\w\u0600-\u06FF-]+")


def _role_token(role: str) -> str:
    """A CSS-safe token for a role; Persian labels survive, punctuation does not."""
    token = _SLUG_RE.sub("-", role.strip()).strip("-")
    return token[:40] or "role"


def _class_for(block: dict[str, Any]) -> str:
    btype = str(block.get("type") or "paragraph")
    base = _TYPE_CLASS.get(btype, ROLE_CLASS.get(btype, "para"))
    role = str(block.get("role") or "").strip()
    return f"{base} role-{_role_token(role)}" if role else base


# --------------------------------------------------------------------------- #
# block -> HTML
# --------------------------------------------------------------------------- #


def _table_html(block: dict[str, Any]) -> str:
    header = [str(c) for c in (block.get("header") or [])]
    rows = [[str(c) for c in row] for row in (block.get("rows") or [])]
    if not header and not rows:
        return ""
    width = max([len(header)] + [len(r) for r in rows]) if (header or rows) else 0
    caption = str(block.get("caption") or "").strip()
    out = ['<table class="data">']
    if caption:
        # The caption is document text ("جدول ۱: مقادیر ...") and ground truth. It was
        # dropped by every rendered table before this fix: 2,027 table blocks in the corpus.
        out.append(f"<caption>{escape(caption)}</caption>")
    if header:
        cells = header + [""] * (width - len(header))
        out.append(
            "<thead><tr>"
            + "".join(f'<th data-cell="0-{column}">{escape(cell)}</th>' for column, cell in enumerate(cells))
            + "</tr></thead>"
        )
    if rows:
        out.append("<tbody>")
        for row_index, row in enumerate(rows, start=int(bool(header))):
            cells = row + [""] * (width - len(row))
            out.append("<tr>" + "".join(f'<td data-cell="{row_index}-{column}">{escape(cell)}</td>' for column, cell in enumerate(cells)) + "</tr>")
        out.append("</tbody>")
    out.append("</table>")
    return "".join(out)


def _list_html(block: dict[str, Any], cls: str) -> str:
    items = block.get("items") or []
    lead = str(block.get("text") or "").strip()
    if not items:
        items = [line.strip("•-–— ") for line in lead.splitlines() if line.strip()]
        lead = ""
    if not items and not lead:
        return ""
    lis = "".join(f"<li>{escape(str(i))}</li>" for i in items)
    body = f'<ul class="{cls}">{lis}</ul>' if items else ""
    # A list block can carry its own lead sentence as well as its items; rendering only the
    # items silently deleted that sentence from the page (and from ground truth).
    head = f'<p class="{cls}-lead">{escape(lead)}</p>' if lead else ""
    return f"{head}{body}"


def _dialogue_html(block: dict[str, Any], cls: str) -> str:
    items = [str(i) for i in (block.get("items") or [])]
    lead = str(block.get("text") or "").strip()
    if not items and lead:
        items = [lead]
        lead = ""
    if not items and not lead:
        return ""
    bubbles = "".join(f'<p class="bubble">{escape(i)}</p>' for i in items)
    head = f'<p class="narration">{escape(lead)}</p>' if lead else ""
    return f'<div class="{cls}">{head}{bubbles}</div>'


def _field_html(block: dict[str, Any], cls: str) -> str:
    fields = block.get("fields")
    pairs: list[tuple[str, str]] = []
    if isinstance(fields, dict):
        pairs = [(str(k), str(v)) for k, v in fields.items()]
    elif isinstance(fields, list):
        for item in fields:
            if isinstance(item, dict):
                pairs.append((str(item.get("label", "")), str(item.get("value", ""))))
    if not pairs:
        label = str(block.get("label") or "")
        value = str(block.get("value") or block.get("text") or "")
        if label or value:
            pairs = [(label, value)]
    if not pairs:
        return ""
    rows = "".join(
        f'<div class="field"><span class="flabel">{escape(k)}</span>'
        f'<span class="fvalue">{escape(v)}</span></div>'
        for k, v in pairs
    )
    return f'<div class="{cls}">{rows}</div>'


@dataclass(frozen=True)
class FigureDisplay:
    src: str
    width_pt: float
    placement: str
    side: str
    caption: str = ""


def _figure_html(cls: str, src: FigureDisplay | str | None) -> str:
    if isinstance(src, FigureDisplay):
        caption = f'<figcaption class="figcaption">{escape(src.caption)}</figcaption>' if src.caption else ""
        return (
            f'<figure class="{cls} figure-{src.placement} figure-{src.side}" '
            f'style="--figure-width:{src.width_pt:.2f}pt">'
            f'<img src="{escape(src.src, quote=True)}" alt="">{caption}</figure>'
        )
    img = f'<img src="{escape(src, quote=True)}" alt="">' if src else '<div class="figbox"></div>'
    return f'<div class="{cls}">{img}</div>'


def _inject_id(html: str, block_id: str) -> str:
    """Put ``id="{block_id}"`` on the outermost tag of a block's HTML.

    Gate-5 derives ground truth from the layout tree, and that needs each block's
    boxes to be attributable to the content block that produced them. Injecting the
    attribute into the existing first tag (rather than wrapping the block in another
    element) keeps the generated box tree unchanged, so a page laid out today and a
    page laid out with ids are the same page.
    """
    if not html.startswith("<"):
        return html
    close = html.find(">")
    if close < 0:
        return html
    name_end = 1
    while name_end < close and html[name_end] not in " \t\n/>":
        name_end += 1
    return f'{html[:name_end]} id="{block_id}"{html[name_end:]}'


def render_blocks(
    blocks: list[dict[str, Any]],
    *,
    figure_src: Any = None,
    formula_src: Any = None,
    skip: list[str] | None = None,
    block_ids: bool = False,
    template: str = "",
    design: Mapping[str, Any] | None = None,
    omit_missing_figures: bool = False,
) -> tuple[str, dict[str, int]]:
    """Render blocks to an HTML body.

    ``figure_src`` is called with the figure block and returns an image URL or
    ``None`` (then a placeholder box is drawn). ``skip`` collects block types
    that produced no HTML, so a caller can report *why* a page is short instead
    of discovering a missing element later. With ``block_ids`` each rendered block
    carries ``id="b<index>"``, where the index is the block's position in ``blocks``
    (so the id names the content block, not the render order).
    """
    parts: list[tuple[str, str, str]] = []
    counts: dict[str, int] = {}
    n_ids = 0
    for index, block in enumerate(blocks):
        btype = str(block.get("type") or "paragraph")
        text = block.get("text")
        if btype != "figure" and isinstance(text, str):
            cleaned = strip_inline_figure_markup(text)
            if cleaned != text:
                block = {**block, "text": cleaned}
        cls = _class_for(block)
        html = ""
        if btype == "table":
            html = _table_html(block)
        elif btype == "figure":
            src = figure_src(block) if figure_src else None
            if src or not omit_missing_figures:
                html = _figure_html(cls, src)
        elif btype == "formula":
            formula = formula_src(block) if formula_src else None
            if formula:
                url, width = formula
                html = f'<div class="formula {cls}" dir="ltr"><img src="{escape(url, quote=True)}" style="width:{width:.2f}pt" alt="{escape(str(block["latex"]), quote=True)}"></div>'
        elif btype == "dialogue":
            html = _dialogue_html(block, cls)
        elif btype == "field":
            html = _field_html(block, cls)
        elif btype == "list":
            html = _list_html(block, cls)
        elif btype == "heading":
            outer = str(block.get("level") or "")
            tag = "h3" if outer in {"3", "h3"} else "h2"
            text = str(block.get("text") or "").strip()
            html = f'<{tag} class="{cls}">{escape(text)}</{tag}>' if text else ""
        elif btype == "title":
            text = str(block.get("text") or "").strip()
            html = f'<h1 class="{cls}">{escape(text)}</h1>' if text else ""
        elif btype == "code":
            text = str(block.get("text") or "").strip()
            html = f'<pre class="{cls}">{escape(text)}</pre>' if text else ""
        elif btype == "subtitle":
            text = str(block.get("text") or "").strip()
            html = f'<p class="{cls}">{escape(text)}</p>' if text else ""
        elif btype == "quote":
            text = str(block.get("text") or "").strip()
            html = (
                f'<blockquote class="{cls}">{escape(text)}</blockquote>' if text else ""
            )
        else:
            text = str(block.get("text") or "").strip()
            html = f'<p class="{cls}">{escape(text)}</p>' if text else ""
        if html:
            if block_ids:
                if btype == "list" and html.startswith("<p") and (boundary := html.find("<ul")) != -1:
                    html = _inject_id(html[:boundary], f"b{index}-lead") + _inject_id(html[boundary:], f"b{index}")
                else:
                    html = _inject_id(html, f"b{index}")
                n_ids += 1
            parts.append((str(block.get("role") or ""), btype, html))
            counts[btype] = counts.get(btype, 0) + 1
        elif skip is not None and btype not in skip:
            skip.append(btype)
    if block_ids:
        # Recording the count lets a recipe assert that every block that reached the page
        # is addressable by the annotation tool, rather than trusting the flag.
        counts["block_ids"] = n_ids
    if template in designs.DESIGNED_TEMPLATES:
        return designs.compose(parts, template, design or {}), counts
    if template == "letter" and design:
        return designs.compose_letter(parts, design), counts
    return "\n".join(html for _, _, html in parts), counts


# --------------------------------------------------------------------------- #
# base CSS + page setup
# --------------------------------------------------------------------------- #

BASE_CSS = """
html { -weasy-hyphens: none; }
body { direction: rtl; text-align: right; color: #141414; margin: 0; }
p, li, td, th, blockquote { orphans: 2; widows: 2; }
.doc-title { margin: 0 0 4pt; line-height: 1.25; }
.doc-subtitle { margin: 0 0 6pt; color: #333; }
h2 { margin: 8pt 0 3pt; line-height: 1.3; }
.para { margin: 0 0 4pt; text-align: justify; }
ul.list { margin: 3pt 0 5pt; padding-inline-start: 14pt; }
ul.list li { margin: 0 0 2pt; }
table.data { border-collapse: collapse; width: 100%; table-layout: fixed; margin: 5pt 0; }
table.data th, table.data td { border: 0.6pt solid #3d3d3d; padding: 2.5pt 4pt;
                            overflow-wrap: anywhere; }
table.data th { background: #ececec; font-weight: bold; }
.fields { margin: 4pt 0; }
.field { display: flex; gap: 6pt; margin: 0 0 2pt; }
.flabel { min-width: 30%; color: #333; }
.fvalue { border-bottom: 0.4pt dotted #888; flex: 1; }
.figure { margin: 6pt 0; text-align: center; page-break-inside: avoid; }
.figure img { width: auto; height: auto; }
figure.figure { width: var(--figure-width); max-width: 100%; margin: 5pt auto;
                 text-align: center; break-inside: avoid; line-height: 1.25; }
figure.figure img { display: block; width: 100%; }
figure.figure-inline, figure.figure-top_bottom { width:auto; margin-left:0; margin-right:0; }
figure.figure-inline img, figure.figure-top_bottom img {
    display:inline-block; width:var(--figure-width); max-width:100%; vertical-align:top;
}
figure.figure-inline.figure-right, figure.figure-top_bottom.figure-right { text-align:right; }
figure.figure-inline.figure-left, figure.figure-top_bottom.figure-left { text-align:left; }
figure.figure-top_bottom { clear: both; margin-block: 8pt; }
figure.figure-square, figure.figure-tight, figure.figure-through { margin: 3pt 7pt 5pt; }
figure.figure-square.figure-right, figure.figure-tight.figure-right, figure.figure-through.figure-right { float: right; margin-right: 0; }
figure.figure-square.figure-left, figure.figure-tight.figure-left, figure.figure-through.figure-left { float: left; margin-left: 0; }
figure.figure-tight { margin-inline: 3pt; }
figure.figure-through { margin-inline: 1pt; }
@media screen {
  figure.figure-tight { shape-outside: margin-box; shape-margin: 3pt; }
  figure.figure-through { shape-outside: inset(1pt round 6pt); shape-margin: 1pt; }
}
.formula { margin: 6pt 0; text-align: center; break-inside: avoid; }
.formula img { max-width: 100%; height: auto; }
.signature-img { margin: 10pt 0 2pt 0; page-break-inside: avoid; }
.signature-img img { max-width: 100%; height: auto; }
.figbox { width: 40%; height: 28mm; margin: auto; border: 0.5pt dashed #999; background: #f6f6f6; }
.figcaption { font-size: 0.86em; color: #333; margin-top: 2pt; }
table.data caption { text-align: start; font-size: 0.92em; margin-bottom: 3pt; caption-side: top; }
.dialogue .narration { font-size: 0.92em; color: #333; margin: 0 0 4pt 0; }
pre.codeblock { direction: ltr; text-align: left; background: #f4f4f4; border: 0.4pt solid #bbb;
                padding: 4pt 6pt; white-space: pre-wrap; font-size: 0.8em; }
blockquote.pullquote { margin: 6pt 0; padding: 4pt 8pt; border-inline-start: 2pt solid #666;
                       font-size: 1.05em; color: #222; }
.bubbles { display: flex; flex-direction: column; gap: 4pt; align-items: flex-start; }
p.bubble { border: 0.8pt solid #333; border-radius: 7pt; padding: 3pt 7pt; margin: 0;
           max-width: 78%; background: #fff; }
.note { background: #f2f2f2; border: 0.4pt solid #999; padding: 4pt 6pt; margin: 5pt 0; }
.footnote { font-size: 0.82em; color: #303030; border-top: 0.4pt solid #aaa; padding-top: 2pt; }
"""

# --------------------------------------------------------------------------- #
# per-domain layout templates
# --------------------------------------------------------------------------- #

TEMPLATES: dict[str, str] = {
    "paper_two_column": """
    .doc-title { text-align: center; font-size: 1.5em; }
    .doc-subtitle { text-align: center; }
    .abstract { border: 0.5pt solid #666; padding: 5pt 7pt; margin: 6pt 0; background: #fafafa; }
    .body-columns { column-count: 2; column-gap: 7mm; column-rule: 0.3pt solid #ddd; }
    """,
    "letter": """
    .letterhead { border-bottom: 1.2pt solid #222; padding-bottom: 3pt; margin-bottom: 6pt;
                  display: flex; justify-content: space-between; }
    .meta { display: flex; justify-content: space-between; font-size: 0.9em; margin: 4pt 0; }
    .subject { border: 0.5pt solid #444; background: #f4f4f4; padding: 3pt 6pt; margin: 5pt 0; }
    .signature { margin-top: 14pt; text-align: left; }
    .stamp { width: 34mm; height: 22mm; border: 0.8pt dashed #777; border-radius: 3mm;
             margin-top: 8pt; font-size: 0.8em; color: #555; text-align: center; padding-top: 7mm; }
    """,
    "court_ruling": """
    .case-header { text-align: center; border-bottom: 0.8pt solid #333; padding-bottom: 3pt; }
    .parties { border: 0.5pt solid #555; padding: 4pt 6pt; margin: 5pt 0; font-size: 0.92em; }
    .clauses { counter-reset: clause; }
    .clauses .para { padding-inline-start: 10pt; text-indent: -10pt; }
    .judgment { border: 1pt solid #222; background: #f7f7f7; padding: 4pt 6pt; margin: 6pt 0; }
    .signature { margin-top: 12pt; text-align: left; }
    """,
    "contract_clauses": """
    .clauses { counter-reset: clause; }
    .clauses .para { padding-inline-start: 12pt; text-indent: -12pt; margin-bottom: 3pt; }
    .clauses .para::before { counter-increment: clause; content: counter(clause) ". "; color: #555; }
    .signature { margin-top: 14pt; display: flex; justify-content: space-between; font-size: 0.9em; }
    .sig-line { border-top: 0.5pt solid #333; width: 42%; padding-top: 2pt; }
    """,
    "news_columns": """
    .masthead { text-align: center; border-bottom: 2pt double #222; padding-bottom: 3pt; }
    .masthead .doc-title { font-size: 1.8em; }
    .rule { border-top: 0.5pt solid #666; margin: 3pt 0 5pt; }
    .columns { column-count: 3; column-gap: 6mm; column-rule: 0.3pt solid #ccc; }
    .byline { font-size: 0.85em; color: #444; border-bottom: 0.4pt solid #ccc; margin-bottom: 4pt; }
    """,
    "magazine_feature": """
    .doc-title { font-size: 2em; line-height: 1.1; }
    .standfirst { font-size: 1.08em; color: #444; margin-bottom: 5pt; }
    .columns { column-count: 2; column-gap: 7mm; }
    .pullquote { break-inside: avoid; }
    .sidebar { border: 0.6pt solid #666; background: #f6f6f6; padding: 5pt 7pt; margin: 6pt 0;
               font-size: 0.92em; }
    """,
    "web_page": ".figbox { display: none; }",
    "poster_display": ".figbox { display: none; }",
    "manga_panels": """
    /* Retained for historical recipes. */
    """,
    "text_sample": """
    /* Historical comic proof layout. */
    .doc-title { font-size: 1.9em; line-height: 1.2; margin-bottom: 6pt; }
    .doc-subtitle { font-size: 1.08em; }
    .bubbles { display: block; }
    p.bubble { border: none; border-radius: 0; padding: 0; margin: 0 0 4pt 0;
               max-width: 100%; background: transparent; }
    /* No ``::before`` dash and no bubble outline. Generated content would enter the PDF
       text layer, and then a character would sit on the page that no block produced --
       the ground truth is derived per block (D64), so the page must carry exactly the
       block's characters and nothing the CSS added. */
    /* No image was sourced for this slot, and nothing is drawn in its place. The
       placeholder collapses to zero height with no border rather than the shared
       dashed box: a dashed frame is itself a piece of poster furniture, and the point
       of this template is that historical text samples carry no picture frame. */
    .figbox { height: 0; border: none; background: transparent; margin: 0; }
    """,
    "invoice_table": "",
    "roll_receipt": "",
    "form_fields": """
    .form-head { border-bottom: 1pt solid #333; padding-bottom: 3pt; margin-bottom: 5pt; }
    .section { border: 0.6pt solid #666; padding: 5pt 6pt; margin: 5pt 0; }
    .section-title { font-weight: bold; margin-bottom: 3pt; }
    .checkline { display: flex; gap: 10pt; font-size: 0.92em; margin: 3pt 0; }
    .checkbox { border: 0.6pt solid #333; width: 3.4mm; height: 3.4mm; display: inline-block;
                margin-inline-end: 2pt; }
    .signature-row { display: flex; justify-content: space-between; margin-top: 10pt;
                     font-size: 0.9em; }
    .handwriting-slot { height: 14mm; border: 0.5pt dashed #888; margin-top: 5pt; }
    """,
    "medical_form": """
    .vitals { border: 0.6pt solid #555; padding: 4pt 6pt; margin: 5pt 0; }
    .vitals .field { display: inline-flex; gap: 4pt; margin-inline-end: 10pt; }
    .vitals .fvalue { border-bottom: none; }
    .section { border-top: 0.6pt solid #666; padding-top: 4pt; margin-top: 5pt; }
    .rx { border: 1pt solid #222; background: #fafafa; padding: 5pt 7pt; margin: 5pt 0; }
    """,
    "manual_steps": """
    .steps { counter-reset: step; }
    .steps .para { padding-inline-start: 14pt; text-indent: -14pt; }
    .steps .para::before { counter-increment: step; content: counter(step) ") "; color: #444; }
    .callout { border: 0.8pt solid #333; background: #f3f3f3; padding: 4pt 6pt; margin: 5pt 0;
               font-size: 0.93em; }
    .parts-table table.data { font-size: 0.88em; }
    """,
    "book_page": """
    .runninghead { border-bottom: 0.4pt solid #999; font-size: 0.85em; color: #444;
                   display: flex; justify-content: space-between; margin-bottom: 6pt; }
    .chapter { text-align: center; font-size: 1.6em; margin: 10pt 0; }
    .first-letter { float: right; font-size: 2.4em; line-height: 0.9; padding-inline-end: 3pt; }
    .footnote { margin-top: 10pt; }
    """,
    "worksheet": """
    .worksheet-head { display: flex; justify-content: space-between; border-bottom: 0.8pt solid #333;
                      padding-bottom: 3pt; }
    .items { margin-top: 4pt; }
    .items .para { padding-inline-start: 12pt; text-indent: -12pt; margin-bottom: 5pt; }
    .answerline { border-bottom: 0.4pt dotted #999; height: 6mm; margin: 2pt 0 5pt; }
    .marks { font-size: 0.85em; color: #555; }
    """,
    "plain_doc": """
    .navbar { display: flex; gap: 6pt; border-bottom: 0.8pt solid #444; padding-bottom: 2pt;
              font-size: 0.88em; margin-bottom: 5pt; }
    .note { font-size: 0.9em; }
    table.data { font-size: 0.88em; }
    """,
}

# Domain -> layout template. One table, so a reviewer can read the whole matrix.
DOMAIN_TEMPLATE: dict[str, str] = {
    "academic_paper": "paper_two_column",
    "administrative_letter": "letter",
    "banking_insurance": "plain_doc",
    "book_literary": "book_page",
    "court_judgment": "court_ruling",
    "educational": "worksheet",
    "financial_invoice": "invoice_table",
    "form_government": "form_fields",
    "legal_contract": "contract_clauses",
    "magazine_article": "magazine_feature",
    "manga": "text_sample",
    "medical_record": "medical_form",
    "news_web": "news_columns",
    "poster": designs.POSTER,
    "technical_manual": "manual_steps",
    "website": "web_page",
}

TRAINING_TEMPLATES = {
    "book_textbook": "book_page", "business_report": "paper_two_column",
    "reference_directory": "directory", "event_schedule": "schedule",
    "restaurant_menu": "menu", "public_notice": "notice",
    "product_catalog": "catalog", "historical_book": "historical_book",
}
TEMPLATES.update({
    "directory": "table.data th { background:#e1e8eb; } td:first-child { font-weight:700; }",
    "schedule": ".doc-title { border-bottom: 3pt solid #27525c; padding-bottom: 7pt; } table.data tbody tr:nth-child(2n) { background:#edf4f4; }",
    "menu": "body { color:#36261d; } .doc-title { text-align:center; border-bottom:2pt double #734d30; padding:8pt; } table.data th { background:#f1e4cf; } table.data :is(th,td) { padding:6pt; border-inline:0; }",
    "notice": ".doc-title { font-size: 2.2em; border-top:6pt solid #34464e; padding-block:10pt; } .role-access { background:#f2f4f2; padding:9pt; } .role-issuer { border-top:1pt solid #34464e; margin-top:10pt; }",
    "catalog": ".doc-title { background:#233650; color:white; padding:12pt; } .role-entries { border-right:2pt solid #507293; padding-inline-start:8pt; } table.data th { background:#dae5f1; }",
    "historical_book": "@page { background: #fffaf1; } .doc-title { text-align:center; border-bottom:2pt double #776445; padding-block:5pt; } .role-excerpt { text-indent:1em; } .role-notes { font-size:0.86em; }",
})

# Extra fragment for the two domains whose page furniture matters as much as prose.

TEMPLATE_COLUMNS: dict[str, int] = {
    "paper_two_column": 2,
    "news_columns": 3,
    "magazine_feature": 2,
}

DEFAULT_TEMPLATE = "letter"

# The Gate-2 benchmark declares an eleven-family layout portfolio with page counts
# (``benchmark_v1.layout_families``), but the renderer gives each of the sixteen domains
# its own template. That is one layout per document *type*, which is what makes every
# page plausible for its domain, and it is not the same thing as an eleven-family
# portfolio: a poster is a poster layout on all ninety-four of its pages, not on
# forty-five of them. The mapping below is the *nearest structural family* for each
# template, used only to report the realised cross-tab against the Gate-2 target; the
# deviation is a recorded Gate-2 amendment item, never something this file hides.
TEMPLATE_LAYOUT: dict[str, str] = {
    "paper_two_column": "academic_two_column",
    "letter": "single_column_letter",
    "plain_doc": "single_column_letter",
    "court_ruling": "single_column_letter",
    "contract_clauses": "single_column_letter",
    "manual_steps": "single_column_letter",
    "worksheet": "single_column_letter",
    "book_page": "book_page",
    "invoice_table": "table_dominant",
    "roll_receipt": "table_dominant",
    "form_fields": "form_grid",
    "medical_form": "form_grid",
    "news_columns": "three_column_news",
    "magazine_feature": "mixed_banner",
    "manga_panels": "manga_page",
    "poster_display": "poster_layout",
    "text_sample": "single_column_letter",
    "web_page": "website_layout",
    "directory": "table_dominant",
    "schedule": "table_dominant",
    "menu": "table_dominant",
    "notice": "mixed_banner",
    "catalog": "mixed_banner",
    "historical_book": "book_page",
}

# The eleven names as the benchmark config spells them.
LAYOUT_FAMILIES: tuple[str, ...] = (
    "single_column_letter",
    "form_grid",
    "two_column",
    "three_column_news",
    "table_dominant",
    "academic_two_column",
    "book_page",
    "mixed_banner",
    "poster_layout",
    "website_layout",
    "manga_page",
)


def layout_family(template: str) -> str:
    """Nearest Gate-2 layout family for a template; unknown templates get ``two_column``."""
    return TEMPLATE_LAYOUT.get(template, "two_column")


def template_for(domain: str) -> str:
    """Template name for a domain (unknown domains get the neutral letter layout)."""
    return DOMAIN_TEMPLATE.get(domain, TRAINING_TEMPLATES.get(domain, DEFAULT_TEMPLATE))


#: Nominal page boxes in PostScript points (1 pt = 1/72 in). These are the sizes
#: a rendered PDF must actually carry; :func:`page_dimensions_pt` is the single
#: authority used to check the artefact, not the caller's intention.
PAGE_SIZES_PT: dict[str, tuple[float, float]] = {
    "A3": (841.89, 1190.551),
    "A4": (595.276, 841.89),
    "A5": (419.528, 595.276),
    "A6": (297.638, 419.528),
}
_CUSTOM_SIZE = re.compile(r"(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)pt")


def custom_page_key(width_px: int, height_px: int, dpi: int) -> str:
    """Name a physical page given its raster dimensions at the reference DPI."""
    return f"{width_px * 72 / dpi:g}x{height_px * 72 / dpi:g}pt"


def page_setup(page: str) -> tuple[str, str]:
    """``A3_portrait`` -> ``("A3", "portrait")``.

    The render matrix names pages ``<ISO>_<orientation>``; CSS wants ``A3 portrait``.
    The translation lives here so a caller cannot hand WeasyPrint a page keyword it
    will silently ignore (measured 2026-11-24: every page came out A4 because the
    raw key was passed through, and an invalid ``size`` declaration is dropped).
    """
    name = str(page).strip()
    custom = _CUSTOM_SIZE.fullmatch(name)
    if custom is not None:
        width, height = map(float, custom.groups())
        return name, "landscape" if width > height else "portrait"
    if name.endswith("_landscape"):
        return name[: -len("_landscape")], "landscape"
    if name.endswith("_portrait"):
        return name[: -len("_portrait")], "portrait"
    return name, "portrait"


def page_dimensions_pt(page: str) -> tuple[float, float]:
    """Nominal ``(width, height)`` in points for a page key, orientation applied."""
    size, orientation = page_setup(page)
    custom = _CUSTOM_SIZE.fullmatch(size)
    if custom is not None:
        return float(custom[1]), float(custom[2])
    w, h = PAGE_SIZES_PT.get(size, PAGE_SIZES_PT["A4"])
    return (h, w) if orientation == "landscape" else (w, h)


# A figure may occupy at most this share of the page's *content height*. The bound is not
# cosmetic: weasyprint 70.0 balances a multi-column body by moving an unbreakable block
# (``.figure`` is ``page-break-inside: avoid``) into a column, and a block taller than the
# balanced column makes it assert ``not page_is_empty`` -- measured 2026-11-25, a 906x724
# figure on an A4-landscape two-column page aborted the whole run at unit 31 of 1,500.
# 0.42 of the content height is comfortably below the measured failure threshold (0.43-0.46)
# and is expressed per page size and margin, so it moves with the sheet rather than the file.
FIGURE_MAX_CONTENT_SHARE = 0.42
SINGLE_COLUMN_FIGURE_PCT = (30, 60)
MULTI_COLUMN_FIGURE_PCT = (75, 100)


def content_height_pt(page: str = "A4_portrait", margin_cm: float = 1.8) -> float:
    """Height of the page's content box in points (nominal page less both margins)."""
    _width, height = page_dimensions_pt(page)
    return max(1.0, height - 2.0 * float(margin_cm) / 2.54 * 72.0)


def figure_max_height_pt(page: str = "A4_portrait", margin_cm: float = 1.8) -> float:
    """Upper bound on a laid-out figure image, in points, for one page and margin."""
    return round(FIGURE_MAX_CONTENT_SHARE * content_height_pt(page, margin_cm), 1)


def page_css(
    *,
    page: str = "A4_portrait",
    size: str | None = None,
    orientation: str | None = None,
    margin_cm: float = 1.8,
    font_pt: float = 11.0,
    family: str = "Sahel",
    template: str = DEFAULT_TEMPLATE,
    style: Mapping[str, Any] | None = None,
    design: Mapping[str, Any] | None = None,
    leading: float = 1.55,
) -> str:
    """Full stylesheet: page box + base rules + one template fragment.

    ``page`` is the render-matrix key (``A5_portrait``); ``size``/``orientation`` are
    still accepted for callers that already hold the split pair, but both are routed
    through :func:`page_setup` so neither form can emit an invalid ``@page`` rule.
    ``style`` carries the per-page variation (weight, colour, columns, background)
    described in :mod:`persdocbench.render.style`.
    """
    resolved_size, resolved_orientation = page_setup(size or page)
    custom = _CUSTOM_SIZE.fullmatch(resolved_size)
    if orientation and custom is None:
        resolved_orientation = page_setup(f"x_{orientation}")[1]
    if custom is None:
        fig_key = f"{resolved_size}_{resolved_orientation}"
        size_css = f"{resolved_size} {resolved_orientation}"
    else:
        fig_key = resolved_size
        size_css = f"{custom[1]}pt {custom[2]}pt"
    fragment = TEMPLATES.get(template, "")
    st = dict(style or {})
    weight = int(st.get("font_weight") or 400)
    font_style = str(st.get("font_style") or "normal")
    colour = str(st.get("colour") or "#111111")
    background = st.get("background_css") or ""
    border = st.get("border_css") or ""
    columns = int(st.get("columns") or 0)
    column_css = ""
    if columns > 1:
        # The columns go on `body`, which is what wraps the page. A `.doc-body` selector
        # would be dead CSS: nothing in the generated markup carries that class, so the
        # column axis would be declared, validated and never drawn (found while testing
        # the A3 style axis against the layout tree).
        gap = 1.2 * font_pt
        column_css = (
            f"body {{ column-count: {columns}; column-gap: {gap:.1f}pt; "
            "column-rule: 0.3pt solid #dddddd; }"
        )
    stationery_css = ""
    if template == "letter" and design:
        letter_height = content_height_pt(fig_key, margin_cm) - (27 if border else 1)
        stationery_css = f"""
        .letter-document {{ min-height:{max(30, letter_height):.1f}pt;
                            display:flex; flex-direction:column; justify-content:space-between; }}
        """
    fig_cap = f".figure img, .signature-img img {{ max-height: {figure_max_height_pt(fig_key, margin_cm)}pt; }}"
    screen = ""
    if template in designs.DESIGNED_TEMPLATES:
        width_pt, _ = page_dimensions_pt(fig_key)
        screen = (
            "@media screen { body { box-sizing: border-box; "
            f"max-width: {width_pt}pt; padding: {margin_cm}cm; margin: 0 auto; }} }}"
        )
    return f"""
    @page {{ size: {size_css}; margin: {margin_cm}cm; }}
    {BASE_CSS}
    body {{ font-family: "{family}", serif; font-size: {font_pt}pt; line-height: {leading};
            font-weight: {weight}; font-style: {font_style}; color: {colour}; }}
    .doc-title {{ font-size: {font_pt * 1.4:.1f}pt; }}
    .doc-subtitle {{ font-size: {font_pt * 1.05:.1f}pt; }}
    h2 {{ font-size: {font_pt * 1.15:.1f}pt; }}
    table.data th, table.data td {{ font-size: {font_pt * 0.86:.1f}pt; }}
    {column_css}
    {background}
    {border}
    {fragment}
    {fig_cap}
    {designs.design_css(template, design or {})}
    {stationery_css}
    {screen}
    """


def signature_html(src: str, *, width_pct: float = 22.0, alt: str = "") -> str:
    """A signature block for a page that is signed in reality.

    Page furniture, not content: the stroke is a bitmap, so it contributes no text box to
    the layout tree and can never be mistaken for ground-truth text. It is emitted as
    alpha-only PNG by :func:`persdocbench.render.assets.write_signature_png`, so the
    sheet's own paper, shadow and colour cast still show through the ink.
    """
    return (
        f'<div class="signature-img" id="signature">'
        f'<img src="{escape(src)}" alt="{escape(alt)}" '
        f'style="width:{float(width_pct):.1f}%"></div>'
    )


def document_html(
    body: str,
    *,
    css: str,
    title: str = "",
    lang: str = "fa",
    direction: str = "rtl",
) -> str:
    """Wrap a rendered body into a complete HTML document."""
    head = escape(title) if title else ""
    return (
        "<!doctype html><html lang='fa'><head><meta charset='utf-8'>"
        f"<title>{head}</title><style>{css}</style></head>"
        f"<body dir='{direction}' lang='{lang}'>{body}</body></html>"
    )
