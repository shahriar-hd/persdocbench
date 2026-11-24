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
* **Display text stays display text.** Manga bubbles and poster copy keep their
  own elements instead of being dressed up as paragraphs.

Templates are CSS fragments over one shared base. Adding a template is adding a
fragment; it cannot change the block mapping.
"""

from __future__ import annotations

import re
from html import escape
from typing import Any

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
    "render_blocks",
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
            + "".join(f"<th>{escape(c)}</th>" for c in cells)
            + "</tr></thead>"
        )
    if rows:
        out.append("<tbody>")
        for row in rows:
            cells = row + [""] * (width - len(row))
            out.append("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in cells) + "</tr>")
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


def _figure_html(block: dict[str, Any], cls: str, src: str | None) -> str:
    caption = str(block.get("caption") or block.get("text") or "").strip()
    if src:
        img = f'<img src="{escape(src, quote=True)}" alt="">'
    else:
        img = '<div class="figbox"></div>'
    cap = f'<div class="figcaption">{escape(caption)}</div>' if caption else ""
    return f'<div class="{cls}">{img}{cap}</div>'


def render_blocks(
    blocks: list[dict[str, Any]],
    *,
    figure_src: Any = None,
    skip: list[str] | None = None,
) -> tuple[str, dict[str, int]]:
    """Render blocks to an HTML body.

    ``figure_src`` is called with the figure block and returns an image URL or
    ``None`` (then a placeholder box is drawn). ``skip`` collects block types
    that produced no HTML, so a caller can report *why* a page is short instead
    of discovering a missing element later.
    """
    parts: list[str] = []
    counts: dict[str, int] = {}
    for block in blocks:
        btype = str(block.get("type") or "paragraph")
        cls = _class_for(block)
        html = ""
        if btype == "table":
            html = _table_html(block)
        elif btype == "figure":
            html = _figure_html(block, cls, figure_src(block) if figure_src else None)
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
            parts.append(html)
            counts[btype] = counts.get(btype, 0) + 1
        elif skip is not None and btype not in skip:
            skip.append(btype)
    return "\n".join(parts), counts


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
table.data { border-collapse: collapse; width: 100%; margin: 5pt 0; }
table.data th, table.data td { border: 0.6pt solid #3d3d3d; padding: 2.5pt 4pt; }
table.data th { background: #ececec; font-weight: bold; }
.fields { margin: 4pt 0; }
.field { display: flex; gap: 6pt; margin: 0 0 2pt; }
.flabel { min-width: 30%; color: #333; }
.fvalue { border-bottom: 0.4pt dotted #888; flex: 1; }
.figure { margin: 6pt 0; text-align: center; page-break-inside: avoid; }
.figure img { max-width: 100%; height: auto; }
.figbox { width: 100%; height: 46mm; border: 0.5pt dashed #999; background: #f6f6f6; }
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
    .figure { column-span: all; }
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
    .figure { column-span: all; }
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
    "web_page": """
    .navbar { display: flex; gap: 8pt; border-bottom: 1pt solid #444; padding-bottom: 3pt;
              margin-bottom: 6pt; font-size: 0.9em; }
    .navbar .nav-item { border: 0.4pt solid #aaa; border-radius: 2pt; padding: 1pt 5pt; }
    .hero { border: 0.5pt solid #777; background: #f0f0f0; padding: 8pt; margin-bottom: 6pt; }
    .cards { display: flex; flex-wrap: wrap; gap: 4pt; }
    .card { flex: 1 1 30%; border: 0.5pt solid #999; border-radius: 2pt; padding: 4pt 5pt;
            font-size: 0.9em; }
    .sidebar { border: 0.5pt solid #999; background: #f6f6f6; padding: 5pt 6pt; margin-top: 6pt;
               font-size: 0.9em; }
    .footer { border-top: 0.5pt solid #888; margin-top: 8pt; font-size: 0.85em; color: #444; }
    """,
    "poster_display": """
    .doc-title { text-align: center; font-size: 2.6em; line-height: 1.15; }
    .doc-subtitle { text-align: center; font-size: 1.2em; }
    .panel { border: 1.2pt solid #222; padding: 6pt 8pt; margin: 7pt 0; text-align: center; }
    .cta { background: #222; color: #fff; display: inline-block; padding: 4pt 12pt;
           border-radius: 3pt; font-size: 1.1em; }
    .details { border-top: 0.8pt solid #555; margin-top: 8pt; padding-top: 4pt; font-size: 0.95em; }
    .frame { border: 2pt solid #222; padding: 8pt; }
    """,
    "manga_panels": """
    .panels { display: flex; flex-wrap: wrap; gap: 4pt; }
    .panel { flex: 1 1 44%; border: 1.4pt solid #111; min-height: 34mm; padding: 4pt; }
    .bubbles { gap: 3pt; }
    p.bubble { border-radius: 9pt; font-size: 0.98em; }
    .sfx { font-size: 1.3em; color: #444; transform: rotate(-4deg); }
    """,
    "invoice_table": """
    .inv-head { display: flex; justify-content: space-between; border-bottom: 1pt solid #333;
                padding-bottom: 3pt; }
    .inv-meta { display: flex; gap: 10pt; flex-wrap: wrap; font-size: 0.9em; margin: 5pt 0; }
    .totals { width: 55%; margin-inline-start: auto; border-collapse: collapse; }
    .totals td { border: 0.5pt solid #666; padding: 2.5pt 4pt; }
    .totals tr:last-child td { font-weight: bold; background: #eee; }
    .terms { font-size: 0.82em; color: #444; margin-top: 6pt; border-top: 0.4pt solid #aaa;
             padding-top: 3pt; }
    .barcode { height: 12mm; background: repeating-linear-gradient(90deg, #000 0 1pt,
               #fff 1pt 3pt); margin-top: 6pt; }
    """,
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
    "manga": "manga_panels",
    "medical_record": "medical_form",
    "news_web": "news_columns",
    "poster": "poster_display",
    "technical_manual": "manual_steps",
    "website": "web_page",
}

# Extra fragment for the two domains whose page furniture matters as much as prose.

TEMPLATE_COLUMNS: dict[str, int] = {
    "paper_two_column": 2,
    "news_columns": 3,
    "magazine_feature": 2,
    "manga_panels": 2,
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
    "form_fields": "form_grid",
    "medical_form": "form_grid",
    "news_columns": "three_column_news",
    "magazine_feature": "mixed_banner",
    "manga_panels": "manga_page",
    "poster_display": "poster_layout",
    "web_page": "website_layout",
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
    return DOMAIN_TEMPLATE.get(domain, DEFAULT_TEMPLATE)


def page_css(
    *,
    size: str = "A4",
    orientation: str = "portrait",
    margin_cm: float = 1.8,
    font_pt: float = 11.0,
    family: str = "Sahel",
    template: str = DEFAULT_TEMPLATE,
) -> str:
    """Full stylesheet: page box + base rules + one template fragment."""
    fragment = TEMPLATES.get(template, "")
    return f"""
    @page {{ size: {size} {orientation}; margin: {margin_cm}cm; }}
    body {{ font-family: "{family}", serif; font-size: {font_pt}pt; line-height: 1.55; }}
    .doc-title {{ font-size: {font_pt * 1.4:.1f}pt; }}
    .doc-subtitle {{ font-size: {font_pt * 1.05:.1f}pt; }}
    h2 {{ font-size: {font_pt * 1.15:.1f}pt; }}
    table.data th, table.data td {{ font-size: {font_pt * 0.86:.1f}pt; }}
    {BASE_CSS}
    {fragment}
    """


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
