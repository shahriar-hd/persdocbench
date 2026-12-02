"""Pure helpers for attaching a figure block to an already accepted record (D54).

The caption pass has exactly one piece of logic worth testing: turning whatever the
provider wrote into a single caption line, and putting it in the right place in the
block list. Both are pure functions of their input, so they live here rather than in
``scripts/add_figure_captions.py``, which CI cannot import (scripts are not installed).

The rules encoded here come from the same place as the block layer's: an element label
is our scaffolding and must never become page content, the request's own markers must
not survive into the output, and a record's page text is never edited by a caption.
"""

from __future__ import annotations

import re
from typing import Any

# Markers that prove the answer echoed the request instead of answering it.
FIGURE_LABEL_MARKERS = (
    "[FIG",
    "FIG:",
    "caption",
    "شرح تصویر",
    "کپشن",
    '{"',
    "```",
)

MIN_CAPTION_WORDS = 3
MAX_CAPTION_WORDS = 20

FIGURE_KINDS = ("photo", "bar", "line", "diagram", "flowchart")
PLACEMENTS = ("inline", "square", "tight", "through", "top_bottom")
DOCUMENT_FIGURES = {
    "academic_paper": ("bar", "line", "diagram"),
    "book_literary": ("photo",),
    "book_textbook": ("photo", "diagram", "bar", "line"),
    "business_report": ("bar", "line", "diagram"),
    "educational": ("photo", "diagram", "bar", "line"),
    "event_schedule": ("photo",),
    "magazine_article": ("photo", "bar", "line", "diagram"),
    "medical_record": ("bar", "line", "diagram"),
    "news_web": ("photo", "bar", "line", "diagram"),
    "poster": ("photo",),
    "product_catalog": ("photo", "diagram"),
    "public_notice": ("photo",),
    "restaurant_menu": ("photo",),
    "technical_manual": ("photo", "diagram", "flowchart"),
    "website": ("photo",),
}
MULTI_FIGURE_DOMAINS = frozenset({
    "academic_paper", "book_textbook", "business_report", "magazine_article",
    "news_web", "product_catalog", "technical_manual", "website",
})
UNCAPTIONED_DOMAINS = frozenset({"poster", "website", "restaurant_menu", "public_notice"})
EQUATION_DOMAINS = frozenset({"academic_paper", "book_textbook", "magazine_article"})
REFILL_DOMAINS = frozenset({
    "academic_paper", "book_literary", "book_textbook", "business_report", "educational",
    "historical_book", "magazine_article", "news_web", "product_catalog", "technical_manual",
})
_BILLING_MEASURE = re.compile(
    r"مبلغ\s*(?:کل|نهایی|بدهی|بدهکاری|قابل\s*پرداخت)|جمع\s*کل|مانده\s*بدهی|"
    r"(?:total\s+(?:price|payable)|amount\s+(?:due|owed)|invoice\s+total)", re.I
)


def allowed_kinds(domain: str) -> tuple[str, ...]:
    return DOCUMENT_FIGURES.get(domain, ()) if domain else FIGURE_KINDS


def is_billing_measure(text: str) -> bool:
    return bool(_BILLING_MEASURE.search(text.replace("\u200c", " ")))


def printed_caption(block: dict[str, Any], domain: str) -> str:
    if domain in UNCAPTIONED_DOMAINS or block.get("caption_visible") is not True:
        return ""
    caption = str(block.get("caption") or "").strip()
    if caption.startswith(("عکس مرجع", "تصویر مرجع", "منبع تصویر", "کپشن", "شرح تصویر")):
        return ""
    return caption


def document_title(record: dict[str, Any]) -> str:
    """The page title: the first non-empty title block, else the head of the text.

    Older records keep their title in a block. Fall back to the opening words
    for records without either form.
    """
    if title := str(record.get("title") or "").strip():
        return title
    for block in record.get("blocks") or []:
        if block.get("type") == "title" and str(block.get("text") or "").strip():
            return str(block["text"]).strip()
    return " ".join(str(record.get("text") or "").split()[:12])


def english_text(value: Any) -> str:
    """Return one line of English search metadata, if present."""
    if not isinstance(value, str):
        return ""
    text = " ".join(value.split())
    if not re.search(r"[A-Za-z]", text) or re.search(r"[\u0600-\u06ff]", text):
        return ""
    return text if len(text) <= 280 else ""


def figure_kind(block: dict[str, Any]) -> str:
    """Use the requested visual type, including legacy description-only records."""
    explicit = block.get("figure_kind")
    if explicit in FIGURE_KINDS:
        return str(explicit)
    caption = str(block.get("caption") or block.get("text") or "").strip()
    if re.search(r"نمودار\s+(?:جریان|فرایند|فرآیند|سیر مراحل)|فلوچارت|شکل فنی|دیاگرام", caption):
        return "flowchart"
    if "نمودار" in caption or "گراف" in caption:
        return "line" if ("روند" in caption or "ارزش اسمی" in caption) else "bar"
    return "photo" if caption.startswith(("عکس", "تصویر", "نمای", "منظره")) else ""


def sanitize_caption(raw: str) -> str | None:
    """Provider answer -> one clean caption line, or ``None`` if it is unusable.

    ``None`` means *format defect*, not *bad content*: the caller retries the request and
    finally falls through to the next candidate model. It is returned for an empty answer,
    for anything carrying the request's own markers (``[FIG:``, a JSON fragment, a code
    fence, a caption label), and for an answer whose length is not a caption's. A single
    leading label such as ``کپشن: ...`` is stripped once, because a one-line answer that
    announces itself is a label leak rather than a wrong answer.
    """
    text = " ".join(str(raw or "").split())
    if not text:
        return None
    for marker in FIGURE_LABEL_MARKERS:
        if marker in text:
            return None
    text = _strip_edges(text)
    head, found, tail = text.partition(": ")
    if found and len(head.split()) <= 4 and tail.strip():
        text = _strip_edges(tail)
    words = text.split()
    if not MIN_CAPTION_WORDS <= len(words) <= MAX_CAPTION_WORDS:
        return None
    return text


def _strip_edges(text: str) -> str:
    return text.strip(" \t\"'«»“”`،؛:.-–—")


def insert_position(blocks: list[dict[str, Any]]) -> int:
    """Where the figure block goes: after the last paragraph, else at the end.

    A figure belongs with the prose that refers to it. Every prose domain writes its run
    of paragraphs before its closing blocks (a signature, a disclaimer, a date), so
    placing the figure after the last paragraph keeps it inside the body instead of after
    the tail matter. A page with no paragraph block (a comic page, a poster) gets it last.
    """
    last = -1
    for i, block in enumerate(blocks):
        if block.get("type") == "paragraph":
            last = i
    return last + 1 if last >= 0 else len(blocks)


def augment(record: dict[str, Any], caption: str) -> dict[str, Any]:
    """A copy of ``record`` with the figure block inserted. The page text is untouched.

    ``text``, ``words``, ``text_sha256`` and the original ``gate`` report stay as
    generated: the caption pass adds a block, it does not rewrite a page.
    """
    out = dict(record)
    blocks = [dict(b) for b in record.get("blocks") or []]
    blocks.insert(
        insert_position(blocks), {"type": "figure", "role": "figure", "caption": caption}
    )
    out["blocks"] = blocks
    out["has_figure"] = True
    out["figure_caption"] = caption
    out["figure_caption_added_by"] = "figures.augment"
    return out
