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


def document_title(record: dict[str, Any]) -> str:
    """The page title: the first non-empty title block, else the head of the text.

    A record has no top-level title field -- the title is a block, which is what the
    renderer draws -- so the prompt takes the first ``title`` block and falls back to the
    opening words of the page when a domain writes no title block at all.
    """
    for block in record.get("blocks") or []:
        if block.get("type") == "title" and str(block.get("text") or "").strip():
            return str(block["text"]).strip()
    return " ".join(str(record.get("text") or "").split()[:12])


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
