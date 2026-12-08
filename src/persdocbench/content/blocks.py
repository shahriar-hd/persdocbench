"""Structured document blocks: the generator asks for JSON, not free prose.

Why this exists
---------------
Two defects observed on 2026-11-20 in the plain-text generation path:

1. **Tables never arrived.** The prompt asked for ``|`` rows, but the provider
   returned prose, so a document that is *defined* by its table (invoice,
   form, medical record) rendered as paragraphs and the table was simply absent.
2. **Our own prompt scaffolding leaked into the page.** Asking for "بخشهای لازم:
   تیتر اصلی پوستر، زیرتیتر، ..." made the model echo the label as literal text,
   so a poster rendered the line "تیتر اصلی پوستر: تحلیل ..." on the page. The
   element name is *our* instruction, never document content.

The fix is structural: the provider returns a JSON object whose block ``role``
carries the element identity and whose ``text`` is content only. The renderer
places blocks by role; the preview prints content; the label is never a string
that can reach a page.

Layout/word-count compatibility is preserved because this module also *flattens*
the structure to text and markdown, so the gates, the preview and the renderer
keep working on records that have a flat ``text`` field.

Nothing here edits content: :func:`strip_role_labels` only removes a leading
echo of a *known element label we asked for*, and reports exactly what it
removed so the removal is auditable.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from persdocbench.content.dispatcher import MalformedOutput
from persdocbench.content.formulas import latex_fragment

#: Block kinds the renderer understands. ``field`` is a label/value pair (forms),
#: ``table`` a real table, ``figure`` an image placeholder, ``dialogue`` a set of
#: spoken lines (one ``item`` per speech bubble, as a comic page actually reads).
BLOCK_TYPES = (
    "title",
    "subtitle",
    "heading",
    "paragraph",
    "list",
    "table",
    "figure",
    "formula",
    "field",
    "dialogue",
)

#: Characters that may separate a leaked label from its value.
_LABEL_SEP = ":：؛,"


#: Raised when the provider answered but not with a usable document. Defined in
#: the dispatcher so it is part of the retry taxonomy (it subclasses ``Fatal`` and
#: is handled explicitly: retried, then fallen through, never a content rejection).
MalformedOutput = MalformedOutput


@dataclass
class Block:
    type: str
    text: str = ""
    role: str = ""
    items: list[str] = field(default_factory=list)
    header: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    caption: str = ""
    label: str = ""
    value: str = ""
    caption_en: str = ""
    figure_kind: str = ""
    description_en: str = ""
    placement: str = ""
    aspect: str = ""
    caption_visible: bool = False
    diagram: dict[str, Any] = field(default_factory=dict)
    latex: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": self.type}
        if self.role:
            d["role"] = self.role
        for key in (
            "text", "caption", "label", "value", "caption_en", "figure_kind",
            "description_en", "placement", "aspect", "caption_visible", "diagram", "latex",
        ):
            val = getattr(self, key)
            if val:
                d[key] = val
        if self.items:
            d["items"] = list(self.items)
        if self.header:
            d["header"] = list(self.header)
        if self.rows:
            d["rows"] = [list(r) for r in self.rows]
        return d


def _as_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)):
        return str(value)
    return ""


def _as_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [s for s in (_as_str(v) for v in value) if s]


def _as_rows(value: Any) -> list[list[str]]:
    if not isinstance(value, list):
        return []
    rows: list[list[str]] = []
    for raw in value:
        if isinstance(raw, list):
            cells = _as_str_list(raw)
            if cells:
                rows.append(cells)
        elif isinstance(raw, str) and raw.strip():
            rows.append(
                [c.strip() for c in raw.strip().strip("|").split("|") if c.strip()]
            )
    return rows


# An answer that uses a backslash the JSON grammar does not allow (``\%``, ``\_``,
# as Persian prose occasionally does) or a raw control character is still a perfectly
# readable object. Repairing those two syntax-only cases keeps the unit instead of
# losing it, and *marks* the repair so it can never look like a clean parse.
_BAD_ESCAPE = re.compile(r'\\(?!["\\/bfnrtu])')


def repair_json(text: str) -> str | None:
    """Neutralise syntax-only JSON defects; return ``None`` if none were found.

    Only two repairs are attempted, both of which leave every character of the
    provider's *text* in place:

    * a backslash the grammar does not allow becomes a literal backslash;
    * a raw control character inside a string becomes its ``\\u00XX`` escape.
    """
    repaired = _BAD_ESCAPE.sub(r"\\\\", text)
    repaired = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
        lambda m: f"\\u{ord(m.group(0)):04x}",
        repaired,
    )
    return repaired if repaired != text else None


def extract_json(raw: str) -> dict[str, Any]:
    """Pull the JSON object out of a provider answer (payload only)."""
    return extract_json_ex(raw)[0]


def extract_json_ex(raw: str) -> tuple[dict[str, Any], bool]:
    """Pull the JSON object out of a provider answer, with a repair flag.

    Tolerates the shapes providers actually emit: bare JSON, a ```json fence, or a
    single sentence of prose before the object. Returns ``(payload, repaired)``;
    ``repaired`` is True only when the strict parse failed and :func:`repair_json`
    recovered the object, so a record can always say whether its structure arrived
    verbatim. Raises :class:`MalformedOutput` when no object can be recovered.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise MalformedOutput("empty answer")
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    last: str | None = None
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last = exc.msg
            fixed = repair_json(candidate)
            if fixed is None:
                continue
            try:
                obj = json.loads(fixed)
            except json.JSONDecodeError:
                continue
            return _as_object(obj), True
        return _as_object(obj), False
    raise MalformedOutput(
        f"invalid JSON: {last or 'no JSON object in the answer'}"
    ) from None


def _as_object(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise MalformedOutput(f"top-level JSON is {type(obj).__name__}, expected object")
    return obj


def _block_from_mapping(raw: Mapping[str, Any]) -> Block:
    """One block from its stored or freshly parsed mapping.

    "text" is accepted as a string *or* as a list of strings: a comic page and a
    slide-like display page are naturally answered as a short list of lines
    (``{"type": "dialogue", "text": ["آهای کمک", "سوبرمن تو برگشتی؟"]}``), and
    refusing that shape would force the model to pad prose into a bubble.
    """
    btype = _as_str(raw.get("type")).lower() or "paragraph"
    raw_text = raw.get("text")
    if isinstance(raw_text, list):
        text = ""
        items = _as_str_list(raw_text) or _as_str_list(raw.get("items"))
    else:
        text = _as_str(raw_text)
        items = _as_str_list(raw.get("items"))
    # A dialogue block with no items would render as an empty bubble set; if the
    # model put its lines in "text" as a plain string, keep the one line.
    if btype == "dialogue" and not items and text:
        items, text = [text], ""
    return Block(
        type=btype,
        text=text,
        role=_as_str(raw.get("role")),
        items=items,
        header=_as_str_list(raw.get("header")),
        rows=_as_rows(raw.get("rows")),
        caption=_as_str(raw.get("caption")),
        label=_as_str(raw.get("label")),
        value=_as_str(raw.get("value")),
        caption_en=_as_str(raw.get("caption_en")) if btype == "figure" else "",
        figure_kind=_as_str(raw.get("figure_kind")).lower() if btype == "figure" else "",
        description_en=_as_str(raw.get("description_en")) if btype == "figure" else "",
        placement=_as_str(raw.get("placement")).lower() if btype == "figure" else "",
        aspect=_as_str(raw.get("aspect")).lower() if btype == "figure" else "",
        caption_visible=btype == "figure" and raw.get("caption_visible") is True,
        diagram=raw["diagram"] if btype == "figure" and isinstance(raw.get("diagram"), dict) else {},
        latex=latex_fragment(raw.get("latex")) if btype == "formula" else "",
    )


#: Our own image scaffolding, never document content: D40 keeps the caption in the
#: content and the renderer turns it into a real image. A model that copies the marker
#: back into a paragraph must not end up with the marker as visible page text (D54).
_FIG_MARKER_RE = re.compile(r"\[FIG:\s*([^\]]*)\]")
# Early runs sometimes retained our image instructions inside ordinary paragraphs.
_INLINE_FIGURE_LABEL = re.compile(
    r"(?<!\w)(?:کپشن|شرح تصویر|زیرنویس)\s*[:：]\s*"
    r"[^\n]*?(?:[!?؟]|(?<!\d)\.|\.(?!\d)|(?=\n|$))"
)
#: "کپشن: ..." / "شرح تصویر: ..." glued to the sentence that follows the marker.
_CAPTION_LABEL_RE = re.compile(r"^[\s.،؛:]*\s*(?:کپشن|شرح تصویر|زیرنویس)\s*[:：]\s*")
_SENT_END_RE = re.compile(r"[.!؟?]")


def strip_inline_figure_markup(text: str) -> str:
    """Remove a legacy figure marker and its explicitly labelled caption from prose."""
    if not _FIG_MARKER_RE.search(text):
        return text
    without_markers = _FIG_MARKER_RE.sub(" ", text)
    return re.sub(r" {2,}", " ", _INLINE_FIGURE_LABEL.sub("", without_markers)).strip()


def _has_content(b: Block) -> bool:
    """True when a block carries something a reader could see."""
    return bool(
        b.text.strip()
        or b.caption.strip()
        or b.value.strip()
        or b.label.strip()
        or b.description_en
        or b.caption_en
        or b.diagram
        or b.latex
        or any(i.strip() for i in b.items)
        or any(h.strip() for h in b.header)
        or any(any(c.strip() for c in row) for row in b.rows)
    )


def block_has_content(block: Block | Mapping[str, Any]) -> bool:
    """True when a *stored* block (dict or object) carries something visible.

    The stored corpus is JSONL, so this is the dict-level twin of
    :func:`_has_content`; it exists because a record written before the predicate
    was applied can still hold a heading with a role and no text.
    """
    b = block if isinstance(block, Block) else _block_from_mapping(block)
    return _has_content(b)


def page_words(
    record_or_blocks: Mapping[str, Any] | Sequence[Any],
    *,
    include_figure_captions: bool = True,
) -> int:
    """Words a reader can see on the page, counted from the stored blocks.

    The record's ``words`` field is **not** the page word count: it is measured on the
    model's raw answer, before the D46 label stripper, the figure and table extractors and
    the D57 empty-block removal have run. Measured on corpus4, the stored ``words`` of
    ``medical_record_0311`` is 354 while its blocks carry 288 words of prose and 324 words
    across every visible field — so that field can neither confirm nor refute that a page
    renders its content, and a check built on it invents shortfalls. Re-checked after the
    template fixes below: 48 of 48 rendered pages now reproduce :func:`page_words` exactly.

    This counts exactly the fields :func:`block_has_content` treats as content (text,
    caption, value, label, items, header, rows): the number a rendered page must reproduce
    word for word. Renderers that use figure descriptions only for sourcing set
    `include_figure_captions=False`.
    """
    raw_blocks = (
        record_or_blocks.get("blocks") if isinstance(record_or_blocks, Mapping) else None
    )
    source: Iterable[Any] = raw_blocks if raw_blocks is not None else record_or_blocks
    total = 0
    for block in source:
        if isinstance(block, Block):
            b = block
        elif isinstance(block, Mapping):
            b = _block_from_mapping(block)
        else:
            continue  # a bare string is not a block; never guess
        if b.type == "figure" and not include_figure_captions:
            continue
        text = b.text if include_figure_captions else strip_inline_figure_markup(b.text)
        if b.type in {"list", "dialogue"} and b.items:
            # A list or a dialogue with items renders its own lead sentence *and* its items;
            # the text is not a fallback for the items in that case.
            pieces = [text, *b.items]
        elif b.type in {"list", "dialogue"}:
            pieces = [text]
        else:
            pieces = [text, b.caption, b.value, b.label, *b.items, *b.header]
            pieces.extend(cell for row in b.rows for cell in row)
            pieces.extend(
                _field_pairs(block)
            )  # legacy {fields: ...} transport, if present
        total += len(" ".join(p for p in pieces if p).split())
    return total


def _field_pairs(block: Any) -> list[str]:
    """Label/value strings from a legacy ``fields`` mapping or list of pairs."""
    if not isinstance(block, Mapping):
        return []
    raw = block.get("fields")
    out: list[str] = []
    if isinstance(raw, Mapping):
        for key, val in raw.items():
            out.extend([str(key), str(val)])
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, Mapping):
                out.extend([str(item.get("label", "")), str(item.get("value", ""))])
    return out


def drop_empty_blocks(record: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    """Remove blocks a reader could not see; return a new record and the count.

    Measured on ``merged-corpus3``: 5,364 heading blocks across 3,485 of 5,399 records
    carried only a ``role`` and no text — the model answered with an element label, the
    D46 stripper removed the echo, and the empty element survived. An empty heading is
    not a layout choice; it is nothing, and on the page it manifests as a vertical gap
    where a section title should be. Only blocks with *nothing* (no text, caption, value,
    label, items, header or row) are dropped: a field with only a value, or a list with
    items, is content and is kept.

    Nothing else in the record is touched: ``words``, hashes and flags are unchanged, so
    the removal cannot move a word count or a gate verdict.
    """
    blocks = list(record.get("blocks") or [])
    kept = [b for b in blocks if block_has_content(b)]
    dropped = len(blocks) - len(kept)
    if not dropped:
        return dict(record), 0
    out = dict(record)
    out["blocks"] = kept
    return out, dropped


def _extract_figures(text: str) -> list[tuple[str, str]]:
    """Split text into ordered ("text"|"figure", value) parts around our markers.

    The caption is the marker's own text, joined with a following "کپشن: ..."
    sentence when the model wrote one (measured: it usually did, as prose).
    """
    parts: list[tuple[str, str]] = []
    pos = 0
    for m in _FIG_MARKER_RE.finditer(text):
        before = text[pos : m.start()].strip().strip("،؛,")
        if before:
            parts.append(("text", before))
        caption = m.group(1).strip()
        pos = m.end()
        label = _CAPTION_LABEL_RE.match(text[pos:])
        if label:
            after = text[pos + label.end() :]
            end = _SENT_END_RE.search(after)
            tail = (after[: end.end()] if end else after).strip()
            pos += label.end() + (end.end() if end else len(after))
            if tail:
                caption = f"{caption} {tail}".strip() if caption else tail
        if caption:
            parts.append(("figure", caption))
    tail_text = text[pos:].strip()
    if tail_text:
        parts.append(("text", tail_text))
    return parts


def promote_figures(blocks: Sequence[Block]) -> list[Block]:
    """Replace `[FIG: caption]` scaffolding with real ``figure`` blocks (D54).

    The marker is *our* prompt scaffolding, so leaving it inside a paragraph means the
    page shows "[FIG: ...]" as text and the renderer places no image at all. Order is
    preserved: a figure follows the text it was attached to.
    """
    out: list[Block] = []
    for b in blocks:
        if b.type == "figure":
            out.append(b)
            continue
        figs: list[Block] = []
        trailing: list[Block] = []
        if b.text and _FIG_MARKER_RE.search(b.text):
            first = True
            for kind, val in _extract_figures(b.text):
                if kind == "figure":
                    figs.append(Block(type="figure", caption=val, role="figure"))
                elif first:
                    b.text, first = val, False
                else:
                    trailing.append(Block(type="paragraph", text=val, role=b.role))
            if first:
                b.text = ""
        if b.items and any(_FIG_MARKER_RE.search(i) for i in b.items):
            keep: list[str] = []
            for item in b.items:
                if _FIG_MARKER_RE.search(item):
                    for kind, val in _extract_figures(item):
                        if kind == "figure":
                            figs.append(Block(type="figure", caption=val, role="figure"))
                        elif val:
                            keep.append(val)
                else:
                    keep.append(item)
            b.items = keep
        if _has_content(b):
            out.append(b)
        out.extend(figs)
        out.extend(trailing)
    return out


# A heading is a section *title*. A title that needs twelve words is a sentence, and a
# sentence typed as a heading is a wrong GT label, not a layout choice: measured on the
# merged corpus, 26 % of heading blocks (3,384 of 13,213) were longer than this, almost all
# of them the body of an academic-paper section.
HEADING_MAX_WORDS = 12


def _is_long(block: Block) -> bool:
    return len(block.text.split()) > HEADING_MAX_WORDS


def demote_long_headings(blocks: Sequence[Block | Mapping[str, Any]]) -> list[Block]:
    """Re-type a heading whose text is a paragraph as a paragraph. Roles are kept.

    Deterministic and flagged by the caller (``heading_demoted``); nothing is dropped and
    no text is edited — only the label the model got wrong. A page keeps its section roles,
    which is what the renderer and the layout ontology read.
    """
    out: list[Block] = []
    for item in blocks:
        block = item if isinstance(item, Block) else _block_from_mapping(item)
        if block.type == "heading" and _is_long(block):
            # replace(): only the type changes — text, role and every other field is the
            # model's output and is carried across untouched.
            block = replace(block, type="paragraph")
        out.append(block)
    return out


def parse_blocks(payload: dict[str, Any]) -> list[Block]:
    """Convert a decoded payload into blocks, keeping only known block types."""
    raw_blocks = payload.get("blocks")
    if not isinstance(raw_blocks, list):
        # Compact shapes, accepted because they are what a page of speech bubbles
        # or a one-line slide actually looks like: {"text": [lines]} and
        # {"text": "one paragraph"}. Anything else is still malformed.
        text = payload.get("text")
        if isinstance(text, list) and _as_str_list(text):
            return [_block_from_mapping({"type": "dialogue", "text": text})]
        if isinstance(text, str) and text.strip():
            return [Block(type="paragraph", text=text.strip())]
        raise MalformedOutput("payload has no 'blocks' array")
    blocks: list[Block] = []
    for raw in raw_blocks:
        if not isinstance(raw, dict):
            continue
        btype = _as_str(raw.get("type")).lower()
        if btype not in BLOCK_TYPES:
            # Tolerate "paragraph " / "Table" / unknown kinds rather than lose text.
            unknown = _block_from_mapping(raw)
            text_only = " ".join(
                s for s in (unknown.text, unknown.caption, unknown.value) if s
            ) or " ".join(unknown.items)
            if text_only:
                blocks.append(
                    Block(type="paragraph", text=text_only, role=_as_str(raw.get("role")))
                )
            continue
        blocks.append(_block_from_mapping(raw))
    usable = [b for b in blocks if _has_content(b)]
    if not usable:
        raise MalformedOutput("no usable blocks")
    return usable


def as_blocks(raw: Sequence[Block | dict[str, Any]]) -> list[Block]:
    """Accept either decoded :class:`Block` objects or their stored dict form.

    A record on disk holds ``blocks`` as plain dicts (JSONL), while the generator and
    tests work with ``Block`` objects. Making the flattener accept both keeps one
    implementation of the text/markdown conversion instead of a parallel copy that
    drifts (the renderer already reads dicts, the preview reads records).
    """
    out: list[Block] = []
    for item in raw:
        if isinstance(item, Block):
            out.append(item)
        elif isinstance(item, Mapping):
            out.append(_block_from_mapping(item))
    return out


def _label_variants(labels: dict[str, str], extra: list[str] | None = None) -> list[str]:
    names = set(labels.values()) | set(labels.keys())
    if extra:
        names |= set(extra)
    return sorted((n.strip() for n in names if n and n.strip()), key=len, reverse=True)


def strip_role_labels(
    text: str, labels: dict[str, str], extra: list[str] | None = None
) -> str:
    """Remove a leading echo of one of *our* element labels.

    Handles "تیتر اصلی پوستر: تحلیل ...", "متن بدنه:" (label with no value) and
    "تیتر اصلی پوستر — تحلیل ...". The label is prompt scaffolding, never
    content, so removing it is not an edit of the model's prose; callers record
    what was removed.
    """
    if not text:
        return text
    # Only the first line can carry a leaked label; never touch mid-text colons.
    head, sep, tail = text.partition("\n")
    for name in _label_variants(labels, extra):
        if head.startswith(name):
            rest = head[len(name) :]
            if rest and rest[0] in _LABEL_SEP:
                head = rest.lstrip("".join(_LABEL_SEP) + " \t")
                break
            if not rest.strip():
                head = ""
                break
    out = head + (sep + tail if sep else "")
    return out.strip()


#: Inline markdown the provider adds when formatting its *answer*. A document
#: page must show "۱۵۰ مگاوات", not "**۱۵۰ مگاوات**".
_INLINE_MARKUP = (
    (re.compile(r"\*\*(.+?)\*\*", re.S), r"\1"),
    (re.compile(r"(?<!\w)__(.+?)__(?!\w)", re.S), r"\1"),
    (re.compile(r"`([^`]+)`"), r"\1"),
)


def strip_markup(text: str) -> str:
    """Remove inline markdown emphasis/code markers from a content string."""
    if not text:
        return text
    out = text
    for pattern, repl in _INLINE_MARKUP:
        out = pattern.sub(repl, out)
    return out


def flatten_prose(blocks: Sequence[Block | dict[str, Any]]) -> str:
    """Body prose only: paragraphs and list items. Headings, table rows and
    figure captions are excluded, matching the prompt's word-count definition."""
    blocks = as_blocks(blocks)
    parts: list[str] = []
    for b in blocks:
        if b.type == "paragraph" and b.text:
            parts.append(b.text)
        elif b.type == "list":
            parts.extend(b.items)
        elif b.type == "dialogue" and b.items:
            # Spoken lines are the page's readable content; they are measured with
            # the same word/sentence counters as prose, which is what makes a
            # per-domain length band meaningful for a comic page.
            parts.extend(b.items)
    return "\n\n".join(parts).strip()


def flatten_text(blocks: Sequence[Block | dict[str, Any]]) -> str:
    """The full document as plain text, for storage, sha256 and the legacy path."""
    blocks = as_blocks(blocks)
    parts: list[str] = []
    for b in blocks:
        if (b.type in ("title", "subtitle", "heading") and b.text) or (
            b.type == "paragraph" and b.text
        ):
            parts.append(b.text)
        elif b.type == "list" and b.items:
            parts.append("\n".join(f"- {i}" for i in b.items))
        elif b.type == "dialogue" and b.items:
            parts.append("\n".join(b.items))
        elif b.type == "table":
            rows = []
            if b.header:
                rows.append("| " + " | ".join(b.header) + " |")
            rows.extend("| " + " | ".join(r) + " |" for r in b.rows)
            if b.caption:
                parts.append(b.caption)
            parts.append("\n".join(rows))
        elif b.type == "figure":
            parts.append(f"[FIG: {b.caption or b.text}]")
        elif b.type == "formula" and b.latex:
            parts.append(b.latex)
        elif b.type == "field" and (b.label or b.value):
            parts.append(f"{b.label}: {b.value}".strip(": "))
    return "\n\n".join(p for p in parts if p).strip()


def flatten_markdown(blocks: Sequence[Block | dict[str, Any]]) -> str:
    """Document as markdown with *real* tables, for previews and the renderer."""
    blocks = as_blocks(blocks)
    out: list[str] = []
    for b in blocks:
        if b.type == "title" and b.text:
            out.append(f"# {b.text}")
        elif b.type in ("subtitle", "heading") and b.text:
            out.append(f"## {b.text}")
        elif b.type == "paragraph" and b.text:
            out.append(b.text)
        elif b.type == "list" and b.items:
            out.append("\n".join(f"- {i}" for i in b.items))
        elif b.type == "dialogue" and b.items:
            # One line per bubble, no bullet marker: a comic page is not a list.
            out.append("\n".join(b.items))
        elif b.type == "table":
            if b.caption:
                out.append(b.caption)
            header = b.header or (b.rows[0] if b.rows else [])
            rows = b.rows if b.header else b.rows[1:]
            width = max([len(header), *(len(r) for r in rows)], default=0)
            if width:
                head = (header + [" "] * width)[:width]
                # One entry, single newlines: a markdown table only exists when the
                # header, the separator and the rows are adjacent lines. Blank lines
                # between them (the joining separator) render as loose paragraphs.
                lines = [
                    "| " + " | ".join(head) + " |",
                    "| " + " | ".join("---" for _ in range(width)) + " |",
                ]
                lines.extend(
                    "| " + " | ".join((r + [" "] * width)[:width]) + " |" for r in rows
                )
                out.append("\n".join(lines))
        elif b.type == "figure":
            out.append(f"[FIG: {b.caption or b.text}]")
        elif b.type == "formula" and b.latex:
            out.append(f"$$\n{b.latex}\n$$")
        elif b.type == "field":
            out.append(f"{b.label}: {b.value}".strip(": "))
    return "\n\n".join(o for o in out if o).strip()


def decode(raw: str, labels: dict[str, str] | None = None) -> tuple[dict[str, Any], str]:
    """Full path: raw provider answer -> (record payload, text for the gates).

    Raises :class:`MalformedOutput` when the answer is not a usable document, so
    the caller can fall through to the next candidate model instead of recording
    a content rejection.
    """
    payload, repaired = extract_json_ex(raw)
    blocks = parse_blocks(payload)
    labels = labels or {}
    stripped: list[str] = []
    # Roles are structural ids and must be ASCII so the renderer can turn them into
    # usable CSS hooks. If the model answered with the Persian label instead, map it
    # back: the label is ours either way, and it must never reach the page.
    inverse = {v.strip(): k for k, v in labels.items() if v and v.strip()}
    inverse.update({k: k for k in labels})
    suspects: list[str] = []
    markup = 0
    for b in blocks:
        if b.role:
            b.role = inverse.get(b.role.strip(), b.role.strip())
        for attr in ("text", "caption", "value", "label", "title"):
            val = getattr(b, attr, "")
            if not val:
                continue
            unmarked = strip_markup(val)
            if unmarked != val:
                markup += 1
            new = strip_role_labels(unmarked, labels)
            if new != unmarked:
                stripped.append(unmarked[:60])
            elif any(unmarked.startswith(n) for n in _label_variants(labels)):
                # Starts with one of our labels but is a real sentence ("توالی
                # پنل‌های این صفحه ..."). Never edited: recorded so the leak is
                # measured instead of silently cleaned or silently shipped.
                suspects.append(unmarked[:60])
            setattr(b, attr, new)
        new_items: list[str] = []
        for item in b.items:
            unmarked = strip_markup(item)
            if unmarked != item:
                markup += 1
            cleaned = strip_role_labels(unmarked, labels)
            if cleaned != unmarked:
                stripped.append(unmarked[:60])
            new_items.append(cleaned)
        b.items = new_items
    # After the label/markup pass, so a caption that began with our own label is already
    # cleaned: an inline marker becomes a figure block instead of visible page text.
    blocks = promote_figures(blocks)
    demoted = [
        str(b.role or "heading") for b in blocks if b.type == "heading" and _is_long(b)
    ]
    blocks = demote_long_headings(blocks)
    title = strip_markup(_as_str(payload.get("title")))
    subtitle = strip_markup(_as_str(payload.get("subtitle")))
    if title and title != _as_str(payload.get("title")):
        markup += 1
    if subtitle and subtitle != _as_str(payload.get("subtitle")):
        markup += 1
    if title:
        blocks.insert(0, Block(type="title", text=strip_role_labels(title, labels)))
    if subtitle:
        blocks.insert(
            1 if title else 0,
            Block(type="subtitle", text=strip_role_labels(subtitle, labels)),
        )
    record = {
        "title": next((b.text for b in blocks if b.type == "title" and b.text), ""),
        "title_en": _as_str(payload.get("title_en")),
        "questions": payload.get("questions"),
        "facts": payload.get("facts"),
        "blocks": [b.to_dict() for b in blocks],
        "has_table": any(b.type == "table" and (b.header or b.rows) for b in blocks),
        "has_figure": any(b.type == "figure" for b in blocks),
        "label_echo_stripped": sorted(set(stripped)),
        "markup_fields_stripped": markup,
        "json_repaired": repaired,
        "label_prefix_suspect": sorted(set(suspects)),
        "heading_demoted": sorted(set(demoted)),
    }
    return record, flatten_text(blocks)
