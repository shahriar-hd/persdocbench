"""Tests for the figure-caption pass (D54).

Two behaviours decide whether an image-slot page is complete, and both are pure:

* a provider answer becomes a caption only when it is a single clean line -- an answer
  that echoes the request's own markers, announces itself with a label, or arrives as a
  paragraph must be retried, not stored;
* the caption joins the record as a ``figure`` block, placed with the prose, and the
  page's own text, word count and gate report are left exactly as generated.
"""

from __future__ import annotations

from persdocbench.content.figures import (
    MAX_CAPTION_WORDS,
    augment,
    document_title,
    insert_position,
    sanitize_caption,
)


def _blocks(*spec: str) -> list[dict[str, object]]:
    return [{"type": t, "role": t, "text": f"متن {t}"} for t in spec]


# ---------------------------------------------------------------------------
# sanitize_caption
# ---------------------------------------------------------------------------
def test_a_plain_one_line_caption_is_kept() -> None:
    caption = "نمودار توزیع تنش در ناحیهٔ اتصال با بار نامی ۵۰ کیلونیوتن"
    assert sanitize_caption(caption) == caption


def test_markup_and_request_markers_are_rejected() -> None:
    # Each of these proves the answer echoed the request or the block layer's syntax.
    for raw in (
        "",
        "   ",
        "[FIG: نمودار تنش]",
        "شرح تصویر: نمودار تنش",
        "کپشن نمودار تنش",
        '{"type": "figure", "caption": "نمودار تنش"}',
        "```نمودار تنش```",
    ):
        assert sanitize_caption(raw) is None, raw


def test_an_announcing_label_is_stripped_once() -> None:
    # A label in front of the answer is our scaffolding, not the page's: the caption
    # behind it is still the page's caption. "شرح تصویر" as a *marker* is a different
    # case -- that one is rejected above, because it shows the request was echoed.
    assert sanitize_caption("شرح: نمودار تنش موضعی در محل اتصال") == (
        "نمودار تنش موضعی در محل اتصال"
    )
    assert sanitize_caption("عنوان: نمودار تنش موضعی در محل اتصال") == (
        "نمودار تنش موضعی در محل اتصال"
    )


def test_a_sentence_that_merely_contains_a_colon_is_kept() -> None:
    # Only a short leading head is a label; a long head is part of the caption.
    caption = "نمودار مقایسه دو شیوهٔ آبیاری: قطره‌ای در برابر سطحی"
    assert sanitize_caption(caption) == caption


def test_wrapping_quotes_and_dashes_are_stripped() -> None:
    assert sanitize_caption("«نمودار توزیع تنش در محل اتصال»") == (
        "نمودار توزیع تنش در محل اتصال"
    )
    assert sanitize_caption("- نقشهٔ شبکهٔ توزیع آب روستایی -") == (
        "نقشهٔ شبکهٔ توزیع آب روستایی"
    )


def test_a_paragraph_is_not_a_caption() -> None:
    long_answer = " ".join(f"واژه{i}" for i in range(MAX_CAPTION_WORDS + 1))
    assert sanitize_caption(long_answer) is None
    assert sanitize_caption("دو واژه") is None  # too short to say anything


def test_a_multiline_answer_is_joined_not_truncated() -> None:
    assert sanitize_caption("نمودار توزیع\nتنش موضعی در محل اتصال") == (
        "نمودار توزیع تنش موضعی در محل اتصال"
    )


# ---------------------------------------------------------------------------
# placement and augmentation
# ---------------------------------------------------------------------------
def test_the_figure_follows_the_last_paragraph() -> None:
    blocks = _blocks("title", "heading", "paragraph", "heading", "paragraph", "heading")
    assert insert_position(blocks) == 5


def test_a_page_without_paragraphs_gets_the_figure_last() -> None:
    assert insert_position(_blocks("title", "dialogue", "list")) == 3
    assert insert_position([]) == 0


def test_augment_adds_the_block_without_touching_the_page_text() -> None:
    record = {
        "unit_id": "academic_paper_0005",
        "domain": "academic_paper",
        "text": "متن صفحه",
        "words": 412,
        "text_sha256": "abc",
        "has_figure": False,
        "blocks": _blocks("title", "paragraph", "heading"),
        "gate": {"words": 412},
    }
    out = augment(record, "نمودار تنش موضعی در محل اتصال")

    assert out["has_figure"] is True
    assert out["figure_caption"] == "نمودار تنش موضعی در محل اتصال"
    assert out["text"] == "متن صفحه"
    assert out["words"] == 412
    assert out["text_sha256"] == "abc"
    assert out["gate"] == {"words": 412}
    assert [b["type"] for b in out["blocks"]] == [
        "title",
        "paragraph",
        "figure",
        "heading",
    ]

    # The input record is not mutated: a pass must not rewrite what it read.
    assert record["has_figure"] is False
    assert record["blocks"] == _blocks("title", "paragraph", "heading")


def test_augment_keeps_a_page_that_already_had_a_table() -> None:
    record = {"blocks": [{"type": "table", "role": "lab_values", "rows": []}]}
    out = augment(record, "نمودار روند شاخص‌های آزمایشگاهی")
    assert [b["type"] for b in out["blocks"]] == ["table", "figure"]


# ---------------------------------------------------------------------------
# document_title
# ---------------------------------------------------------------------------
def test_the_title_comes_from_the_title_block() -> None:
    record = {
        "text": "سر صفحه",
        "blocks": [
            {"type": "title", "text": "ارزیابی عملکرد مکانیکی تجهیزات"},
            {"type": "paragraph", "text": "متن"},
        ],
    }
    assert document_title(record) == "ارزیابی عملکرد مکانیکی تجهیزات"


def test_a_page_without_a_title_block_falls_back_to_its_opening_words() -> None:
    record = {"text": " ".join(f"w{i}" for i in range(30)), "blocks": []}
    assert document_title(record) == " ".join(f"w{i}" for i in range(12))


def test_an_empty_title_block_is_not_a_title() -> None:
    record = {
        "text": "متن صفحه",
        "blocks": [{"type": "title", "text": "   "}, {"type": "paragraph", "text": "م"}],
    }
    assert document_title(record) == "متن صفحه"
