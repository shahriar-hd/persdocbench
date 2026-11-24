"""D46: the provider answers with JSON blocks, not free prose.

The two defects these tests lock down (both observed on 2026-11-20):

* a table-native document (invoice/form/medical) rendered with **no table**,
  because "|" rows never came back in prose;
* the model echoed *our* element labels as literal page text, so a poster page
  read "تیتر اصلی پوستر: ...".
"""

from __future__ import annotations

import pytest

from persdocbench.content.blocks import (
    HEADING_MAX_WORDS,
    Block,
    MalformedOutput,
    block_has_content,
    decode,
    demote_long_headings,
    drop_empty_blocks,
    extract_json,
    extract_json_ex,
    flatten_markdown,
    flatten_prose,
    flatten_text,
    page_words,
    parse_blocks,
    repair_json,
    strip_role_labels,
)

LABELS = {"headline": "تیتر اصلی پوستر", "subtitle": "زیرتیتر", "body": "متن بدنه"}


def test_extract_json_accepts_bare_object():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_unwraps_code_fence():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_ignores_leading_prose():
    assert extract_json('البته! این سند است:\n{"a": 1}') == {"a": 1}


@pytest.mark.parametrize("raw", ["", "   ", "no json here", "[1,2,3]", '{"a": '])
def test_extract_json_rejects_non_documents(raw):
    with pytest.raises(MalformedOutput):
        extract_json(raw)


def test_parse_blocks_requires_blocks_array():
    with pytest.raises(MalformedOutput):
        parse_blocks({"title": "x"})


def test_parse_blocks_keeps_unknown_kind_as_paragraph_text():
    blocks = parse_blocks({"blocks": [{"type": "callout", "text": "متن هشدار"}]})
    assert [b.type for b in blocks] == ["paragraph"]
    assert blocks[0].text == "متن هشدار"


def test_strip_role_labels_removes_leading_label_colon():
    assert (
        strip_role_labels("تیتر اصلی پوستر: تحلیل بار شبکه", LABELS) == "تحلیل بار شبکه"
    )


def test_strip_role_labels_drops_a_lone_label_line():
    assert strip_role_labels("متن بدنه:", LABELS) == ""


def test_strip_role_labels_never_touches_mid_text_colon():
    text = "بر پایهٔ گزارش: مصرف اوج ۱۵۰ مگاوات است"
    assert strip_role_labels(text, LABELS) == text


def test_strip_role_labels_keeps_a_sentence_starting_with_the_same_words():
    text = "تیتر اصلی پوستر باید کوتاه باشد"  # no separator -> content, not a label
    assert strip_role_labels(text, LABELS) == text


def test_decode_returns_blocks_and_a_figure_marker():
    raw = (
        '{"title": "گزارش بار", "blocks": ['
        '{"type": "paragraph", "role": "body", "text": "مصرف اوج ۱۵۰ مگاوات بود."},'
        '{"type": "figure", "role": "figure", "caption": "نمودار بار روزانه"},'
        '{"type": "table", "role": "table", "caption": "جدول ۱", '
        '"header": ["ساعت", "بار"], "rows": [["۱۸", "۱۵۰"]]}]}'
    )
    record, text = decode(raw, LABELS)
    assert record["has_table"] is True
    assert record["has_figure"] is True
    assert "[FIG: نمودار بار روزانه]" in text
    assert "| ساعت | بار |" in text


def test_decode_strips_an_echoed_label_and_reports_it():
    raw = (
        '{"blocks": [{"type": "paragraph", "role": "body", '
        '"text": "تیتر اصلی پوستر: تحلیل بار شبکه"}]}'
    )
    record, text = decode(raw, LABELS)
    assert "تیتر اصلی پوستر" not in text
    assert record["label_echo_stripped"] == ["تیتر اصلی پوستر: تحلیل بار شبکه"]


def test_flatten_prose_is_body_only():
    raw = (
        '{"blocks": ['
        '{"type": "heading", "text": "سرتیتر"},'
        '{"type": "paragraph", "text": "یک دو سه چهار"},'
        '{"type": "table", "header": ["a", "b"], "rows": [["c", "d"]]},'
        '{"type": "list", "items": ["پنج شش"]}]}'
    )
    blocks = parse_blocks(extract_json(raw))
    assert flatten_prose(blocks) == "یک دو سه چهار\n\nپنج شش"


def test_flatten_markdown_emits_a_real_table_with_a_separator_row():
    raw = (
        '{"blocks": [{"type": "table", "caption": "جدول ۱", "header": ["ساعت", "بار"], '
        '"rows": [["۱۸", "۱۵۰"], ["۱۹", "۱۴۲"]]}]}'
    )
    md = flatten_markdown(parse_blocks(extract_json(raw)))
    lines = md.splitlines()
    assert "| ساعت | بار |" in lines
    assert "| --- | --- |" in lines
    assert "| ۱۸ | ۱۵۰ |" in lines


def test_flatten_markdown_pads_ragged_rows_to_the_header_width():
    raw = '{"blocks": [{"type": "table", "header": ["a", "b"], "rows": [["1"]]}]}'
    md = flatten_markdown(parse_blocks(extract_json(raw)))
    assert "| 1 |   |" in md


def test_flatten_text_keeps_titles_and_field_pairs():
    raw = (
        '{"title": "فرم پذیرش", "blocks": ['
        '{"type": "field", "label": "نام", "value": "زهرا"}]}'
    )
    _record, text = decode(raw)
    assert "فرم پذیرش" in text
    assert "نام: زهرا" in text


def test_decode_never_raises_on_a_label_only_block():
    record, text = decode(
        '{"blocks": [{"type": "paragraph", "text": "متن بدنه:"}]}', LABELS
    )
    assert text == ""
    # Once the label is stripped nothing is left, and an element with no content is not
    # a page element: it is dropped instead of rendering as an empty div (D54).
    assert record["blocks"] == []


def test_strip_markup_removes_provider_emphasis_and_backticks():
    from persdocbench.content.blocks import strip_markup

    assert strip_markup("**۱۵۰ مگاوات**") == "۱۵۰ مگاوات"
    assert strip_markup("`bar نامی`") == "bar نامی"
    assert strip_markup("__مهم__") == "مهم"
    assert strip_markup("متن بی‌نشانه") == "متن بی‌نشانه"


def test_decode_reports_stripped_markup_counts():
    raw = '{"blocks": [{"type": "paragraph", "text": "**۱۵۰ مگاوات** بود."}]}'
    record, text = decode(raw, LABELS)
    assert text == "۱۵۰ مگاوات بود."
    assert record["markup_fields_stripped"] == 1


def test_decode_canonicalises_a_persian_role_back_to_its_id():
    raw = '{"blocks": [{"type": "paragraph", "role": "متن بدنه", "text": "متن"}]}'
    record, _ = decode(raw, LABELS)
    assert record["blocks"][0]["role"] == "body"


def test_decode_keeps_a_role_it_does_not_know():
    raw = '{"blocks": [{"type": "paragraph", "role": "masthead", "text": "متن"}]}'
    record, _ = decode(raw, LABELS)
    assert record["blocks"][0]["role"] == "masthead"


def test_decode_flags_a_label_prefixed_sentence_without_editing_it():
    """'توالی پنل‌های این صفحه ...' is a real sentence: keep it, report it."""
    raw = '{"blocks": [{"type": "paragraph", "role": "panel_flow", "text": "متن بدنه این گزارش را می‌خوانیم"}]}'
    record, text = decode(raw, LABELS)
    assert text == "متن بدنه این گزارش را می‌خوانیم"
    assert record["label_prefix_suspect"] == ["متن بدنه این گزارش را می‌خوانیم"]
    assert record["label_echo_stripped"] == []


def test_extract_json_repairs_a_backslash_the_grammar_forbids():
    """Persian prose occasionally emits \\% or \\_; the character is kept, the syntax fixed."""
    raw = '{"blocks": [{"type": "paragraph", "text": "نرخ رشد ۱۲\\% است"}]}'
    payload, repaired = extract_json_ex(raw)
    assert repaired is True
    assert payload["blocks"][0]["text"] == "نرخ رشد ۱۲\\% است"


def test_extract_json_reports_an_unrepaired_clean_parse():
    payload, repaired = extract_json_ex('{"a": 1}')
    assert (payload, repaired) == ({"a": 1}, False)


def test_repair_json_returns_none_when_there_is_nothing_to_repair():
    assert repair_json('{"a": "b"}') is None


def test_extract_json_repairs_a_raw_control_character():
    payload, repaired = extract_json_ex('{"a": "b\x01c"}')
    assert repaired is True
    assert payload["a"] == "b\x01c"


def test_decode_marks_a_repaired_answer():
    raw = '{"blocks": [{"type": "paragraph", "text": "نرخ ۱۲\\% رشد"}]}'
    record, text = decode(raw)
    assert record["json_repaired"] is True
    assert "۱۲" in text


def test_flatten_accepts_stored_dicts_as_well_as_block_objects():
    """A record on disk holds dicts; the preview must not need a second renderer."""
    stored = [
        {"type": "title", "text": "عنوان"},
        {"type": "table", "header": ["ردیف", "مبلغ"], "rows": [["۱", "۲۰۰"]]},
        {"type": "figure", "caption": "نمودار"},
    ]
    md = flatten_markdown(stored)
    assert md.startswith("# عنوان")
    assert "| ردیف | مبلغ |" in md and "| --- | --- |" in md
    assert "[FIG: نمودار]" in md and "[FIG: نمودار]" in flatten_text(stored)
    # a markdown table only exists if its lines are adjacent
    assert "| ردیف | مبلغ |\n| --- | --- |\n| ۱ | ۲۰۰ |" in md


def test_flatten_ignores_junk_entries_and_keeps_going():
    md = flatten_markdown([{"text": "بدون نوع"}, {"type": "paragraph", "text": "متن"}])
    assert "بدون نوع" in md and "متن" in md


# --- D54: per-domain content shapes -----------------------------------------
def test_parse_blocks_accepts_a_dialogue_block_with_a_text_list():
    """A comic page is naturally answered as a list of spoken lines."""
    payload = {
        "blocks": [
            {
                "type": "dialogue",
                "role": "dialogue_bubbles",
                "text": ["آهای کمک", "سوبرمن تو برگشتی؟"],
            }
        ]
    }
    blocks = parse_blocks(payload)
    assert blocks[0].items == ["آهای کمک", "سوبرمن تو برگشتی؟"]


def test_parse_blocks_accepts_the_compact_text_list_shape():
    """{"text": [lines]} with no blocks array is still a document (not malformed)."""
    blocks = parse_blocks({"text": ["آهای کمک", "سوبرمن تو برگشتی؟"]})
    assert blocks[0].type == "dialogue"
    assert blocks[0].items == ["آهای کمک", "سوبرمن تو برگشتی؟"]


def test_parse_blocks_accepts_a_compact_text_string():
    blocks = parse_blocks({"text": "یک بند کامل."})
    assert blocks[0].type == "paragraph"
    assert blocks[0].text == "یک بند کامل."


def test_parse_blocks_still_rejects_a_payload_with_no_content():
    with pytest.raises(MalformedOutput):
        parse_blocks({"title": "فقط عنوان"})


def test_parse_blocks_drops_empty_blocks():
    payload = {
        "blocks": [
            {"type": "paragraph", "text": "   "},
            {"type": "paragraph", "text": "متن"},
        ]
    }
    assert [b.text for b in parse_blocks(payload)] == ["متن"]


def test_dialogue_lines_are_measured_as_prose():
    """A bubble set is the page's readable content, so the length band applies to it."""
    raw = (
        '{"blocks": [{"type": "dialogue", "items": ["آهای کمک", "برگشتی؟"]}, '
        '{"type": "narration_boxes", "items": ["کوچه، غروب."]}]}'
    )
    record, text = decode(raw)
    assert "آهای کمک" in text and "کوچه، غروب." in text
    assert record["blocks"][0]["type"] == "dialogue"


def test_a_bare_figure_marker_becomes_a_figure_block():
    """The marker is our scaffolding: it must never be visible page text."""
    raw = '{"blocks": [{"type": "paragraph", "text": "[FIG: نمودار فروش]"}]}'
    record, _ = decode(raw)
    kinds = [b["type"] for b in record["blocks"]]
    assert kinds == ["figure"]
    assert record["blocks"][0]["caption"] == "نمودار فروش"
    # The flattener still writes the marker (that is its contract, D40); what matters is
    # that no *block* carries it as text any more, so no page can show it.
    assert all("[FIG" not in (b.get("text") or "") for b in record["blocks"])
    assert record["has_figure"] is True


def test_an_inline_figure_marker_splits_the_paragraph():
    raw = (
        '{"blocks": [{"type": "paragraph", "text": "متن پیش. [FIG: نمودار رشد] '
        'کپشن: این نمودار روند رشد را نشان می‌دهد. متن پس."}]}'
    )
    record, _ = decode(raw)
    got = [(b["type"], b.get("text") or b.get("caption")) for b in record["blocks"]]
    assert got == [
        ("paragraph", "متن پیش."),
        ("figure", "نمودار رشد این نمودار روند رشد را نشان می‌دهد."),
        ("paragraph", "متن پس."),
    ]


def test_a_marker_inside_a_list_item_becomes_its_own_figure_block():
    raw = (
        '{"blocks": [{"type": "list", "role": "narration_boxes", '
        '"items": ["کارگاه، غروب.", "[FIG: نقشهٔ مسیر]"]}]}'
    )
    record, _ = decode(raw)
    assert [b["type"] for b in record["blocks"]] == ["list", "figure"]
    assert record["blocks"][0]["items"] == ["کارگاه، غروب."]


# --- D56: a heading that is a paragraph is a wrong label, not a layout choice -------


def test_a_paragraph_length_heading_is_demoted_with_its_role_kept():
    body = " ".join(["واژه"] * 40)
    raw = '{"blocks": [{"type": "heading", "role": "method", "text": "' + body + '"}]}'
    record, _ = decode(raw)
    assert [b["type"] for b in record["blocks"]] == ["paragraph"]
    assert record["blocks"][0]["role"] == "method"
    assert record["blocks"][0]["text"] == body  # text is never edited
    assert record["heading_demoted"] == ["method"]


def test_a_short_heading_stays_a_heading():
    raw = '{"blocks": [{"type": "heading", "role": "method", "text": "روش کار"}]}'
    record, _ = decode(raw)
    assert [b["type"] for b in record["blocks"]] == ["heading"]
    assert record["heading_demoted"] == []


def test_a_heading_of_exactly_the_limit_stays_a_heading():
    text = " ".join(["واژه"] * HEADING_MAX_WORDS)
    raw = '{"blocks": [{"type": "heading", "text": "' + text + '"}]}'
    record, _ = decode(raw)
    assert [b["type"] for b in record["blocks"]] == ["heading"]


def test_the_demotion_rule_is_pure_and_does_not_mutate_its_input():
    block = Block(type="heading", role="abstract", text=" ".join(["واژه"] * 30))
    got = demote_long_headings([block])
    assert got[0].type == "paragraph"
    assert block.type == "heading"  # the caller's block is untouched
    assert HEADING_MAX_WORDS == 12


# --------------------------------------------------------------------------- #
# an empty element is not ground truth
# --------------------------------------------------------------------------- #
def test_a_heading_with_only_a_role_is_invisible():
    # Measured on merged-corpus3: 5,364 headings carried a role and no text — the model
    # answered with an element label, D46 stripped the echo, the empty element survived.
    assert not block_has_content({"type": "heading", "role": "closing"})


def test_a_field_with_only_a_value_is_content():
    assert block_has_content(
        {"type": "field", "role": "reference_line", "value": "۰۲۳/۴۵"}
    )
    assert block_has_content({"type": "list", "items": ["یک"]})
    assert block_has_content({"type": "dialogue", "items": ["برو!"]})
    assert block_has_content({"type": "table", "header": ["الف"], "rows": [["۱"]]})
    assert block_has_content({"type": "figure", "caption": "نمودار رشد"})


def test_only_invisible_blocks_are_dropped():
    record = {
        "unit_id": "x_0001",
        "words": 42,
        "blocks": [
            {"type": "title", "text": "سند"},
            {"type": "heading", "role": "closing"},
            {"type": "field", "role": "ref", "label": "شماره", "value": "۱"},
            {"type": "paragraph", "text": "متن"},
        ],
    }
    out, dropped = drop_empty_blocks(record)
    assert dropped == 1
    assert [b["type"] for b in out["blocks"]] == ["title", "field", "paragraph"]
    assert out["words"] == 42  # no other field is touched
    assert len(record["blocks"]) == 4  # the caller's record is untouched


def test_a_record_with_nothing_visible_reports_itself():
    out, dropped = drop_empty_blocks(
        {"unit_id": "x", "blocks": [{"type": "heading"}, {"type": "subtitle"}]}
    )
    assert dropped == 2
    assert out["blocks"] == []


def test_a_clean_record_is_returned_unchanged_with_a_zero_count():
    record = {"unit_id": "x", "blocks": [{"type": "paragraph", "text": "متن"}]}
    out, dropped = drop_empty_blocks(record)
    assert dropped == 0
    assert out == record


# --------------------------------------------------------------------------- #
# page_words: the word count a rendered page must reproduce
# --------------------------------------------------------------------------- #
def test_page_words_counts_every_visible_field():
    blocks = [
        {"type": "title", "text": "عنوان سند"},
        {
            "type": "table",
            "caption": "جدول یک دو سه",
            "header": ["الف"],
            "rows": [["ب", "پ"]],
        },
        {"type": "field", "label": "شماره", "value": "یکصد"},
        {"type": "figure", "caption": "نمودار روند شاخص"},
    ]
    # title 2 + table (caption 4 + header 1 + two cells 2 = 7) + field (label+value 2)
    # + figure caption 3
    assert page_words(blocks) == 14


def test_page_words_ignores_invisible_blocks_and_the_stored_word_field():
    record = {
        "unit_id": "x",
        "words": 999,  # measured on the raw answer, not on the page
        "blocks": [
            {"type": "heading", "role": "closing"},
            {"type": "paragraph", "text": "یک دو"},
        ],
    }
    assert page_words(record) == 2


def test_page_words_counts_a_lead_sentence_and_its_items_once():
    # A list or dialogue block renders the lead sentence *and* its items; counting only the
    # items is what let the sentence disappear from a page without any check noticing.
    blocks = [
        {"type": "list", "text": "فهرست اقلام:", "items": ["قلم", "کاغذ"]},
        {"type": "dialogue", "text": "روایت صحنه", "items": ["سلام", "خوبی"]},
    ]
    assert page_words(blocks) == 2 + 2 + 2 + 2


def test_page_words_counts_a_legacy_fields_mapping():
    blocks = [{"type": "field", "fields": {"مبلغ": "۲۵۰", "تاریخ": "۱۴۰۲"}}]
    assert page_words(blocks) == 4


def test_dropping_empty_blocks_cannot_change_the_page_word_count():
    record = {
        "unit_id": "x",
        "blocks": [
            {"type": "heading", "role": "a"},
            {"type": "paragraph", "text": "یک دو سه"},
        ],
    }
    assert page_words(drop_empty_blocks(record)[0]) == page_words(record) == 3
