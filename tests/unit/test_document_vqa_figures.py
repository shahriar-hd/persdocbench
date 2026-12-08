from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from persdocbench.content.blocks import decode, flatten_markdown
from persdocbench.content.figures import printed_caption
from persdocbench.content.formulas import latex_fragment
from persdocbench.content.questions import (
    combine_questions,
    draft_questions,
    model_questions_for,
    typed_questions,
    validated_model_questions,
)
from persdocbench.render.document_graphics import (
    for_document,
    graphics_for_document,
    table_chart,
)
from persdocbench.render.figure_plan import plan_figures
from persdocbench.render.image_index import (
    ImageIndex,
    image_key,
    normalized,
    query_for,
    query_hash,
)
from persdocbench.render.real_images import RealImage, RealImageManifest, sha256_file


def test_bilingual_metadata_survives_decoding_without_entering_page_text() -> None:
    record, text = decode(
        '{"title":"رصد مشتری","title_en":"Observing Jupiter","blocks":['
        '{"type":"paragraph","text":"لکهٔ سرخ در جو مشتری دیده می‌شود."},'
        '{"type":"figure","figure_kind":"photo","caption":"نمای مشتری",'
        '"caption_en":"Jupiter through Hubble"}]}'
    )
    assert record["title"] == "رصد مشتری"
    assert query_for(record) == "Observing Jupiter. Jupiter through Hubble"
    assert "Jupiter" not in text


def test_only_visible_answers_and_final_payable_total_are_used() -> None:
    blocks = [
        {
            "type": "field",
            "role": "amount_due",
            "label": "مبلغ قابل پرداخت",
            "value": "۱۵۰٬۰۰۰",
        },
        {"type": "figure", "caption": "دوربین"},
        {"type": "paragraph", "text": "انبار غربی در روز سه‌شنبه باز است."},
    ]
    qs, roles = draft_questions(
        "invoice",
        [
            {"question": "مبلغ قابل پرداخت چند تومان است؟", "answer_role": "amount_due"},
            {"question": "مبلغ فاکتور چقدر است؟", "answer": "۱۵۰"},
            {"question": "چه وسیله‌ای دیده می‌شود؟", "answer": "دوربین"},
            {"question": "کدام انبار باز است؟", "answer": "انبار غربی"},
        ],
        blocks,
    )
    assert [(q["answer"], q["evidence_ids"]) for q in qs] == [
        ("۱۵۰٬۰۰۰", ["b0"]),
        ("انبار غربی", ["b2"]),
    ]
    assert all(q["review_status"] == "machine_proposed" for q in qs)
    assert roles == {"amount_due", "paragraph"}


def test_typed_facts_build_questions_from_visible_decimal_and_meeting_day() -> None:
    blocks = [
        {"type": "title", "text": "گزارش مصرف آب در کارگاه"},
        {
            "id": "b7",
            "type": "paragraph",
            "role": "lead",
            "text": "نشست آموزشی روز سه‌شنبه برگزار شد. حجم مصرف‌شده ۵٫۸ لیتر بود.",
        },
    ]
    facts = [
        {"question": "یک جمله؟", "answer": "سه‌شنبه"},
        {
            "kind": "quantity",
            "evidence_role": "lead",
            "label": "حجم مصرف‌شده",
            "answer": "۵",
        },
        {
            "kind": "quantity",
            "evidence_role": "lead",
            "label": "حجم مصرف‌شده",
            "answer": "۵٫۸",
        },
    ]
    questions = typed_questions("sample", facts, blocks, include_title=True)
    assert [(question["fact_kind"], question["answer"]) for question in questions] == [
        ("title", "گزارش مصرف آب در کارگاه"),
        ("weekday", "سه‌شنبه"),
        ("quantity", "۵٫۸"),
    ]
    assert questions[-1]["normalized_answer"] == 5.8
    assert questions[-1]["evidence_ids"] == ["b7"]


def test_model_questions_validate_actual_json_types_and_grounded_quotes() -> None:
    blocks = [
        {
            "id": "b1",
            "type": "paragraph",
            "text": "حجم آب مصرف‌شده ۵٫۸ لیتر بود. دروازه باز نیست.",
        },
        {
            "id": "b7",
            "type": "table",
            "header": ["روز", "شمار"],
            "rows": [["سه‌شنبه", "۰"]],
        },
    ]
    quantity = {
        "question": "حجم آب مصرف‌شده چند لیتر بود؟",
        "answer_type": "float",
        "answer": 5.8,
        "answer_raw": "۵٫۸",
        "block_id": "b1",
        "evidence_quote": "حجم آب مصرف‌شده ۵٫۸ لیتر بود",
    }
    flag = {
        "question": "آیا دروازه باز است؟",
        "answer_type": "boolean",
        "answer": False,
        "block_id": "b1",
        "evidence_quote": "دروازه باز نیست",
    }
    count = {
        "question": "شمار ثبت‌شده در روز یادشده چند مورد است؟",
        "answer_type": "int",
        "answer": 0,
        "answer_raw": "۰",
        "block_id": "b7",
        "evidence_quote": "۰",
    }
    day = {
        "question": "نام روز در جدول چیست؟",
        "answer_type": "string",
        "answer": "سه‌شنبه",
        "block_id": "b7",
        "evidence_quote": "سه‌شنبه",
    }
    accepted = validated_model_questions(
        [
            quantity,
            flag,
            count,
            day,
            {**quantity, "question": "حجم آب ۵٫۸ لیتر بود؟"},
            {**quantity, "answer": "5.8"},
            {**quantity, "answer": 5.1},
            {**flag, "answer": True},
            {
                **day,
                "answer": "دروازه باز نیست",
                "block_id": "b1",
                "evidence_quote": "دروازه باز نیست",
            },
        ],
        blocks,
        model="nvidia/model",
    )
    assert [
        (item["answer_type"], item["answer"], item["answer_raw"]) for item in accepted
    ] == [
        ("float", 5.8, "۵٫۸"),
        ("boolean", False, "خیر"),
        ("int", 0, "۰"),
        ("string", "سه‌شنبه", "سه‌شنبه"),
    ]
    assert all(item["question_model"] == "nvidia/model" for item in accepted)


def test_saved_model_question_and_derived_title_survive_together() -> None:
    blocks = [
        {"id": "b0", "type": "title", "text": "ارزیابی آب منطقه"},
        {"id": "b1", "type": "paragraph", "text": "نمونه در پارس‌آباد طبقه‌بندی شد."},
    ]
    record = {
        "provider_output": "original response",
        "model": "nvidia/model",
        "questions": [
            {
                "question": "نمونه در کجا طبقه‌بندی شد؟",
                "answer": "پارس‌آباد",
                "evidence_ids": ["b1"],
            },
        ],
    }
    authored = model_questions_for(record, list(reversed(blocks)))
    assert authored[0]["evidence_ids"] == ["b1"]
    merged = combine_questions(
        "sample", typed_questions("sample", None, blocks, include_title=True), authored
    )
    assert [item["generation_source"] for item in merged] == ["visible_block", "llm"]
    assert [item["question_id"] for item in merged] == ["sample:q1", "sample:q2"]
    assert model_questions_for(record, blocks[:1]) == []


def test_model_question_can_cite_a_long_printed_clause() -> None:
    evidence = (
        "همه طرفین پرونده در جلسه به اسناد اشاره کردند؛ " * 6
        + "مهلت اعتراض به حکم ۲۰ روز است."
    )
    blocks = [{"id": "b2", "type": "paragraph", "text": evidence}]
    question = {
        "question": "مهلت اعتراض به حکم چند روز است؟",
        "answer_type": "int",
        "answer": 20,
        "answer_raw": "۲۰",
        "evidence_quote": evidence,
        "block_id": "b2",
    }
    accepted = validated_model_questions([question], blocks, model="nvidia/model")
    assert len(accepted) == 1
    assert accepted[0]["evidence_quote"] == evidence


def test_chart_requires_comparable_rows_and_diagram_requires_a_slot() -> None:
    block = {
        "header": ["زمان", "مقدار"],
        "rows": [["صبح", "۳ ثانیه"], ["ظهر", "۵ میلی‌ثانیه"]],
    }
    assert table_chart(block, 0, kind="line") is None
    block["rows"][1][1] = "۵ ثانیه"
    chart = table_chart(block, 0, kind="line")
    assert chart is not None and chart.series == (("مقدار (ثانیه)", (3.0, 5.0)),)
    steps = ["سنسور را بررسی کنید", "مقدار مرجع را ثبت کنید"]
    record = {
        "domain": "technical_manual",
        "blocks": [{"type": "list", "role": "procedure_steps", "items": steps}],
    }
    assert for_document(record) is None
    record["blocks"].append(
        {"type": "figure", "figure_kind": "flowchart", "items": steps}
    )
    plan = for_document(record)
    assert plan is not None and plan[0] == 1


def test_index_and_planner_assign_a_source_to_only_one_document(tmp_path: Path) -> None:
    file = tmp_path / "sample.png"
    Image.new("RGB", (30, 20), "navy").save(file)
    img = RealImage(
        "File:Library.png",
        file.name,
        "wikimedia_commons",
        "https://commons.wikimedia.org/wiki/File:Library.png",
        "CC0",
        "",
        "Test",
        30,
        20,
        sha256_file(file),
        description="Historic book stacks",
    )
    key = image_key(img)
    index_file = tmp_path / "index.npz"
    ImageIndex("model", (key,), normalized([[3, 0]])).save(index_file)
    assert ImageIndex.load(index_file).search([[2, 0]], limit=1, minimum=0.9) == [
        [(key, 1.0)]
    ]
    unit = {
        "title_en": "Library",
        "blocks": [
            {
                "type": "figure",
                "figure_kind": "photo",
                "caption_en": "Historic book stacks",
            }
        ],
    }
    units = [dict(unit, unit_id=uid) for uid in ("first", "best", "edited")]
    matches = {
        uid: {
            "query_sha256": query_hash(query_for(unit)),
            "candidates": [{"image_key": key, "score": score}],
        }
        for uid, score in (("first", 0.8), ("best", 0.9), ("edited", 1.0))
    }
    units[2]["title_en"] = "Revised title"
    manifest = RealImageManifest(images={"viquae": [img]}, root=tmp_path)
    result = plan_figures(units, target=3, seed=1, manifest=manifest, matches=matches)
    assert list(result) == ["best"]
    assert result["best"][0].image == img


def test_newspaper_places_multiple_figures_in_block_order_and_invoice_has_no_chart() -> (
    None
):
    graph = {
        "type": "figure",
        "figure_kind": "line",
        "header": ["زمان", "شمار"],
        "rows": [["صبح", "۳"], ["ظهر", "۵"]],
    }
    diagram = {
        "type": "figure",
        "figure_kind": "diagram",
        "diagram": {
            "layout": "branch",
            "nodes": [
                {"id": "first", "label": "ورودی"},
                {"id": "last", "label": "خروجی"},
            ],
            "edges": [{"from": "first", "to": "last", "label": "مسیر"}],
        },
    }
    blocks = [
        {"type": "paragraph", "text": "وضعیت پایانه"},
        graph,
        {"type": "paragraph", "text": "مسیر تازه"},
        diagram,
    ]
    news = {"unit_id": "news", "domain": "news_web", "blocks": blocks}
    invoice = {**news, "unit_id": "sale", "domain": "financial_invoice"}
    results = plan_figures([news, invoice], target=2, seed=1, manifest=None, matches={})
    assert list(results) == ["news"]
    assert [placement.index for placement in results["news"]] == [1, 3]
    billing = {**graph, "header": ["تاریخ", "مبلغ بدهکاری"]}
    assert graphics_for_document({**news, "blocks": [billing]}) == []


def test_equation_and_editorial_caption_are_distinct_from_search_metadata() -> None:
    latex = r"\rho = \frac{m}{V}"
    row, _ = decode(json.dumps({"blocks": [{"type": "formula", "latex": latex}]}))
    assert flatten_markdown(row["blocks"]) == f"$$\n{latex}\n$$"
    assert not latex_fragment(r"\input{a}")
    figure = {
        "caption": "مسیر پیاده‌روی بازار",
        "caption_visible": True,
        "description_en": "A marketplace",
    }
    assert printed_caption(figure, "news_web") == "مسیر پیاده‌روی بازار"
    assert not printed_caption(figure, "poster")
    assert not printed_caption({**figure, "caption": "عکس مرجع از بازار"}, "news_web")
