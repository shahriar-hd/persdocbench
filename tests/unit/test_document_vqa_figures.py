from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from persdocbench.content.blocks import decode, flatten_markdown
from persdocbench.content.figures import printed_caption
from persdocbench.content.formulas import latex_fragment
from persdocbench.content.questions import draft_questions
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
    record = {"domain": "technical_manual", "blocks": [{"type": "list", "role": "procedure_steps", "items": steps}]}
    assert for_document(record) is None
    record["blocks"].append({"type": "figure", "figure_kind": "flowchart", "items": steps})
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


def test_newspaper_places_multiple_figures_in_block_order_and_invoice_has_no_chart() -> None:
    graph = {"type": "figure", "figure_kind": "line", "header": ["زمان", "شمار"],
             "rows": [["صبح", "۳"], ["ظهر", "۵"]]}
    diagram = {"type": "figure", "figure_kind": "diagram", "diagram": {
        "layout": "branch", "nodes": [{"id": "first", "label": "ورودی"}, {"id": "last", "label": "خروجی"}],
        "edges": [{"from": "first", "to": "last", "label": "مسیر"}],
    }}
    blocks = [{"type": "paragraph", "text": "وضعیت پایانه"}, graph,
              {"type": "paragraph", "text": "مسیر تازه"}, diagram]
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
    figure = {"caption": "مسیر پیاده‌روی بازار", "caption_visible": True, "description_en": "A marketplace"}
    assert printed_caption(figure, "news_web") == "مسیر پیاده‌روی بازار"
    assert not printed_caption(figure, "poster")
    assert not printed_caption({**figure, "caption": "عکس مرجع از بازار"}, "news_web")
