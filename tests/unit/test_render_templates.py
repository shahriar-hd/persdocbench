"""Tests for the Gate-4 page templates and per-image recipes.

Two invariants decide whether a rendered page is usable as benchmark material,
and both are checkable without a layout engine:

* **the scaffolding stays off the page.** A block's ``role`` is the prompt's own
  label ("تیتر اصلی پوستر", "زیرتیتر", ...). It becomes a CSS class; it must never
  appear as visible text, and a table must arrive as a table rather than as ``|``
  prose;
* **every image has a complete recipe.** Provenance (content origin, page render
  origin, acquisition method), geometry, content linkage, augmentation record,
  checksums and the validation verdict are all present, and the acquisition
  method is derived from the condition rather than invented per page.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from persdocbench.content.blocks import page_words as _page_words
from persdocbench.render import recipe as rc
from persdocbench.render import templates as tpl

# --------------------------------------------------------------------------- #
# block -> HTML
# --------------------------------------------------------------------------- #


def _para() -> dict[str, object]:
    return {"type": "paragraph", "role": "متن بدنه", "text": "یک جملهٔ بدنه."}


def _visible_text(html: str) -> str:
    """Page text with every tag and attribute removed, i.e. what a reader sees."""
    return re.sub(r"<[^>]*>", " ", html)


def test_a_role_never_reaches_the_page_as_text() -> None:
    """The label lives in the class attribute and nowhere else."""
    blocks = [
        {"type": "title", "role": "تیتر اصلی پوستر", "text": "پوستر نمونه"},
        {"type": "subtitle", "role": "زیرتیتر", "text": "زیرعنوان"},
        _para(),
    ]
    html, counts = tpl.render_blocks(blocks)
    visible = _visible_text(html)
    assert "تیتر اصلی پوستر" not in visible
    assert "زیرتیتر" not in visible
    assert "متن بدنه" not in visible
    assert "پوستر نمونه" in visible and "زیرعنوان" in visible
    assert "role-" in html  # the label survives as a class, not as prose
    assert counts == {"title": 1, "subtitle": 1, "paragraph": 1}


def test_persian_punctuation_becomes_a_safe_class_token() -> None:
    blocks = [{"type": "dialogue", "role": "حباب‌های گفتگو: ", "items": ["سلام!"]}]
    html, _ = tpl.render_blocks(blocks)
    token = re.search(r'class="([^"]*)"', html)
    assert token is not None
    assert token.group(1).count(":") == 0
    assert "role-حباب-های-گفتگو" in token.group(1)
    assert "bubbles" in token.group(1)


def test_a_table_arrives_as_a_table() -> None:
    blocks = [
        {
            "type": "table",
            "role": "جدول اقلام",
            "header": ["کد", "شرح", "مبلغ"],
            "rows": [["۱", "خدمات", "۱۰۰۰"], ["۲", "حمل", "۲۰۰"]],
        }
    ]
    html, counts = tpl.render_blocks(blocks)
    assert html.count("<table") == 1
    assert html.count("<th>") == 3
    assert html.count("<tr>") == 3  # header row + two data rows
    assert "|" not in html
    assert counts["table"] == 1


def test_a_ragged_table_is_padded_not_dropped() -> None:
    blocks = [
        {"type": "table", "role": "جدول", "header": ["a", "b", "c"], "rows": [["1"]]},
    ]
    html, _ = tpl.render_blocks(blocks)
    assert html.count("<td>") == 3
    assert html.count("<td></td>") == 2


def test_an_empty_table_and_an_empty_paragraph_are_counted_as_skipped() -> None:
    blocks = [
        {"type": "table", "role": "جدول", "header": [], "rows": []},
        {"type": "paragraph", "role": "متن", "text": "   "},
        {"type": "heading", "role": "سرتیتر", "text": "سرتیتر"},
    ]
    skip: list[str] = []
    html, counts = tpl.render_blocks(blocks, skip=skip)
    assert counts == {"heading": 1}
    assert sorted(skip) == ["paragraph", "table"]
    assert "<table" not in html


def test_text_is_escaped() -> None:
    blocks = [{"type": "paragraph", "role": "متن", "text": "a < b & c > d"}]
    html, _ = tpl.render_blocks(blocks)
    assert "&lt;" in html and "&amp;" in html and "&gt;" in html


def test_dialogue_becomes_bubbles_and_not_a_paragraph() -> None:
    blocks = [
        {"type": "dialogue", "role": "حباب‌های گفتگو", "items": ["یک", "دو", "سه"]},
    ]
    html, _ = tpl.render_blocks(blocks)
    assert html.count('class="bubble"') == 3
    assert "<ul" not in html


def test_fields_render_label_and_value() -> None:
    blocks = [
        {
            "type": "field",
            "role": "فیلدهای فرم",
            "fields": [{"label": "نام", "value": "—"}, {"label": "کد ملی", "value": "—"}],
        }
    ]
    html, _ = tpl.render_blocks(blocks)
    assert html.count('class="field"') == 2
    assert "flabel" in html and "fvalue" in html


def test_a_figure_without_a_source_still_occupies_its_slot() -> None:
    blocks = [{"type": "figure", "role": "تصویر", "caption": "نمودار رشد"}]
    html, counts = tpl.render_blocks(blocks)
    assert "figbox" in html
    assert "نمودار رشد" in html
    assert counts["figure"] == 1


def test_a_figure_uses_the_provided_source() -> None:
    blocks = [{"type": "figure", "role": "تصویر", "caption": "نمودار"}]
    html, _ = tpl.render_blocks(blocks, figure_src=lambda b: "assets/fig-1.png")
    assert 'src="assets/fig-1.png"' in html
    assert "figbox" not in html


# --------------------------------------------------------------------------- #
# templates and CSS
# --------------------------------------------------------------------------- #
def test_every_domain_in_the_corpus_has_a_template(repo_root: Path) -> None:
    register = yaml.safe_load(
        (repo_root / "configs/content/register_v1.yaml").read_text(encoding="utf-8")
    )
    domains = sorted(register["domains"])
    assert len(domains) == 16
    for domain in domains:
        assert domain in tpl.DOMAIN_TEMPLATE, domain
        assert tpl.template_for(domain) in tpl.TEMPLATES, domain


def test_the_config_template_matrix_matches_the_code(repo_root: Path) -> None:
    config = yaml.safe_load(
        (repo_root / "configs/content/rendering_v1.yaml").read_text(encoding="utf-8")
    )
    assert config["proposed"]["templates"] == tpl.DOMAIN_TEMPLATE
    assert config["proposed"]["colours"]["rgb_share"] + config["proposed"]["colours"][
        "grayscale_share"
    ] == pytest.approx(1.0)


def test_an_unknown_domain_falls_back_to_a_real_template() -> None:
    name = tpl.template_for("not_a_domain")
    assert name in tpl.TEMPLATES


def test_css_declares_the_page_box_and_the_template() -> None:
    css = tpl.page_css(
        size="A4",
        orientation="portrait",
        margin_cm=1.8,
        font_pt=11.0,
        family="Sahel",
        template="news_columns",
    )
    assert "size: A4 portrait" in css
    assert "margin: 1.8cm" in css
    assert '"Sahel"' in css
    assert "column-count: 3" in css  # from the news template only
    assert "column-count: 3" not in tpl.page_css(template="letter")


def test_the_document_wrapper_is_rtl_persian() -> None:
    html = tpl.document_html("<p>x</p>", css="body{}", title="سند")
    assert html.startswith("<!doctype html>")
    assert "lang='fa'" in html and "dir='rtl'" in html
    assert "<title>سند</title>" in html


# --------------------------------------------------------------------------- #
# recipes
# --------------------------------------------------------------------------- #
def _recipe(**over: object) -> dict:
    base = {
        "unit_id": "academic_paper_0000",
        "condition": "P1a",
        "geometry": {"page": "A4", "orientation": "portrait", "dpi": 200, "columns": 2},
        "typography": {"family": "Vazirmatn", "weight": 400, "pt": 11.0},
        "content_link": {"text_sha256": "a" * 64, "words": 320},
        "augmentation": {"profile": "P1a", "effects": [{"effect": "jpeg"}]},
        "image": {"sha256": "b" * 64, "width": 1654, "height": 2339, "dpi": 200},
        "validation": {"ok": True, "checks": {}},
    }
    base.update(over)
    return rc.build_recipe(**base)  # type: ignore[arg-type]


def test_a_complete_recipe_passes_validation() -> None:
    recipe = _recipe()
    assert rc.validate_recipe(recipe) == []
    assert recipe["provenance"]["content_origin"] == "nvidia_generated"
    assert recipe["provenance"]["capture_method"] == "simulated_scanner"
    assert recipe["provenance"]["augmentation_profile_id"] == "academic_paper_0000:P1a"


def test_the_capture_method_follows_the_condition() -> None:
    assert (
        _recipe(condition="P0")["provenance"]["capture_method"] == "born_digital_render"
    )
    assert _recipe(condition="P1a")["provenance"]["capture_method"] == "simulated_scanner"
    assert _recipe(condition="P1b")["provenance"]["capture_method"] == "simulated_camera"
    assert _recipe(condition="P2")["provenance"]["capture_method"] == "phone_camera"


def test_a_physically_captured_page_is_still_synthetic_content() -> None:
    recipe = _recipe(condition="P2")
    assert recipe["provenance"]["content_origin"] == "nvidia_generated"
    assert recipe["provenance"]["note"] == rc.CAPTURE_NOTE
    assert "never as a real document" in recipe["provenance"]["note"]


def test_an_unknown_provenance_value_is_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="content_origin"):
        rc.build_recipe(unit_id="u", condition="P0", content_origin="photographed")
    with pytest.raises(ValueError, match="capture_method"):
        rc.build_recipe(unit_id="u", condition="P0", capture_method="telepathy")


def test_validation_lists_every_missing_piece() -> None:
    recipe = _recipe()
    for key in ("geometry", "image", "content_link"):
        del recipe[key]
    recipe["provenance"]["capture_method"] = "made_up"
    recipe["validation"] = {}
    problems = rc.validate_recipe(recipe)
    assert any("missing key: geometry" in p for p in problems)
    assert any("missing key: image" in p for p in problems)
    assert any("capture_method" in p for p in problems)
    assert any("validation.ok missing" in p for p in problems)


def test_a_zero_dpi_or_checksum_less_image_is_a_problem() -> None:
    recipe = _recipe()
    recipe["geometry"]["dpi"] = 0
    recipe["image"] = {"width": 0, "height": 10}
    problems = rc.validate_recipe(recipe)
    assert any("geometry dpi" in p for p in problems)
    assert any("sha256" in p for p in problems)
    assert any("dimensions" in p for p in problems)


def test_the_fixed_capture_map_matches_the_config(repo_root: Path) -> None:
    config = yaml.safe_load(
        (repo_root / "configs/content/rendering_v1.yaml").read_text(encoding="utf-8")
    )
    assert config["fixed"]["capture_map"] == rc.DEFAULT_CAPTURE_MAP


def test_an_empty_element_never_occupies_page_space():
    # The corpus can still hold a heading with a role and no text; the template must not
    # emit an empty element, because an empty <h2> is a visible gap on the page.
    blocks = [
        {"type": "heading", "role": "closing"},
        {"type": "subtitle"},
        {"type": "paragraph", "text": "متن"},
    ]
    html, counts = tpl.render_blocks(blocks)
    assert "<h2" not in html and '<p class="subtitle"' not in html
    assert counts == {"paragraph": 1}


# --------------------------------------------------------------------------- #
# every visible field must reach the page
# --------------------------------------------------------------------------- #
FULL_BLOCKS = [
    {"type": "title", "text": "عنوان سند نمونه"},
    {"type": "subtitle", "text": "زیرعنوان توضیحی"},
    {"type": "heading", "level": "3", "text": "بخش نخست", "role": "section"},
    {
        "type": "paragraph",
        "text": "یک پاراگراف کوتاه برای آزمون شمارش واژه ها.",
        "role": "body",
    },
    {
        "type": "table",
        "role": "lab_values",
        "caption": "جدول یک: مقادیر اندازه گیری شده",
        "header": ["پارامتر", "مقدار", "بازه"],
        "rows": [["گلوکز", "11.8", "3.9-6.1"], ["لاکتات", "2.1", "0.5-1.5"]],
    },
    {"type": "figure", "caption": "نمودار روند شاخص ها در سه سال", "role": "chart"},
    {"type": "list", "text": "فهرست اقلام مورد نیاز:", "items": ["قلم", "کاغذ"]},
    {"type": "dialogue", "text": "روایت آغاز صحنه", "items": ["سلام!", "خوبی؟"]},
    {"type": "field", "label": "شماره پرونده", "value": "۱۴۰۲۳۴۵"},
    {"type": "field", "fields": {"مبلغ": "۲۵۰۰۰۰", "تاریخ": "۱۴۰۲/۰۵/۱۲"}},
]


def test_no_visible_field_is_dropped_by_any_template() -> None:
    # The invariant the renderer needs: the words read off the page equal the words the
    # record holds. Three defects were found by asserting exactly this — a table caption
    # that no <table> ever carried (2,027 blocks in the corpus) and a lead sentence dropped
    # from list and dialogue blocks that also had items.
    for domain, template in tpl.DOMAIN_TEMPLATE.items():
        body, _ = tpl.render_blocks(FULL_BLOCKS)
        html = tpl.document_html(
            body, css=tpl.page_css(template=template, family="Sahel"), title="آزمون"
        )
        assert body in html  # a template fragment may style the body, never rewrite it
        words = len(re.sub(r"<[^>]+>", " ", body).split())
        assert words == _page_words(FULL_BLOCKS), f"{domain}/{template}: {words} words"
        for needle in (
            "جدول یک: مقادیر اندازه گیری شده",
            "فهرست اقلام مورد نیاز:",
            "روایت آغاز صحنه",
            "شماره پرونده",
            "نمودار روند شاخص ها در سه سال",
        ):
            assert needle in html, f"{domain}/{template} lost {needle!r}"


def test_a_table_caption_is_part_of_the_page() -> None:
    body, _ = tpl.render_blocks(
        [
            {
                "type": "table",
                "caption": "جدول ۲: خروجی آزمون",
                "header": ["a"],
                "rows": [["1"]],
            }
        ]
    )
    assert "<caption>جدول ۲: خروجی آزمون</caption>" in body


def test_every_template_maps_to_a_declared_layout_family() -> None:
    """The layout census can only be honest if the mapping covers every template."""
    assert set(tpl.TEMPLATE_LAYOUT) == set(tpl.TEMPLATES)
    assert set(tpl.TEMPLATE_LAYOUT.values()) <= set(tpl.LAYOUT_FAMILIES)
    for domain in tpl.DOMAIN_TEMPLATE:
        assert tpl.layout_family(tpl.template_for(domain)) in tpl.LAYOUT_FAMILIES


def test_the_declared_layout_families_are_the_benchmark_ones(repo_root: Path) -> None:
    import yaml

    bench = yaml.safe_load(
        (repo_root / "configs/benchmark/benchmark_v1.yaml").read_text(encoding="utf-8")
    )
    declared = {str(f["id"]) for f in bench["layout_families"]}
    assert set(tpl.LAYOUT_FAMILIES) == declared
