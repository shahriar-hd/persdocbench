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
    assert html.count("<th data-cell=") == 3
    assert html.count("<tr>") == 3  # header row + two data rows
    assert "|" not in html
    assert counts["table"] == 1


def test_a_ragged_table_is_padded_not_dropped() -> None:
    blocks = [
        {"type": "table", "role": "جدول", "header": ["a", "b", "c"], "rows": [["1"]]},
    ]
    html, _ = tpl.render_blocks(blocks)
    assert html.count("<td data-cell=") == 3
    assert html.count('"></td>') == 2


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
    assert "نمودار رشد" not in html
    assert counts["figure"] == 1


def test_a_figure_uses_the_provided_source() -> None:
    blocks = [{"type": "figure", "role": "تصویر", "caption": "نمودار"}]
    html, _ = tpl.render_blocks(blocks, figure_src=lambda b: "assets/fig-1.png")
    assert 'src="assets/fig-1.png"' in html
    assert "figbox" not in html
    assert "نمودار" not in html
    assert blocks[0]["caption"] == "نمودار"


def test_legacy_figure_markup_is_omitted_from_body_and_word_count() -> None:
    text = (
        "متن آغاز. [FIG: آزمایش] جمله بررسی است. کپشن: دقت را ۰.۷۲ نشان می‌دهد. متن بعد."
    )
    blocks = [{"type": "paragraph", "text": text}]
    body, _ = tpl.render_blocks(blocks)
    assert _visible_text(body).strip() == "متن آغاز. جمله بررسی است. متن بعد."
    assert _page_words(blocks, include_figure_captions=False) == 7
    assert blocks[0]["text"] == text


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
    # The body must retain the visible words, including table captions and list leads.
    for domain, template in tpl.DOMAIN_TEMPLATE.items():
        body, _ = tpl.render_blocks(FULL_BLOCKS, template=template)
        html = tpl.document_html(
            body, css=tpl.page_css(template=template, family="Sahel"), title="آزمون"
        )
        assert body in html  # a template fragment may style the body, never rewrite it
        words = len(re.sub(r"<[^>]+>", " ", body).split())
        assert words == _page_words(FULL_BLOCKS, include_figure_captions=False), (
            f"{domain}/{template}: {words} words"
        )
        for needle in (
            "جدول یک: مقادیر اندازه گیری شده",
            "فهرست اقلام مورد نیاز:",
            "روایت آغاز صحنه",
            "شماره پرونده",
        ):
            assert needle in html, f"{domain}/{template} lost {needle!r}"
        assert "نمودار روند شاخص ها در سه سال" not in body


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


# --------------------------------------------------------------------------- #
# page geometry (A2)
# --------------------------------------------------------------------------- #


def test_page_setup_translates_the_matrix_key_to_css() -> None:
    assert tpl.page_setup("A5_portrait") == ("A5", "portrait")
    assert tpl.page_setup("A4_landscape") == ("A4", "landscape")
    assert tpl.page_setup("A3") == ("A3", "portrait")


def test_a_matrix_page_key_never_reaches_the_css_verbatim() -> None:
    """The A2 defect: `size: A3_portrait portrait` is invalid, so WeasyPrint kept A4."""
    for page in ("A3_portrait", "A5_portrait", "A4_landscape", "A6_portrait"):
        css = tpl.page_css(size=page)
        assert f"size: {page} " not in css
        assert f"size: {tpl.page_setup(page)[0]} {tpl.page_setup(page)[1]}" in css


def test_page_dimensions_follow_the_orientation() -> None:
    w, h = tpl.page_dimensions_pt("A4_portrait")
    assert (w, h) == tpl.PAGE_SIZES_PT["A4"]
    lw, lh = tpl.page_dimensions_pt("A4_landscape")
    assert (lw, lh) == (h, w)
    a3 = tpl.page_dimensions_pt("A3_portrait")
    assert a3[0] > w and a3[1] > h
    a5 = tpl.page_dimensions_pt("A5_portrait")
    assert a5[0] < w and a5[1] < h


def test_an_unknown_page_key_falls_back_to_a4_rather_than_crashing() -> None:
    assert tpl.page_dimensions_pt("B5_quarto") == tpl.PAGE_SIZES_PT["A4"]


# --------------------------------------------------------------------------- #
# per-block ids (the Gate-5 prerequisite)
# --------------------------------------------------------------------------- #


def test_block_ids_are_opt_in() -> None:
    html, _ = tpl.render_blocks(blocks=[_para()])
    assert " id=" not in html


def test_block_ids_are_emitted_in_document_order() -> None:
    blocks = [
        {"type": "heading", "role": "تیتر", "text": "یک"},
        {"type": "paragraph", "role": "متن بدنه", "text": "دو"},
        {"type": "paragraph", "role": "متن بدنه", "text": "سه"},
    ]
    html, counts = tpl.render_blocks(blocks=blocks, block_ids=True)
    ids = re.findall(r"id=\"(b\d+)\"", html)
    assert ids == ["b0", "b1", "b2"]
    assert counts["block_ids"] == 3


def test_a_block_id_does_not_add_a_wrapper_element() -> None:
    """The id goes on the existing tag, so the layout tree Gate 5 records is unchanged."""
    plain, _ = tpl.render_blocks(blocks=[_para()])
    tagged, _ = tpl.render_blocks(blocks=[_para()], block_ids=True)
    assert plain.replace(' id="b0"', "") == tagged.replace(' id="b0"', "")


def test_a_block_id_survives_a_persian_attribute_value() -> None:
    """The id is injected after the tag name, so a Persian class cannot break it."""
    body, _ = tpl.render_blocks(
        blocks=[{"type": "paragraph", "role": "متن بدنه", "text": "متن"}], block_ids=True
    )
    assert re.search(r"<p id=\"b0\" class=\"[^\"]+\">", body)


def test_the_table_and_figure_slots_are_identifiable() -> None:
    blocks = [
        {
            "type": "table",
            "role": "جدول",
            "header": ["الف", "ب"],
            "rows": [["۱", "۲"]],
        },
    ]
    html, _ = tpl.render_blocks(blocks=blocks, block_ids=True)
    assert 'id="b0"' in html
    assert "<table" in html


# --------------------------------------------------------------------------- #
# the style axis reaching the CSS
# --------------------------------------------------------------------------- #


def test_two_columns_are_declared_on_the_element_that_wraps_the_page() -> None:
    css = tpl.page_css(template="letter", style={"columns": 2})
    assert "column-count: 2" in css
    assert ".doc-body" not in css, "dead CSS: nothing in the markup carries that class"


def test_a_single_column_page_emits_no_column_rule() -> None:
    assert "column-count" not in tpl.page_css(template="letter", style={"columns": 1})


def test_the_drawn_style_reaches_weight_italic_and_colour() -> None:
    css = tpl.page_css(
        style={"font_weight": 600, "font_style": "italic", "colour": "#12243a"}
    )
    assert "font-weight: 600" in css
    assert "font-style: italic" in css
    assert "#12243a" in css


def test_the_page_border_css_is_appended_when_the_style_carries_one() -> None:
    css = tpl.page_css(style={"border_css": "body { border: 0.6pt solid #111111; }"})
    assert "border: 0.6pt solid #111111" in css
    assert "body { border:" not in tpl.page_css(template="letter")


# --------------------------------------------------------------------------- #
# the figure height bound (weasyprint asserts on an unplaceable figure)
# --------------------------------------------------------------------------- #


def test_the_content_height_moves_with_the_sheet_and_the_margin() -> None:
    a4 = tpl.content_height_pt("A4_portrait", 1.8)
    a3 = tpl.content_height_pt("A3_portrait", 1.8)
    a5 = tpl.content_height_pt("A5_portrait", 1.8)
    assert a3 > a4 > a5
    assert tpl.content_height_pt("A4_portrait", 2.2) < a4
    # landscape turns the sheet over, so its content height is the short side
    land = tpl.content_height_pt("A4_landscape", 1.8)
    short_side = tpl.PAGE_SIZES_PT["A4"][0]
    assert land == pytest.approx(short_side - 2 * 1.8 / 2.54 * 72.0)
    assert land < a4


def test_the_figure_bound_stays_under_half_the_content_height() -> None:
    """Measured 2026-11-25: above ~0.43 of the content height weasyprint aborts the page."""
    for page in ("A4_portrait", "A4_landscape", "A3_portrait", "A5_portrait"):
        cap = tpl.figure_max_height_pt(page, 1.8)
        assert cap < 0.5 * tpl.content_height_pt(page, 1.8)
        assert cap == round(
            tpl.FIGURE_MAX_CONTENT_SHARE * tpl.content_height_pt(page, 1.8), 1
        )


def test_every_page_css_carries_the_figure_bound() -> None:
    css = tpl.page_css(size="A4_landscape", margin_cm=1.8, style={"columns": 2})
    expected = tpl.figure_max_height_pt("A4_landscape", 1.8)
    assert f".figure img, .signature-img img {{ max-height: {expected}pt; }}" in css


def test_inline_figures_are_bounded_in_both_dimensions() -> None:
    css = tpl.page_css(size="A4_portrait")
    assert ".figure img { width: auto; height: auto; }" in css
    assert "width: var(--figure-width); max-width: 100%;" in css
    assert ".figure img, .signature-img img { max-height:" in css


def test_display_portfolios_vary_structures_without_changing_the_palette() -> None:
    for template in (tpl.designs.POSTER, tpl.designs.WEBSITE):
        portfolio = [tpl.designs.choose_design(template, variant=variant, palette=1, width=510, height=650)
                     for variant in range(tpl.designs.DISPLAY_LAYOUT_COUNT)]
        assert len({item["layout_id"] for item in portfolio}) == 54
        assert len({(item["layout"], item["classes"], item["hero-pad"], item["grid-count"]) for item in portfolio}) == 54
        assert {item["theme"] for item in portfolio} == {"jade"}


def test_invoice_stamp_uses_shop_holder_labels() -> None:
    blocks = [{"type": "list", "role": "signatures", "items": ["امضای خریدار", "مهر و امضای فروشگاه"]}]
    holder = tpl.designs.invoice_stamp_holder(blocks)
    assert holder == 1
    html, _ = tpl.render_blocks(blocks, template=tpl.designs.INVOICE,
                                design={"stamp_src": "stamp.png", "stamp_holder": holder})
    assert 'امضای خریدار</li><li>مهر و امضای فروشگاه<img id="decor-stamp"' in html


# --------------------------------------------------------------------------- #
# signature furniture
# --------------------------------------------------------------------------- #


def test_a_signature_is_an_image_and_never_page_text() -> None:
    html = tpl.signature_html("assets/u1/signature.png", width_pct=22.0)
    assert "<img" in html
    assert "assets/u1/signature.png" in html
    assert "width:22.0%" in html
    assert 'alt=""' in html


def test_a_signature_carries_no_gt_role_class() -> None:
    """A signature is furniture: it must not be mistaken for a block the annotator marks."""
    html = tpl.signature_html("assets/u1/signature.png")
    for role in tpl.ROLE_CLASS.values():
        assert f'class="{role}"' not in html


# --------------------------------------------------------------------------- #
# D69/A4: poster and manga are text samples, not impersonated page furniture
# --------------------------------------------------------------------------- #
def test_posters_use_the_display_layout_and_historical_comic_recipes_resolve() -> None:
    assert tpl.template_for("poster") == "poster_display"
    assert tpl.layout_family("poster_display") == "poster_layout"
    assert tpl.template_for("manga") == "text_sample"


def test_the_comic_panel_template_is_unreachable() -> None:
    assert "manga_panels" not in tpl.DOMAIN_TEMPLATE.values()


def test_no_layout_family_is_projected_for_the_withdrawn_templates() -> None:
    """The family census must read 0 for poster_layout/manga_page once nothing maps to
    them; the Gate-2 family names stay declared so an old recipe still resolves."""
    assert tpl.layout_family("text_sample") != "poster_layout"
    assert tpl.layout_family("text_sample") != "manga_page"
    assert "poster_layout" in tpl.LAYOUT_FAMILIES
    assert "manga_page" in tpl.LAYOUT_FAMILIES


def test_the_text_sample_css_has_no_display_furniture() -> None:
    css = tpl.TEMPLATES["text_sample"]
    for furniture in (".panel", ".cta", ".frame", ".sfx", "rotate(", "flex"):
        assert furniture not in css, furniture
    # A rounded bubble is comic furniture; the reset may appear, a positive radius may not.
    assert "border-radius: 0" in css
    assert not re.search(r"border-radius:\s*(?!0\b)[\w.]+", css)


#: The only two templates allowed to inject generated characters, and why: a clause
#: number and a step number are *structural* and are in the layout tree, so the per-block
#: ground truth (D64) carries them too. Any other template adding ``content`` would put
#: a character on the page that no block produced.
_COUNTER_TEMPLATES = {"contract_clauses", "manual_steps"}


def test_only_the_declared_counters_inject_characters_into_a_page() -> None:
    for name, css in tpl.TEMPLATES.items():
        # `justify-content:` is not a `content` declaration; match the property boundary.
        injected = bool(re.search(r"(?<![\w-])content\s*:", css))
        if name in _COUNTER_TEMPLATES:
            assert "content: counter(" in css, name
            assert "counter-increment" in css, name  # the number it prints is bound
        else:
            assert not injected, f"{name} injects generated text with no block behind it"


def test_the_text_sample_template_injects_nothing() -> None:
    """Poster and manga text samples must carry exactly their block characters: no
    counter, no bullet, no em dash added by the stylesheet."""
    assert not re.search(r"(?<![\w-])content\s*:", tpl.TEMPLATES["text_sample"])


def test_a_text_sample_page_carries_its_blocks_and_no_role_text() -> None:
    blocks = [
        {"type": "title", "role": "تیتر پوستر", "text": "پوستر نمونه"},
        {"type": "dialogue", "role": "دیالوگ", "text": "سلام."},
    ]
    body, counts = tpl.render_blocks(blocks)
    page = _visible_text(body)
    assert "پوستر نمونه" in page
    assert "سلام." in page
    assert "تیتر پوستر" not in page
    assert "دیالوگ" not in page
    assert counts["title"] == 1 and counts["dialogue"] == 1


def test_a_text_sample_figure_slot_collapses_rather_than_faking_a_frame() -> None:
    """With no sourced image the slot is an empty box; the template's CSS gives it no
    height and no border, so no invented frame reaches the page."""
    body, counts = tpl.render_blocks(
        [{"type": "figure", "role": "تصویر", "caption": "زیرنویس"}]
    )
    assert 'class="figbox"' in body
    assert "زیرنویس" not in body
    assert counts["figure"] == 1
    assert "height: 0" in tpl.TEMPLATES["text_sample"]


def test_the_register_reserves_comics_for_manual_sourcing(repo_root: Path) -> None:
    register = yaml.safe_load(
        (repo_root / "configs/content/register_v1.yaml").read_text(encoding="utf-8")
    )
    assert {
        d for d, spec in register["domains"].items() if spec.get("manual_source")
    } == {"manga"}
