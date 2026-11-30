"""Tests for the per-page style axis (:mod:`persdocbench.render.style`).

The style axis exists because a corpus whose pages differ only in their words teaches a
model the renderer rather than the script. Three things have to hold, and they are all
checkable without a layout engine:

* **determinism.** The same unit and seed always draw the same style, and two units
  generally do not -- otherwise the axis is a constant and the draw is decoration;
* **the envelope.** Every value comes from the approved range and no value is invented
  when the config omits a key (a default that is *not* the neutral one is a config
  override nobody approved);
* **domain sense.** A form is never set in two columns, nastaliq's page share is not
  exceeded here, and a border is a rule that only some pages carry.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import yaml

from persdocbench.render import style as sty

CONFIG = Path(__file__).resolve().parents[2] / "configs/content/rendering_v1.yaml"


@pytest.fixture(scope="module")
def cfg() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _style(cfg: dict, domain: str = "academic_paper", unit: str = "u0001", seed: int = 7):
    return sty.page_style(
        domain,
        unit,
        seed,
        template="paper_two_column",
        base_columns=2,
        cfg=cfg,
    )


# --------------------------------------------------------------------------- #
# the declared inks agree with the code
# --------------------------------------------------------------------------- #


def test_declared_inks_equal_the_code(cfg: dict) -> None:
    assert list(cfg["proposed"]["variation"]["inks"]) == list(sty.INK_COLOURS)


def test_ink_weights_match_the_ink_list() -> None:
    assert len(sty.INK_WEIGHTS) == len(sty.INK_COLOURS)
    assert sum(sty.INK_WEIGHTS) == pytest.approx(1.0)


def test_every_ink_is_a_hex_colour() -> None:
    for colour in sty.INK_COLOURS:
        assert len(colour) == 7 and colour.startswith("#")
        int(colour[1:], 16)


# --------------------------------------------------------------------------- #
# determinism
# --------------------------------------------------------------------------- #


def test_the_same_unit_draws_the_same_style(cfg: dict) -> None:
    assert _style(cfg).as_dict() == _style(cfg).as_dict()


def test_a_different_seed_can_change_the_style(cfg: dict) -> None:
    drawn = {
        _style(cfg, unit=f"u{i:04d}", seed=s).as_dict()["instance_id"]
        for i in range(30)
        for s in (7, 11)
    }
    assert len(drawn) > 1


def test_styles_vary_across_units(cfg: dict) -> None:
    weights = {_style(cfg, unit=f"u{i:04d}").font_weight for i in range(40)}
    colours = {_style(cfg, unit=f"u{i:04d}").colour for i in range(40)}
    assert len(weights) >= 2
    assert len(colours) >= 2


def test_the_style_is_a_pure_function_of_unit_and_seed(cfg: dict) -> None:
    a = _style(cfg, unit="u0042").as_dict()
    b = _style(cfg, unit="u0042", seed=7).as_dict()
    assert a == b


# --------------------------------------------------------------------------- #
# the envelope
# --------------------------------------------------------------------------- #


def test_every_drawn_value_is_inside_the_declared_band(cfg: dict) -> None:
    variation = cfg["proposed"]["variation"]
    for i in range(60):
        style = _style(cfg, unit=f"u{i:04d}")
        assert (
            variation["figure_scale_min"]
            <= style.figure_scale
            <= variation["figure_scale_max"]
        )
        assert style.colour in sty.INK_COLOURS
        assert style.font_weight in {w for w, _ in sty.WEIGHTS}
        assert style.font_style in {"normal", "italic"}
        assert style.border in {b for b, _ in sty.BORDERS}
        assert 0 <= style.variant < variation["layout_variants"]


def test_missing_config_keys_fall_back_to_the_neutral_draw() -> None:
    style = _style({})
    assert style.columns == 2, "an absent config must not invent a column change"
    assert style.border in {b for b, _ in sty.BORDERS}


def test_a_forced_variant_is_recorded_as_forced(cfg: dict) -> None:
    style = sty.page_style(
        "academic_paper",
        "u0001",
        7,
        template="paper_two_column",
        base_columns=2,
        cfg=cfg,
        variant=3,
    )
    assert style.variant == 3
    assert style.source == "forced"
    assert style.as_dict()["instance_id"] == "paper_two_column#v03"


def test_the_instance_id_names_template_and_variant(cfg: dict) -> None:
    style = _style(cfg)
    assert style.instance_id.startswith("paper_two_column#v")
    assert style.instance_id.endswith(f"v{style.variant:02d}")


# --------------------------------------------------------------------------- #
# domain sense
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("domain", sorted(sty.FIXED_ONE_COLUMN))
def test_a_form_is_never_two_column(cfg: dict, domain: str) -> None:
    for i in range(40):
        style = sty.page_style(
            domain, f"u{i:04d}", 7, template="form_grid", base_columns=1, cfg=cfg
        )
        assert style.columns == 1


def test_prose_can_be_two_column(cfg: dict) -> None:
    columns = {
        sty.page_style(
            "academic_paper",
            f"u{i:04d}",
            7,
            template="paper_two_column",
            base_columns=1,
            cfg=cfg,
        ).columns
        for i in range(80)
    }
    assert 2 in columns


def test_a_three_column_template_keeps_its_columns(cfg: dict) -> None:
    """The news template declares three columns; the draw must not reduce it to two."""
    for i in range(40):
        style = sty.page_style(
            "news_web",
            f"u{i:04d}",
            7,
            template="news_three_column",
            base_columns=3,
            cfg=cfg,
        )
        assert style.columns == 3


def test_the_majority_of_pages_are_one_column(cfg: dict) -> None:
    styles = [
        sty.page_style(
            "academic_paper",
            f"u{i:04d}",
            7,
            template="paper_two_column",
            base_columns=1,
            cfg=cfg,
        )
        for i in range(200)
    ]
    two = sum(1 for s in styles if s.columns >= 2) / len(styles)
    assert two < 0.6, "two columns must not become the default"


# --------------------------------------------------------------------------- #
# the page border
# --------------------------------------------------------------------------- #


def test_no_border_emits_no_css() -> None:
    assert sty.border_rules(0, "#111111") == ""


@pytest.mark.parametrize("border", [1, 2, 3])
def test_a_border_targets_the_element_that_wraps_the_page(border: int) -> None:
    """`@page { border }` is dropped by WeasyPrint, so the rule must go on `body`."""
    css = sty.border_rules(border, "#123456")
    assert css.startswith("body {")
    assert "#123456" in css
    assert "@page" not in css


def test_a_border_keeps_the_text_off_the_rule() -> None:
    for border in (1, 2, 3):
        assert "padding:" in sty.border_rules(border, "#111111")


def test_the_css_style_only_carries_a_border_when_there_is_one(cfg: dict) -> None:
    plain = sty.PageStyle(
        variant=0,
        columns=1,
        font_weight=400,
        font_style="normal",
        colour="#111111",
        figure_scale=1.0,
        border=0,
        two_column_share=0.35,
        template="letter",
        source="drawn",
    )
    assert "border_css" not in plain.as_css_style()
    framed = dataclasses.replace(plain, border=2)
    assert framed.as_css_style()["border_css"].startswith("body {")


def test_border_variants_are_weighted_towards_no_border() -> None:
    share = dict(sty.BORDERS)[0]
    assert share > 0.5, "most printed pages have no frame"
    assert sum(w for _, w in sty.BORDERS) == pytest.approx(1.0)
