"""Tests for the one-page fit ladder and the page-size promotion map (A2/D45).

The defect these tests exist because of was not a wrong number: the renderer asked for
an A3 page, WeasyPrint silently produced an A4 page, and every recipe recorded the A3
page it had asked for. The fix has two halves, and each half is checked here:

* the ladder and the promotion map are **code** (:mod:`persdocbench.render.fit`), so the
  config's declaration can be compared against the values the renderer actually walks --
  a comparison the validator and :func:`test_declared_ladder_equals_code` both make;
* the ladder is **well ordered**: it only ever tightens type, never enlarges a figure as
  the page gets cramped, never leaves the declared page matrix, and cannot loop.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest
import yaml

from persdocbench.render import fit

CONFIG = Path(__file__).resolve().parents[2] / "configs/content/rendering_v1.yaml"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# the ladder
# --------------------------------------------------------------------------- #


def test_ladder_is_ordered_and_bounded() -> None:
    fonts = [rung[0] for rung in fit.FIT_LADDER]
    margins = [rung[1] for rung in fit.FIT_LADDER]
    assert fonts == sorted(fonts, reverse=True)
    assert margins == sorted(margins, reverse=True)
    assert len(set(fonts)) == len(fonts), (
        "a repeated font size is a rung that does nothing"
    )


def test_ladder_stays_inside_the_fixed_envelope() -> None:
    fixed = _config()["fixed"]
    fmin, fmax = fixed["font_pt"]["min"], fixed["font_pt"]["max"]
    mmin, mmax = fixed["margins_cm"]["min"], fixed["margins_cm"]["max"]
    for font_pt, margin_cm, _ in fit.FIT_LADDER:
        assert fmin <= font_pt <= fmax
        assert mmin <= margin_cm <= mmax


def test_declared_ladder_equals_code() -> None:
    declared = [
        tuple(float(v) for v in rung) for rung in _config()["fixed"]["fit_ladder"]
    ]
    assert declared == [tuple(rung) for rung in fit.FIT_LADDER]


def test_every_rung_keeps_the_figure_legible() -> None:
    assert all(rung[2] >= fit.MIN_FIGURE_SCALE for rung in fit.FIT_LADDER)
    assert fit.FIT_LADDER[-1][2] <= fit.FIT_LADDER[0][2]


# --------------------------------------------------------------------------- #
# the plan a page is rendered from
# --------------------------------------------------------------------------- #


def test_plan_is_a_contiguous_sequence_of_rungs() -> None:
    plan = fit.fit_plan("A5_portrait")
    for nominal, font_pt, margin_cm, scale in plan:
        assert nominal in fit.PAGE_PROMOTION
        assert font_pt > 0 and margin_cm > 0 and scale > 0


def test_plan_enlarges_the_page_before_it_gives_up() -> None:
    plan = fit.fit_plan("A5_portrait")
    sizes = [size for size, *_ in plan]
    assert sizes[: len(fit.FIT_LADDER)] == ["A5_portrait"] * len(fit.FIT_LADDER)
    assert sizes[len(fit.FIT_LADDER) :][0] == "A4_portrait"
    assert sizes[-1] == "A3_portrait", "promotion must stop at the largest declared size"


def test_plan_stops_at_the_largest_page() -> None:
    plan = fit.fit_plan("A3_portrait")
    assert {size for size, *_ in plan} == {"A3_portrait"}


def test_plan_never_enlarges_the_figure_as_it_tightens() -> None:
    """Inside one sheet the figure only shrinks; a bigger sheet may give it room back.

    A promotion jumps the figure scale back up (0.85 -> 0.95 in the plan): the page now
    has a larger canvas, so the ladder restarts there. What must never happen is a figure
    growing while the *same* sheet is tightened, or falling below the legibility floor.
    """
    for size in fit.PAGE_PROMOTION:
        plan = fit.fit_plan(size)
        for sheet in {entry[0] for entry in plan}:
            scales = [scale for name, _, _, scale in plan if name == sheet]
            assert scales == sorted(scales, reverse=True)
            assert min(scales) >= fit.MIN_FIGURE_SCALE


def test_plan_length_is_bounded() -> None:
    """A page must not be able to stall a run by retrying forever."""
    for size in fit.PAGE_PROMOTION:
        assert len(fit.fit_plan(size)) <= len(fit.FIT_LADDER) * (
            fit.MAX_SIZE_PROMOTIONS + 1
        )


def test_every_declared_page_size_can_be_promoted() -> None:
    shares = _config()["fixed"]["page_sizes"]
    assert set(shares) <= set(fit.PAGE_PROMOTION)


def test_promotion_terminates_at_a3() -> None:
    for size in fit.PAGE_PROMOTION:
        seen = [size]
        current = size
        for _ in range(len(fit.PAGE_PROMOTION) + 1):
            current = fit.PAGE_PROMOTION[current]
            seen.append(current)
        assert seen[-1] == seen[-2] == fit.PAGE_PROMOTION[seen[-2]]
        assert current.startswith("A3_")


def test_promotion_uses_two_sheets_of_the_same_aspect() -> None:
    """Portrait promotes to portrait: a page that changes aspect is a different document."""
    for small, large in fit.PAGE_PROMOTION.items():
        assert small.split("_")[1] == large.split("_")[1]


# --------------------------------------------------------------------------- #
# the geometry record
# --------------------------------------------------------------------------- #


def test_geometry_meta_records_a_promotion_as_a_measurement() -> None:
    meta = fit.geometry_meta("A5_portrait", 18, 7, ("A4_portrait", 10.0, 1.5, 0.95))
    assert meta["page_nominal"] == "A5_portrait"
    assert meta["page"] == "A4_portrait"
    assert meta["size_promoted"] is True
    assert meta["fit_attempts"] == 7
    assert meta["figure_scale"] == 0.95
    assert meta["spilled_pages"] == 0


def test_geometry_meta_records_an_unpromoted_page() -> None:
    meta = fit.geometry_meta("A4_portrait", 6, 1, ("A4_portrait", *fit.FIT_LADDER[0]))
    assert meta["size_promoted"] is False
    assert meta["page"] == meta["page_nominal"]


@pytest.mark.parametrize("size", sorted(fit.PAGE_PROMOTION))
def test_first_rung_of_every_page_is_the_roomiest_rung(size: str) -> None:
    first = fit.fit_plan(size)[0]
    assert first == (size, *fit.FIT_LADDER[0])


def test_no_two_adjacent_rungs_are_identical() -> None:
    for size in fit.PAGE_PROMOTION:
        plan = fit.fit_plan(size)
        for a, b in itertools.pairwise(plan):
            assert a != b, "an identical consecutive rung can only cost time"
