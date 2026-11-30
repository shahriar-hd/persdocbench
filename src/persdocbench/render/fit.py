"""The one-page fit ladder (D45) and the page-size promotion map.

This module is policy, not rendering: it decides the *order* in which a page is retried
until it occupies exactly one sheet, and it is imported by both the renderer and
``scripts/validate_rendering_config.py`` so the ladder the code walks can be compared with
the ladder the config declares. That comparison is the point -- the A2 defect existed
because a value the script used and a value the config declared were never checked against
each other, and nothing read the page the PDF actually had.

The ladder is ordered from the roomiest page to the tightest. Type is tightened before
figures are, because a figure can be shrunk without changing what the page says, while the
type is what the page says. If even the tightest rung spills onto a second sheet, the page
is promoted one step larger and the ladder is walked again with a slightly smaller figure
scale; after ``MAX_SIZE_PROMOTIONS`` promotions the page is rendered as it is and the spill
is recorded, because an unbounded loop would make a single unit able to stall a run.

Pure standard library: no WeasyPrint, no Pillow, no numpy -- so CI can import it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: ``(font_pt, margin_cm, figure_scale)`` per rung, roomiest first.
FIT_LADDER: tuple[tuple[float, float, float], ...] = (
    (11.0, 1.8, 1.00),
    (10.5, 1.6, 1.00),
    (10.0, 1.5, 1.00),
    (9.5, 1.4, 0.95),
    (9.0, 1.3, 0.90),
    (8.5, 1.2, 0.85),
)

#: One-step enlargement, keyed by the nominal page key in ``fixed.page_sizes``. A3 is the
#: ceiling: beyond it the page stops being a document and becomes a poster.
PAGE_PROMOTION: dict[str, str] = {
    "A6_portrait": "A5_portrait",
    "A6_landscape": "A5_landscape",
    "A5_portrait": "A4_portrait",
    "A5_landscape": "A4_landscape",
    "A4_portrait": "A3_portrait",
    "A4_landscape": "A3_landscape",
    "A3_portrait": "A3_portrait",
    "A3_landscape": "A3_landscape",
}

#: How many times a page may be enlarged before the spill is simply recorded.
MAX_SIZE_PROMOTIONS = 2

#: Floor on the figure scale: below this a figure stops being legible and its caption, not
#: its pixels, is the only thing the page still carries.
MIN_FIGURE_SCALE = 0.60


def fit_plan(
    size: str, *, promotion: Mapping[str, str] | None = None
) -> list[tuple[str, float, float, float]]:
    """Ordered ``(size, font_pt, margin_cm, figure_scale)`` rungs for one page."""
    promotion = PAGE_PROMOTION if promotion is None else promotion
    plan: list[tuple[str, float, float, float]] = []
    current = size
    reduction = 0.0
    for _ in range(MAX_SIZE_PROMOTIONS + 1):
        for font_pt, margin_cm, figure_scale in FIT_LADDER:
            plan.append(
                (
                    current,
                    font_pt,
                    margin_cm,
                    max(MIN_FIGURE_SCALE, figure_scale - reduction),
                )
            )
        promoted = promotion.get(current, current)
        if promoted == current:
            break
        current = promoted
        reduction += 0.05
    return plan


def geometry_meta(
    nominal: str,
    plan_len: int,
    attempts: int,
    reached: tuple[str, float, float, float],
    *,
    spilled: int = 0,
) -> dict[str, Any]:
    """The geometry record for one rendered page.

    ``page`` is the size the page *ended* at and ``page_nominal`` the size it started at,
    so ``size_promoted`` is a measurement rather than a claim.
    """
    size, font_pt, margin_cm, figure_scale = reached
    return {
        "page_nominal": nominal,
        "page": size,
        "fit_font_pt": font_pt,
        "fit_margin_cm": margin_cm,
        "figure_scale": round(float(figure_scale), 4),
        "fit_attempts": attempts,
        "fit_plan_rungs": plan_len,
        "size_promoted": size != nominal,
        "spilled_pages": spilled,
    }
