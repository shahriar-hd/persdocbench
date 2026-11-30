"""Per-page typographic and layout variation — the axis that makes pages differ.

A benchmark renderer that sets every page of a domain in one family at one size in
one column produces a corpus whose pages are near-identical apart from their words.
That is both unrealistic (real Persian documents vary wildly in weight, colour,
justification and column count) and dangerous (a model can key on the rendering,
not on the text). This module draws a *page style* per unit, deterministically:

* **weight** (regular / medium / bold) and occasionally italic,
* **ink colour** from a small set of plausible inks (near-black, dark navy,
  sepia, dark green) — never a colour that would not be printed on paper,
* **columns**: one or two for prose domains, three is reserved for the news
  template, which already declares it,
* **figure scale**: a bounded multiplier on the figure area, so a page with a big
  block is not always a page with a big figure,
* **layout instance**: ``<template>#v<NN>`` — the unit of Gate-5's split
  disjointness. Two pages of the same instance share template *and* style variant,
  so a split can hold whole instances and the rule "no template in two splits"
  becomes checkable per instance instead of being unsatisfiable per template (D62).

Everything is a pure function of ``(unit_id, seed)`` and the approved envelope:
the numbers it returns are checked against ``rendering_v1.yaml`` by the tests, and a
renderer that cannot honour a choice falls back to the neutral value rather than
inventing one.
"""

from __future__ import annotations

import zlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

#: Ink colours an office printer or a print shop actually uses, in the order the
#: rendering config declares them (the validator asserts the two lists agree, so a colour
#: added to one and not the other fails rather than silently never being drawn).
INK_COLOURS: tuple[str, ...] = (
    "#111111",
    "#1a1a1a",
    "#12243a",
    "#2b2018",
    "#1c2e1c",
)

#: How often each ink is used: most pages are plain black.
INK_WEIGHTS: tuple[float, ...] = (0.40, 0.20, 0.16, 0.14, 0.10)

#: Body weights, weighted towards regular: most documents are not bold.
WEIGHTS: tuple[tuple[int, float], ...] = ((400, 0.70), (500, 0.20), (700, 0.10))

#: Domains whose pages are prose and may therefore be set in two columns.
PROSE_DOMAINS: frozenset[str] = frozenset(
    {
        "academic_paper",
        "news_web",
        "magazine_article",
        "book_literary",
        "technical_manual",
        "educational",
        "website",
    }
)

#: Domains that are always one column, whatever the draw says (a form is a grid).
FIXED_ONE_COLUMN: frozenset[str] = frozenset(
    {
        "financial_invoice",
        "form_government",
        "medical_record",
        "banking_insurance",
        "administrative_letter",
        "court_judgment",
        "legal_contract",
    }
)


@dataclass(frozen=True)
class PageStyle:
    """One page's typographic variation, plus its layout instance."""

    variant: int
    columns: int
    font_weight: int
    font_style: str
    colour: str
    figure_scale: float
    border: int
    two_column_share: float
    template: str
    source: str

    @property
    def instance_id(self) -> str:
        """Stable identifier of the (template, variant) cell."""
        return f"{self.template}#v{self.variant:02d}"

    def as_css_style(self) -> dict[str, Any]:
        """The subset :func:`persdocbench.render.templates.page_css` understands."""
        style: dict[str, Any] = {
            "font_weight": self.font_weight,
            "font_style": self.font_style,
            "colour": self.colour,
            "columns": self.columns,
        }
        border_css = border_rules(self.border, self.colour)
        if border_css:
            style["border_css"] = border_css
        return style

    def as_dict(self) -> dict[str, Any]:
        return asdict(self) | {"instance_id": self.instance_id}


#: Page-border variants a printed document actually carries: none, a single rule
#: inset from the trim, a heavier "frame" rule, and a double rule.
BORDERS: tuple[tuple[int, float], ...] = ((0, 0.78), (1, 0.12), (2, 0.07), (3, 0.03))


def border_rules(border: int, colour: str) -> str:
    """CSS for a printed page frame, or an empty string when there is none.

    The rule is drawn on ``body``, which is the element that actually wraps the page:
    an ``@page { border }`` rule is silently dropped by WeasyPrint (probed at 70.0), so
    a border declared there would appear in the stylesheet and never on the page. The
    padding keeps the text off the rule, and the frame is inside the page margin, which
    is where a printed form's frame sits.
    """
    if border <= 0:
        return ""
    if border == 1:
        return f"body {{ border: 0.7pt solid {colour}; padding: 3mm; }}"
    if border == 2:
        return f"body {{ border: 1.6pt solid {colour}; padding: 3mm; }}"
    return f"body {{ border: 2.4pt double {colour}; padding: 4mm; }}"


def _rng(unit_id: str, seed: int) -> np.random.Generator:
    tag = zlib.crc32(f"style|{unit_id}".encode())
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, tag & 0xFFFFFFFF])


def _columns_for(
    domain: str, base_columns: int, draw: float, two_column_share: float
) -> int:
    if domain in FIXED_ONE_COLUMN:
        return 1
    if base_columns >= 3:
        return base_columns
    if domain in PROSE_DOMAINS and draw < two_column_share:
        return 2
    return max(1, base_columns)


def page_style(
    domain: str,
    unit_id: str,
    seed: int,
    *,
    template: str,
    base_columns: int,
    cfg: Mapping[str, Any] | None = None,
    variant: int | None = None,
) -> PageStyle:
    """Draw the style for one unit.

    ``variant`` may be forced by the split allocator, whose job is to place whole
    ``(template, variant)`` cells into one split each; when it is ``None`` the
    variant is drawn from the same deterministic stream as everything else.
    """
    proposed = dict((cfg or {}).get("proposed") or {})
    variation = dict(proposed.get("variation") or {})
    variants = max(1, int(variation.get("layout_variants", 4)))
    two_column_share = float(variation.get("two_column_share", 0.35))
    italic_share = float(variation.get("italic_share", 0.05))
    border_share = float(variation.get("border_share", 0.22))
    fig_min = float(variation.get("figure_scale_min", 0.80))
    fig_max = float(variation.get("figure_scale_max", 1.15))
    rng = _rng(unit_id, seed)
    chosen_variant = (
        int(variant) if variant is not None else int(rng.integers(0, variants))
    )
    weights = [float(w) for _, w in WEIGHTS]
    font_weight = int(
        WEIGHTS[int(rng.choice(len(WEIGHTS), p=np.array(weights) / sum(weights)))][0]
    )
    font_style = "italic" if rng.random() < italic_share else "normal"
    colour = INK_COLOURS[
        int(
            rng.choice(
                len(INK_COLOURS),
                p=np.asarray(INK_WEIGHTS, dtype=float) / sum(INK_WEIGHTS),
            )
        )
    ]
    columns = _columns_for(domain, base_columns, float(rng.random()), two_column_share)
    figure_scale = float(rng.uniform(fig_min, fig_max))
    borders = [int(b) for b, _ in BORDERS]
    shares = [float(s) for _, s in BORDERS]
    if rng.random() >= border_share:
        border = 0
    else:
        border = int(rng.choice(borders[1:], p=np.array(shares[1:]) / sum(shares[1:])))
    return PageStyle(
        variant=chosen_variant % variants,
        columns=columns,
        font_weight=font_weight,
        font_style=font_style,
        colour=colour,
        figure_scale=round(figure_scale, 4),
        border=border,
        two_column_share=two_column_share,
        template=template,
        source="forced" if variant is not None else "drawn",
    )
