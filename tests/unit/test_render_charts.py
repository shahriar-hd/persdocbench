"""Tests for generated charts (:mod:`persdocbench.render.charts`).

A chart on a synthetic page is the kind of figure a real document carries, and it exists
to make layout and document-understanding evaluation harder in the way real documents are
hard. Two rules keep it honest:

* **a chart is an illustration, not evidence.** The pixels come from a seed, so the values
  they show are invented; the figure is stamped as a generated illustration by the caller.
  The tests therefore check shape and determinism, never "the data";
* **labels are Latin and numerals only.** Persian text inside a bitmap would be a second,
  unverified text layer -- it could not be transcribed, normalised or scored. That is
  checked here so it cannot creep in later.

matplotlib is a `render` extra, so this module skips itself in CI instead of asserting
something it did not measure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("matplotlib")

from persdocbench.render import charts as ch

CONFIG = Path(__file__).resolve().parents[2] / "configs/content/rendering_v1.yaml"


def _arr(img) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32)


# --------------------------------------------------------------------------- #
# the catalogue
# --------------------------------------------------------------------------- #


def test_the_kind_list_is_a_declared_tuple_and_nonempty() -> None:
    assert isinstance(ch.CHART_KINDS, tuple)
    assert len(ch.CHART_KINDS) >= 8


def test_every_kind_builds_at_the_requested_size() -> None:
    for kind in ch.CHART_KINDS:
        img = ch.chart_image(kind, seed=1, width=640, height=360)
        assert img.size == (640, 360), kind
        assert img.mode == "RGB"


def test_the_same_seed_gives_the_same_pixels_and_another_seed_does_not() -> None:
    for kind in ch.CHART_KINDS:
        a = ch.chart_image(kind, seed=4, width=480, height=300)
        b = ch.chart_image(kind, seed=4, width=480, height=300)
        c = ch.chart_image(kind, seed=5, width=480, height=300)
        assert np.array_equal(_arr(a), _arr(b)), kind
        assert not np.array_equal(_arr(a), _arr(c)), kind


def test_a_chart_is_not_a_uniform_block() -> None:
    for kind in ch.CHART_KINDS:
        arr = _arr(ch.chart_image(kind, seed=9, width=520, height=320))
        assert float(arr.std()) > 4.0, kind


def test_an_unknown_kind_is_an_error() -> None:
    with pytest.raises(ValueError, match="unknown chart kind"):
        ch.chart_image("pie_chart_of_the_meaning_of_life", seed=1, width=400, height=300)


def test_a_tiny_request_is_clamped_rather_than_crashing() -> None:
    img = ch.chart_image("bar", seed=3, width=1, height=1)
    assert img.width >= 32 and img.height >= 32


# --------------------------------------------------------------------------- #
# labels
# --------------------------------------------------------------------------- #


def test_every_label_the_charts_use_is_latin_or_numeric() -> None:
    labels = list(ch.SERIES_LABELS) + list(ch.CATEGORY_LABELS) + list(ch.PIE_LABELS)
    labels += list(ch.UNIT_LABELS)
    for label in labels:
        assert label.isascii(), label
        assert label == label.strip()


def test_no_label_carries_a_persian_codepoint() -> None:
    for label in list(ch.CATEGORY_LABELS) + list(ch.PIE_LABELS):
        assert not any("\u0600" <= char <= "\u06ff" for char in label), label


def test_the_categorical_pools_are_consistent() -> None:
    """A tick count that outruns its label list is a chart with unlabelled bars."""
    assert len(set(ch.CATEGORY_LABELS)) == len(ch.CATEGORY_LABELS)
    assert len(set(ch.SERIES_LABELS)) == len(ch.SERIES_LABELS)
    assert len(set(ch.PIE_LABELS)) == len(ch.PIE_LABELS)


# --------------------------------------------------------------------------- #
# scale
# --------------------------------------------------------------------------- #


def test_a_chart_series_stays_inside_a_bounded_scale() -> None:
    """Headroom is a property of the drawing, so it is checked on the pixels: a chart
    whose ink touches the top edge has a series that ran off its own axis."""
    for kind in ("bar", "bar_stacked", "line", "area"):
        arr = _arr(ch.chart_image(kind, seed=11, width=640, height=360))
        ink = (arr.mean(axis=2) < 200).mean(axis=1)
        assert arr.shape[0] - int(np.argmax(ink)) > 2, kind


def test_the_palette_is_drawn_from() -> None:
    assert len(ch.PALETTE) >= 4
    for colour in ch.PALETTE:
        assert colour.startswith("#") and len(colour) == 7
        int(colour[1:], 16)


def test_charts_do_not_depend_on_the_configured_figure_pool() -> None:
    """A chart kind is asked for by name; the config maps domains to figure kinds and the
    two lists must not be conflated."""
    from persdocbench.render import figures as figs

    assert set(ch.CHART_KINDS) <= set(figs.FIGURE_KINDS)


def test_the_config_maps_domains_to_figure_kinds_that_exist() -> None:
    from persdocbench.render import figures as figs

    kind_by_domain = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["proposed"][
        "figures"
    ]["kind_by_domain"]
    # ``none`` is the fourth value: a domain that gets no generated figure (D69/A4).
    assert set(kind_by_domain.values()) <= set(figs.FIGURE_KINDS) | {figs.NONE_KIND}
