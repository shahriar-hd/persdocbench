"""Tests for generated illustration figures (:mod:`persdocbench.render.figures`).

The point of these tests is honesty as much as code shape: a figure placed on a
synthetic page is a generated illustration, it must be reproducible from its
seed, and its label must never let a later reader mistake it for a measurement
or for a sourced real photograph.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from persdocbench.render.charts import CHART_KINDS
from persdocbench.render.figures import (
    DOMAIN_FIGURE_KIND,
    FIGURE_KINDS,
    NO_FIGURE_DOMAIN,
    NONE_KIND,
    figure_image,
    figure_kind_for,
    figure_source_label,
)


def _arr(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32)


#: A chart kind needs matplotlib, which is a `render` extra and therefore absent in CI.
#: The drawn kinds are pure Pillow/numpy and always run, so CI still sees the figure
#: builders it can build; the chart builders are covered in test_render_charts.py, which
#: skips itself when matplotlib is missing rather than pretending the chart was checked.
_KINDS = (
    list(FIGURE_KINDS)
    if importlib.util.find_spec("matplotlib") is not None
    else [k for k in FIGURE_KINDS if k not in CHART_KINDS]
)


def test_every_kind_builds_at_the_requested_size() -> None:
    for kind in _KINDS:
        img = figure_image(kind, seed=1, width=640, height=360)
        assert img.size == (640, 360), kind
        assert img.mode == "RGB"


def test_the_same_seed_gives_the_same_pixels_and_another_seed_does_not() -> None:
    for kind in _KINDS:
        a = figure_image(kind, seed=4, width=400, height=300)
        b = figure_image(kind, seed=4, width=400, height=300)
        c = figure_image(kind, seed=5, width=400, height=300)
        assert np.array_equal(_arr(a), _arr(b)), kind
        assert not np.array_equal(_arr(a), _arr(c)), kind


def test_a_figure_is_not_a_uniform_block() -> None:
    """A figure that is one flat colour is a rendering bug, not a placeholder."""
    for kind in _KINDS:
        img = figure_image(kind, seed=9, width=520, height=320)
        arr = _arr(img)
        assert float(arr.std()) > 4.0, kind


def test_a_barcode_is_mostly_white_ink_bars_on_a_page_white_ground() -> None:
    img = figure_image("barcode", seed=2, width=600, height=220)
    arr = _arr(img)
    dark = (arr.mean(axis=2) < 100).mean()
    assert 0.05 < dark < 0.45


def test_an_unknown_kind_is_an_error() -> None:
    with pytest.raises(ValueError, match="unknown figure kind"):
        figure_image("pie_chart_of_the_meaning_of_life", seed=1)


def test_tiny_requests_are_clamped_rather_than_crashing() -> None:
    img = figure_image("photo", seed=3, width=1, height=1)
    assert img.width >= 32 and img.height >= 32


def test_every_domain_has_a_figure_kind_in_the_config(repo_root: Path) -> None:
    register = yaml.safe_load(
        (repo_root / "configs/content/register_v1.yaml").read_text(encoding="utf-8")
    )
    domains = sorted(register["domains"])
    assert sorted(DOMAIN_FIGURE_KIND) == domains
    for domain in domains:
        kind = figure_kind_for(domain)
        # D69/A4: a domain may legitimately get *no* generated figure at all -- poster and
        # manga are captured documents (P2), so drawing one would fabricate the artefact
        # under test. Every other domain must still resolve to a drawable kind.
        if domain in NO_FIGURE_DOMAIN:
            assert kind == NONE_KIND, domain
        else:
            assert kind in FIGURE_KINDS, domain


def test_the_config_map_matches_the_code(repo_root: Path) -> None:
    config = yaml.safe_load(
        (repo_root / "configs/content/rendering_v1.yaml").read_text(encoding="utf-8")
    )
    assert config["proposed"]["figures"]["kind_by_domain"] == DOMAIN_FIGURE_KIND
    roles = config["proposed"]["figures"]
    assert roles["source"] == "generated_illustration"
    assert roles["real_sourcing"]["source"] == "wikimedia_commons"


def test_an_unknown_domain_gets_a_stand_in_kind() -> None:
    assert figure_kind_for("not_a_domain") in FIGURE_KINDS


def test_the_source_label_vocabulary_is_closed() -> None:
    for source in ("real_source", "generated_illustration", "mixed", "none"):
        assert figure_source_label(source) == source
    with pytest.raises(ValueError, match="unknown figure source"):
        figure_source_label("photo_i_took")
