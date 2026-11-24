"""Tests for the Gate-4 augmentation layer (:mod:`persdocbench.render.augment`).

Three things must hold before a single page is rendered at scale:

* **the config and the registry agree** — an effect named in
  ``configs/content/rendering_v1.yaml`` exists in code, and every construction
  token in ``benchmark_v1.yaml`` is implemented, so the benchmark's stated
  condition can actually be produced;
* **a render is reproducible** — the same seed gives the same pixels, a different
  seed does not, and the realised parameters are recorded rather than the
  configured ranges;
* **a broken page is caught** — blank, all-black, tiny and DPI-less images fail
  validation instead of becoming an unexplained low score.

These tests use numpy/Pillow only, so they run in the dev-only CI environment.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from persdocbench.render import augment as aug

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _page(width: int = 320, height: int = 452, dpi: int = 200) -> Image.Image:
    """A small grey page with black text-like bars and a mid-grey figure box."""
    arr = np.full((height, width, 3), 0.97, dtype=np.float32)
    for row in range(20, height - 30, 14):
        arr[row : row + 5, 24 : width - 40] = 0.12
    arr[height // 2 : height // 2 + 40, width // 3 : 2 * width // 3] = 0.45
    img = Image.fromarray((arr * 255).astype(np.uint8), "RGB")
    img.info["dpi"] = (dpi, dpi)
    return img


def _arr(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32)


def _png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def rendering_config(repo_root: Path) -> dict:
    text = (repo_root / "configs/content/rendering_v1.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)


@pytest.fixture(scope="module")
def benchmark_config(repo_root: Path) -> dict:
    text = (repo_root / "configs/benchmark/benchmark_v1.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)


def _benchmark_tokens(config: dict) -> dict[str, set[str]]:
    """Construction tokens per condition, read out of the benchmark spec.

    ``P0``'s construction is the single token ``browser_render`` and ``P2``'s is
    ``print_then_camera``: those are prose, not effect lists, and only the two
    digitally degraded conditions name a list of effects to reproduce.
    """
    tokens: dict[str, set[str]] = {}
    for key, spec in (config.get("conditions") or {}).items():
        if isinstance(spec, dict) and isinstance(spec.get("construction"), list):
            tokens[str(key)] = {str(t) for t in spec["construction"]}
    return tokens


# --------------------------------------------------------------------------- #
# registry <-> config
# --------------------------------------------------------------------------- #
def test_every_configured_effect_is_implemented(rendering_config: dict) -> None:
    for profile in rendering_config["proposed"]["profiles"].values():
        for spec in profile["effects"]:
            assert spec["name"] in aug.EFFECTS, spec["name"]


def test_every_benchmark_construction_token_is_covered(
    rendering_config: dict, benchmark_config: dict
) -> None:
    """P1a/P1b in the benchmark spec must be buildable from the profiles here."""
    tokens = _benchmark_tokens(benchmark_config)
    assert {"P1a", "P1b"} <= set(tokens), sorted(tokens)
    for condition in ("P1a", "P1b"):
        covered = {
            str(spec.get("benchmark_token"))
            for spec in rendering_config["proposed"]["profiles"][condition]["effects"]
        }
        assert set(tokens[condition]) == covered, (
            f"{condition}: benchmark {sorted(tokens[condition])} != rendering {sorted(covered)}"
        )


def test_p0_is_the_identity_profile(rendering_config: dict) -> None:
    p0 = rendering_config["proposed"]["profiles"]["P0"]
    assert p0["effects"] == [] and p0["benchmark_construction"] == []


def test_unapproved_effects_are_in_no_profile(rendering_config: dict) -> None:
    used = {
        str(spec["name"])
        for profile in rendering_config["proposed"]["profiles"].values()
        for spec in profile["effects"]
    }
    listed = set(rendering_config["proposed"]["unapproved_effects"])
    assert listed == set(aug.UNAPPROVED_EFFECTS), sorted(
        listed ^ set(aug.UNAPPROVED_EFFECTS)
    )
    assert not (used & listed), sorted(used & listed)


# --------------------------------------------------------------------------- #
# determinism and the identity control
# --------------------------------------------------------------------------- #
def test_the_same_seed_reproduces_the_same_pixels() -> None:
    page = _page()
    profile = {
        "name": "P1b",
        "effects": [
            {"name": "rotation", "probability": 1.0, "params": {"degrees": [-2.0, 2.0]}},
            {
                "name": "downscale",
                "probability": 1.0,
                "params": {"target_dpi": [120, 200]},
            },
        ],
    }
    first = aug.apply_profile(page, profile, seed=11, base_dpi=200)
    second = aug.apply_profile(page, profile, seed=11, base_dpi=200)
    other = aug.apply_profile(page, profile, seed=12, base_dpi=200)
    assert np.array_equal(_arr(first.image), _arr(second.image))
    assert not np.array_equal(_arr(first.image), _arr(other.image))
    assert first.effects == second.effects


def test_a_clean_control_existing_is_the_identity() -> None:
    """P0 must return the pixels unchanged: the control is the same page."""
    page = _page()
    result = aug.apply_profile(page, {"name": "P0", "effects": []}, seed=5, base_dpi=200)
    assert np.array_equal(_arr(result.image), _arr(page))
    assert result.applied == []
    assert result.effective_dpi == 200


def test_an_effect_added_later_does_not_move_the_others() -> None:
    """Each effect draws from its own stream, so one profile can be extended."""
    page = _page()
    short = {
        "name": "P1b",
        "effects": [{"name": "rotation", "probability": 1.0, "params": {}}],
    }
    long = {
        "name": "P1b",
        "effects": [
            {"name": "moire", "probability": 1.0, "params": {}},
            {"name": "rotation", "probability": 1.0, "params": {}},
        ],
    }
    one = aug.apply_profile(page, short, seed=3, base_dpi=200)
    two = aug.apply_profile(page, long, seed=3, base_dpi=200)
    by_name = {e["effect"]: e for e in two.effects}
    assert by_name["rotation"]["params"] == one.effects[0]["params"]


def test_probability_zero_skips_and_is_recorded() -> None:
    page = _page()
    profile = {
        "name": "P1a",
        "effects": [
            {"name": "jpeg", "probability": 0.0, "params": {"quality": [40, 75]}}
        ],
    }
    result = aug.apply_profile(page, profile, seed=1, base_dpi=200)
    assert result.applied == []
    assert result.effects[0]["applied"] is False
    assert np.array_equal(_arr(result.image), _arr(page))


def test_probability_one_always_applies() -> None:
    page = _page()
    profile = {
        "name": "P1a",
        "effects": [
            {"name": "mild_blur", "probability": 1.0, "params": {"radius": [0.4, 0.9]}}
        ],
    }
    for seed in range(12):
        assert aug.apply_profile(page, profile, seed=seed, base_dpi=200).applied == [
            "mild_blur"
        ]


# --------------------------------------------------------------------------- #
# every effect works and records realised parameters
# --------------------------------------------------------------------------- #
def test_every_registered_effect_runs_and_records_parameters() -> None:
    page = _page()
    for name in aug.effect_names():
        profile = {
            "name": f"probe-{name}",
            "effects": [{"name": name, "probability": 1.0, "params": {}}],
        }
        result = aug.apply_profile(page, profile, seed=2, base_dpi=200)
        assert result.applied == [name], name
        recorded = result.effects[0]["params"]
        assert isinstance(recorded, dict) and recorded, name
        assert result.image.width > 0 and result.image.height > 0


def test_configured_ranges_do_not_reach_the_recipe() -> None:
    """A recipe that repeats ``[40, 75]`` is not reproducible; it must say ``57``."""
    page = _page()
    spec = {"name": "jpeg", "probability": 1.0, "params": {"quality": [40, 75]}}
    recorded = aug.apply_profile(
        page, {"name": "P1a", "effects": [spec]}, seed=9, base_dpi=200
    ).effects[0]["params"]
    assert isinstance(recorded["quality"], int)
    assert not isinstance(recorded["quality"], list)
    assert 40 <= recorded["quality"] <= 75


def test_downscale_records_both_resolutions() -> None:
    page = _page(dpi=200)
    profile = {
        "name": "P1b",
        "effects": [
            {
                "name": "downscale",
                "probability": 1.0,
                "params": {"target_dpi": [120, 200]},
            }
        ],
    }
    result = aug.apply_profile(page, profile, seed=4, base_dpi=200)
    params = result.effects[0]["params"]
    assert params["target_dpi"] == result.effective_dpi
    assert params["effective_dpi_before"] == 200
    assert params["size_after"][0] <= params["size_before"][0]
    assert aug.read_dpi(result.image) == result.effective_dpi


def test_an_unknown_effect_is_a_config_error_not_a_silent_pass() -> None:
    page = _page()
    with pytest.raises(ValueError, match="unknown effect"):
        aug.apply_profile(
            page, {"name": "X", "effects": [{"name": "wobble"}]}, seed=1, base_dpi=200
        )


def test_effects_must_be_a_list_with_names() -> None:
    page = _page()
    with pytest.raises(ValueError, match="effects must be a list"):
        aug.apply_profile(page, {"name": "X", "effects": "aging"}, seed=1, base_dpi=200)
    with pytest.raises(ValueError, match="needs a name"):
        aug.apply_profile(page, {"name": "X", "effects": [{}]}, seed=1, base_dpi=200)


# --------------------------------------------------------------------------- #
# degradation is bounded
# --------------------------------------------------------------------------- #
def test_photometric_degradation_stays_readable() -> None:
    """Ink must survive P1a: a page whose text vanished is not a hard sample."""
    page = _page()
    profile = {
        "name": "P1a",
        "effects": [
            {"name": "aging", "probability": 1.0, "params": {}},
            {"name": "ink_bleed", "probability": 1.0, "params": {}},
            {"name": "show_through", "probability": 1.0, "params": {}},
            {"name": "uneven_illumination", "probability": 1.0, "params": {}},
            {"name": "jpeg", "probability": 1.0, "params": {"quality": [40, 75]}},
            {"name": "mild_blur", "probability": 1.0, "params": {"radius": [0.4, 0.9]}},
        ],
    }
    for seed in range(8):
        result = aug.apply_profile(page, profile, seed=seed, base_dpi=200)
        stats = aug.image_stats(result.image)
        assert stats["std_luma"] > 0.10, (seed, stats)
        assert stats["ink_fraction"] > 0.002, (seed, stats)


def test_geometric_degradation_keeps_the_page_in_frame() -> None:
    page = _page()
    profile = {
        "name": "P1b",
        "effects": [
            {"name": "rotation", "probability": 1.0, "params": {"degrees": [-2.0, 2.0]}},
            {"name": "page_curl", "probability": 1.0, "params": {}},
            {"name": "shadow_gradient", "probability": 1.0, "params": {}},
        ],
    }
    for seed in range(8):
        result = aug.apply_profile(page, profile, seed=seed, base_dpi=200)
        assert result.image.size == page.size
        assert aug.image_stats(result.image)["std_luma"] > 0.10


# --------------------------------------------------------------------------- #
# IO, checksums and validation
# --------------------------------------------------------------------------- #
def test_save_png_writes_dpi_and_matching_checksum(tmp_path: Path) -> None:
    page = _page()
    record = aug.save_png(page, tmp_path / "p.png", dpi=200)
    assert record["dpi"] == 200
    assert record["sha256"] == aug.sha256_file(tmp_path / "p.png")
    assert aug.read_dpi(aug.load_image(tmp_path / "p.png")) == 200
    assert record["width"] == page.width and record["height"] == page.height


def test_validation_rejects_a_blank_page() -> None:
    blank = Image.fromarray(np.full((400, 300, 3), 255, dtype=np.uint8), "RGB")
    blank.info["dpi"] = (200, 200)
    report = aug.validate_image(blank)
    assert report["ok"] is False
    assert report["checks"]["not_blank"] is False


def test_validation_rejects_an_all_black_page() -> None:
    black = Image.fromarray(np.zeros((400, 300, 3), dtype=np.uint8), "RGB")
    black.info["dpi"] = (200, 200)
    report = aug.validate_image(black)
    assert report["ok"] is False
    assert report["checks"]["not_blank"] is False
    assert report["checks"]["ink_plausible"] is False


def test_validation_rejects_a_tiny_or_dpi_less_page() -> None:
    small = Image.fromarray(np.full((50, 40, 3), 128, dtype=np.uint8), "RGB")
    report = aug.validate_image(small)
    assert report["checks"]["size_ok"] is False
    assert report["checks"]["dpi_ok"] is False


def test_validation_accepts_a_realistic_page() -> None:
    report = aug.validate_image(_page())
    assert report["ok"] is True, report["checks"]
    assert report["stats"]["ink_fraction"] > 0.0


# --------------------------------------------------------------------------- #
# severity must vary from page to page
# --------------------------------------------------------------------------- #
def test_a_probability_is_a_per_page_coin_flip_not_a_run_level_switch() -> None:
    # Regression: the renderer keyed the augmentation stream on the run seed alone, so
    # every page in a condition shared one draw. A probability of 0.6 then applied to all
    # 48 pages or to none (measured: show_through applied 0/48, uneven_illumination 48/48),
    # and the benchmark lost its photometric variance.
    profile = {
        "name": "P1a",
        "effects": [
            {
                "name": "show_through",
                "probability": 0.5,
                "params": {"alpha": [0.03, 0.10]},
            }
        ],
    }
    page = _page()
    applied = sum(
        "show_through" in aug.apply_profile(page, profile, seed=s).applied
        for s in range(400)
    )
    assert 150 <= applied <= 250, applied


def test_two_pages_of_one_condition_do_not_share_their_severity() -> None:
    profile = {
        "name": "P1a",
        "effects": [
            {"name": "rotation", "probability": 1.0, "params": {"degrees": [-2, 2]}}
        ],
    }
    page = _page()

    def degrees(seed: int) -> float:
        result = aug.apply_profile(page, profile, seed=seed)
        return round(float(result.effects[0]["params"]["degrees"]), 6)

    seen = {degrees(s) for s in range(60)}
    assert len(seen) > 40, f"only {len(seen)} distinct rotations over 60 pages"


def test_the_same_seed_still_reproduces_the_same_page() -> None:
    profile = {
        "name": "P1b",
        "effects": [
            {"name": "moire", "probability": 0.5, "params": {"amplitude": [0.02, 0.08]}},
            {
                "name": "page_curl",
                "probability": 1.0,
                "params": {"amplitude_px": [2, 10]},
            },
        ],
    }
    page = _page()
    a = aug.apply_profile(page, profile, seed=11)
    b = aug.apply_profile(page, profile, seed=11)
    assert a.effects == b.effects
    assert a.applied == b.applied
    assert aug.sha256_bytes(_png_bytes(a.image)) == aug.sha256_bytes(_png_bytes(b.image))
