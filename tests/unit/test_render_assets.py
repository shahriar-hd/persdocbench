"""Tests for local capture assets (:mod:`persdocbench.render.assets`).

The asset layer is where a synthetic page could most easily become dishonest, so the
tests are mostly about refusals:

* a **texture** is an illumination field, not a pixel overlay. The tests draw a texture
  that is visibly a *document* (a page of text) and require the pool to drop it, and they
  check the field the module hands out is a bounded, content-free tone;
* a **signature** is personal data. Only ``Genuine/`` strokes may be offered, every
  reference must say ``contains_person_data`` and ``redistribute: false``, and the ink
  must be carried in *alpha* so the page's own paper shows through it;
* a missing root yields an **empty pool**, never a substitute.

Every test builds its own asset tree under ``tmp_path``; the repository's ``old/`` trees
are outside git and absent in CI.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from persdocbench.render import assets as ast


def _write_flat(path: Path, size: tuple[int, int] = (200, 260), value: int = 245) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (value, value, value)).save(path)
    return path


def _write_text_page(path: Path, *, size: tuple[int, int] = (400, 520)) -> Path:
    """A page of fake 'text': dark horizontal bars on white, i.e. a *document*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0]), 250, dtype=np.uint8)
    for row in range(20, size[1] - 20, 18):
        arr[row : row + 8, 30 : size[0] - 30] = 40
    Image.fromarray(arr, "L").convert("RGB").save(path)
    return path


def _write_stroke(path: Path, *, size: tuple[int, int] = (300, 120)) -> Path:
    """A synthetic handwritten stroke: a dark curve on light paper."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0]), 245, dtype=np.uint8)
    xs = np.arange(40, size[0] - 40)
    ys = (size[1] // 2 + 25 * np.sin(xs / 22.0)).astype(int)
    for x, y in zip(xs, ys, strict=True):
        arr[max(0, y - 3) : y + 4, x] = 30
    Image.fromarray(arr, "L").convert("RGB").save(path)
    return path


# --------------------------------------------------------------------------- #
# roots and refusals
# --------------------------------------------------------------------------- #


def test_a_missing_root_is_an_empty_pool_not_a_substitute(tmp_path: Path) -> None:
    missing = tmp_path / "nope"
    assert ast.texture_pool(str(missing)) == ()
    assert ast.signature_pool(str(missing)) == ()
    assert ast.pick_texture("u1", 7, root=str(missing)) is None
    assert ast.pick_signature("u1", 7, root=str(missing)) is None


def test_the_roots_are_outside_git_and_declared() -> None:
    roots = ast.asset_roots()
    assert set(roots) == {"texture", "signature", "logos"}
    for path in roots.values():
        assert path.is_absolute()
        assert "/old/" in str(path) or "/data/" in str(path)


def test_brand_logos_are_never_handed_out() -> None:
    """`thesvg` holds real brand marks; placing one would assert an endorsement."""
    assert "logos" in ast.ROOTS
    assert not [name for name in dir(ast) if "logo" in name.lower() and "pick" in name]
    assert "endorsement" in ast.ASSET_POLICY["logos"]
    assert ast.licence_summary()["logos"]["used"] is False


# --------------------------------------------------------------------------- #
# textures
# --------------------------------------------------------------------------- #


def test_an_empty_texture_directory_yields_no_pool(tmp_path: Path) -> None:
    (tmp_path / "texture").mkdir()
    assert ast.texture_pool(str(tmp_path / "texture")) == ()


def test_a_document_photographed_as_a_texture_is_excluded(tmp_path: Path) -> None:
    """A surface with structure at 96x96 is a page, not paper, and must not be used."""
    root = tmp_path / "texture"
    _write_text_page(root / "page.jpg")
    _write_flat(root / "paper.jpg")
    ids = [ref.asset_id for ref in ast.texture_pool(str(root))]
    assert ids == ["paper"], ids


def test_only_image_suffixes_are_read(tmp_path: Path) -> None:
    root = tmp_path / "texture"
    _write_flat(root / "paper.png")
    (root / "notes.txt").write_text("not an image", encoding="utf-8")
    (root / "index.csv").write_text("a,b\n", encoding="utf-8")
    assert [ref.asset_id for ref in ast.texture_pool(str(root))] == ["paper"]


def test_every_texture_ref_is_unverified_and_not_redistributable(tmp_path: Path) -> None:
    root = tmp_path / "texture"
    _write_flat(root / "paper.jpg")
    (ref,) = ast.texture_pool(str(root))
    assert ref.kind == "texture"
    assert ref.licence == "unverified_local"
    assert ref.redistribute is False
    assert ref.contains_person_data is False


def test_the_texture_field_is_a_bounded_tone_not_an_overlay(tmp_path: Path) -> None:
    root = tmp_path / "texture"
    _write_flat(root / "paper.jpg")
    (ref,) = ast.texture_pool(str(root))
    field = ast.paper_field(ref, 300, 200)
    assert field.shape == (300, 200)
    assert float(field.min()) >= 0.85
    assert float(field.max()) <= 1.15
    assert float(field.mean()) == pytest.approx(1.0, abs=0.05)


def test_the_texture_field_carries_no_legible_structure(tmp_path: Path) -> None:
    """The field is low-frequency: neighbouring pixels must not differ sharply, which is
    what makes it safe to multiply over Persian text."""
    root = tmp_path / "texture"
    _write_flat(root / "paper.jpg")
    (ref,) = ast.texture_pool(str(root))
    field = ast.paper_field(ref, 128, 128)
    step = np.abs(np.diff(field, axis=1)).max()
    assert step < 0.4, step


def test_a_texture_is_chosen_deterministically_and_per_unit(tmp_path: Path) -> None:
    root = tmp_path / "texture"
    for i in range(6):
        _write_flat(root / f"paper{i}.jpg")
    a = ast.pick_texture("u0001", 7, root=str(root))
    b = ast.pick_texture("u0001", 7, root=str(root))
    assert a is not None and a.asset_id == b.asset_id
    chosen = {
        ast.pick_texture(f"u{i:04d}", 7, root=str(root)).asset_id for i in range(40)
    }
    assert len(chosen) > 1


# --------------------------------------------------------------------------- #
# signatures
# --------------------------------------------------------------------------- #


def test_only_genuine_strokes_are_offered(tmp_path: Path) -> None:
    root = tmp_path / "signature"
    _write_stroke(root / "Genuine" / "001" / "s1.tif")
    _write_stroke(root / "Forgery" / "Simple" / "001" / "f1.tif")
    pool = ast.signature_pool(str(root))
    assert len(pool) == 1
    assert "genuine" in pool[0].source
    assert pool[0].asset_id == "utsig_genuine_001_s1"


def test_a_signature_is_personal_data_that_may_not_be_redistributed(
    tmp_path: Path,
) -> None:
    root = tmp_path / "signature"
    _write_stroke(root / "Genuine" / "042" / "a.tif")
    (ref,) = ast.signature_pool(str(root))
    assert ref.contains_person_data is True
    assert ref.redistribute is False
    assert ref.licence == "research_use_local"
    assert "writer_042" in ref.source


def test_a_signature_is_chosen_deterministically_and_per_unit(tmp_path: Path) -> None:
    root = tmp_path / "signature"
    for writer in range(4):
        _write_stroke(root / "Genuine" / f"{writer:03d}" / "a.tif")
    a = ast.pick_signature("u0001", 7, root=str(root))
    b = ast.pick_signature("u0001", 7, root=str(root))
    assert a is not None and a.asset_id == b.asset_id
    chosen = {
        ast.pick_signature(f"u{i:04d}", 7, root=str(root)).asset_id for i in range(40)
    }
    assert len(chosen) > 1


def test_writers_are_counted_for_the_licence_summary(tmp_path: Path) -> None:
    """Not fixture-able: `licence_summary` reads the live roots, so this only checks the
    shape of the record, and that it never claims redistributability."""
    summary = ast.licence_summary()
    assert set(summary) == {"texture", "signature", "logos"}
    assert summary["signature"]["redistribute"] is False
    assert summary["signature"]["contains_person_data"] is True
    assert isinstance(summary["signature"]["writers"], int)


# --------------------------------------------------------------------------- #
# the written PNG
# --------------------------------------------------------------------------- #


def test_the_written_signature_is_ink_in_alpha_so_paper_shows_through(
    tmp_path: Path,
) -> None:
    root = tmp_path / "signature"
    _write_stroke(root / "Genuine" / "001" / "s.tif")
    (ref,) = ast.signature_pool(str(root))
    out = tmp_path / "out" / "signature.png"
    record = ast.write_signature_png(ref, out, ghost=0.55)
    assert out.exists()
    with Image.open(out) as img:
        assert img.mode == "RGBA"
        arr = np.asarray(img)
    assert arr[..., :3].max() == 0, "ink must be colourless; the paper supplies the hue"
    assert arr[..., 3].max() > 0
    assert record["contains_person_data"] is True
    assert record["redistribute"] is False
    assert record["ghost"] == 0.55
    assert record["width"] == arr.shape[1] and record["height"] == arr.shape[0]


def test_a_higher_ghost_means_more_ink(tmp_path: Path) -> None:
    """Measured on the pixels, not on the thresholded share: `ink_share` counts pixels
    above a legibility threshold and saturates on a saturated stroke."""
    root = tmp_path / "signature"
    _write_stroke(root / "Genuine" / "001" / "s.tif")
    (ref,) = ast.signature_pool(str(root))
    light = ast.write_signature_png(ref, tmp_path / "a.png", ghost=0.3)
    heavy = ast.write_signature_png(ref, tmp_path / "b.png", ghost=0.9)
    assert light["width"] == heavy["width"]
    with Image.open(tmp_path / "a.png") as a, Image.open(tmp_path / "b.png") as b:
        light_ink = np.asarray(a)[..., 3].mean()
        heavy_ink = np.asarray(b)[..., 3].mean()
    assert heavy_ink > light_ink > 0


def test_the_written_signature_is_cropped_to_the_stroke(tmp_path: Path) -> None:
    root = tmp_path / "signature"
    _write_stroke(root / "Genuine" / "001" / "s.tif", size=(300, 300))
    (ref,) = ast.signature_pool(str(root))
    record = ast.write_signature_png(ref, tmp_path / "s.png")
    assert record["height"] < 300, "the scan's margins must not reach the page"


def test_writing_creates_the_parent_directory(tmp_path: Path) -> None:
    root = tmp_path / "signature"
    _write_stroke(root / "Genuine" / "001" / "s.tif")
    (ref,) = ast.signature_pool(str(root))
    out = tmp_path / "deep" / "deeper" / "s.png"
    ast.write_signature_png(ref, out)
    assert out.exists()


def test_a_blank_scan_yields_no_ink_rather_than_a_black_box(tmp_path: Path) -> None:
    """A flat scan has no stroke in it; amplifying grain into a solid mark would put a
    black rectangle on the page and call it a signature."""
    root = tmp_path / "signature"
    _write_flat(root / "Genuine" / "001" / "blank.tif", size=(300, 200), value=250)
    (ref,) = ast.signature_pool(str(root))
    record = ast.write_signature_png(ref, tmp_path / "s.png")
    assert record["ink_share"] == 0.0
