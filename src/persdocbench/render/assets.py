"""Local capture assets: paper textures and handwritten signatures, with provenance.

Every asset this module hands out comes with a :class:`AssetRef` that says where it
came from, what licence governs it, and whether it may be redistributed. Nothing
here is invented: if an asset root is absent the function returns an empty list and
the caller skips the effect, recording the skip in the recipe rather than
substituting something else.

Two integrity rules this module exists to enforce:

* **A texture is used as an illumination/tone field, never as a pixel overlay.**
  The texture directory contains photographs of unknown provenance; downscaling a
  texture to a coarse grid and upsampling it keeps its real lighting and colour
  cast while destroying any legible content, so a source page's text cannot leak
  into a rendered Persian page. Textures with too much dark structure at the coarse
  scale are excluded outright.
* **A signature is personal data.** ``Genuine/`` strokes from the local UTSig copy
  are offered only when the render config enables them; the returned reference
  carries ``contains_person_data: true`` and ``redistribute: false`` so a later
  release check can find every page that carries one.

Third-party brand marks are deliberately *not* offered. The local ``thesvg`` copy
is CC0-1.0 and could be redistributed, but placing a real organisation's logo on a
synthetic letter or invoice manufactures an endorsement; the render config forbids
it and :data:`ASSET_POLICY` records why.
"""

from __future__ import annotations

import functools
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

__all__ = [
    "ASSET_POLICY",
    "AssetRef",
    "asset_roots",
    "paper_field",
    "signature_pool",
    "texture_pool",
]

#: Where the local capture assets live, relative to the repository root. They are
#: outside git (``old/`` and ``data/`` are ignored) and must never be committed.
ROOTS: dict[str, str] = {
    "texture": "old/zilber_ocr/data/texture",
    "signature": "old/zilber_ocr/data/UTSig",
    "logos": "old/zilber_ocr/data/thesvg",
}

#: Policy notes written into the render manifest so the record carries them.
ASSET_POLICY: dict[str, str] = {
    "texture": (
        "photographed paper surfaces of unknown provenance; used only as a "
        "coarse illumination/tone field (no pixel overlay), never redistribution-bearing"
    ),
    "signature": (
        "UTSig Genuine strokes: personal data, local research use only, "
        "redistribute=false; a later public release needs consent or removal"
    ),
    "logos": "not used: real brand marks would imply endorsement (see rendering_v1 real_images.never)",
}

IMAGE_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".avif", ".tif", ".tiff", ".bmp"}
)


@dataclass(frozen=True)
class AssetRef:
    """One asset plus the provenance a recipe must carry."""

    kind: str
    path: str
    asset_id: str
    licence: str
    source: str
    redistribute: bool
    contains_person_data: bool = False

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def repo_root() -> Path:
    """The repository root, derived from this file's location."""
    return Path(__file__).resolve().parents[3]


def asset_roots(root: Path | None = None) -> dict[str, Path]:
    base = (root or repo_root()).resolve()
    return {name: base / rel for name, rel in ROOTS.items()}


# --------------------------------------------------------------------------- #
# textures
# --------------------------------------------------------------------------- #

#: A coarse view of a texture must not carry structure: more than this share of
#: dark pixels at 96x96 means the image is a document, not a surface, and it is
#: excluded.
MAX_DARK_SHARE = 0.02


@functools.lru_cache(maxsize=4)
def texture_pool(
    root: str | None = None, max_dark_share: float = MAX_DARK_SHARE
) -> tuple[AssetRef, ...]:
    """Usable paper textures, sorted, with excluded files already dropped."""
    base = Path(root).resolve() if root else asset_roots()["texture"]
    if not base.is_dir():
        return ()
    refs: list[AssetRef] = []
    for path in sorted(base.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        try:
            with Image.open(path) as img:
                probe = np.asarray(img.convert("L").resize((96, 96)), dtype=np.float32)
        except Exception:  # pragma: no cover - unreadable file, skip and report
            continue
        if float((probe < 120).mean()) > max_dark_share:
            continue
        refs.append(
            AssetRef(
                kind="texture",
                path=str(path),
                asset_id=path.stem,
                licence="unverified_local",
                source="user_supplied_zilber_texture",
                redistribute=False,
            )
        )
    return tuple(refs)


def _texture_field(ref: AssetRef, h: int, w: int, *, grid: int = 32) -> np.ndarray:
    """Coarse illumination field of a texture, upsampled to (h, w) in [0.85, 1.15].

    Content-free by construction: the image is first reduced to ``grid`` x ``grid``
    pixels, so nothing legible survives, and only the resulting low-frequency
    luminance is kept.
    """
    with Image.open(ref.path) as img:
        small = img.convert("L").resize((grid, grid), Image.Resampling.BOX)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    arr = arr - float(arr.mean())
    span = float(np.abs(arr).max())
    if span < 1e-6:
        # A perfectly flat surface has no illumination to add: a neutral field, not a
        # uniformly darkened page.
        return np.ones((h, w), dtype=np.float32)
    arr = arr / span
    field = Image.fromarray(((arr * 0.5 + 0.5) * 255).astype(np.uint8), "L").resize(
        (w, h), Image.Resampling.BICUBIC
    )
    out = (np.asarray(field, dtype=np.float32) / 255.0 - 0.5) * 2.0
    return (1.0 + 0.15 * out).astype(np.float32)


def paper_field(ref: AssetRef, h: int, w: int) -> np.ndarray:
    """The multiplicative paper field for one texture (public for tests)."""
    return _texture_field(ref, h, w)


def texture_by_id(asset_id: str, *, root: str | None = None) -> AssetRef | None:
    """The pool entry with this id, or ``None``.

    A configured texture is honoured only if the pool already admitted it, so a config
    can pin a surface it has seen but can never name a path the policy never checked.
    """
    for ref in texture_pool(root):
        if ref.asset_id == asset_id:
            return ref
    return None


def pick_texture(unit_id: str, seed: int, *, root: str | None = None) -> AssetRef | None:
    """Deterministically choose a texture for one unit, or ``None`` if none exist."""
    pool = texture_pool(root)
    if not pool:
        return None
    tag = zlib.crc32(f"texture|{unit_id}".encode())
    idx = int(
        np.random.default_rng([int(seed) & 0xFFFFFFFF, tag & 0xFFFFFFFF]).integers(
            len(pool)
        )
    )
    return pool[idx]


# --------------------------------------------------------------------------- #
# signatures (UTSig Genuine only)
# --------------------------------------------------------------------------- #


@functools.lru_cache(maxsize=4)
def signature_pool(root: str | None = None) -> tuple[AssetRef, ...]:
    """Genuine UTSig strokes, one entry per file, with the writer id as provenance.

    Only ``Genuine/``: a forgery is someone else's hand and is not this document's
    signature, so placing one would mislabel the page.
    """
    base = Path(root).resolve() if root else asset_roots()["signature"]
    genuine = base / "Genuine"
    if not genuine.is_dir():
        return ()
    refs: list[AssetRef] = []
    for writer_dir in sorted(genuine.iterdir(), key=lambda p: p.name):
        if not writer_dir.is_dir():
            continue
        for path in sorted(writer_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            refs.append(
                AssetRef(
                    kind="signature",
                    path=str(path),
                    asset_id=f"utsig_genuine_{writer_dir.name}_{path.stem}",
                    licence="research_use_local",
                    source=f"utsig/genuine/writer_{writer_dir.name}",
                    redistribute=False,
                    contains_person_data=True,
                )
            )
    return tuple(refs)


def pick_signature(
    unit_id: str, seed: int, *, root: str | None = None
) -> AssetRef | None:
    """Deterministically choose one genuine signature for a unit."""
    pool = signature_pool(root)
    if not pool:
        return None
    tag = zlib.crc32(f"signature|{unit_id}".encode())
    idx = int(
        np.random.default_rng([int(seed) & 0xFFFFFFFF, tag & 0xFFFFFFFF]).integers(
            len(pool)
        )
    )
    return pool[idx]


def signature_alpha(ref: AssetRef, *, target_w: int = 520) -> tuple[np.ndarray, int]:
    """Ink-coverage alpha of a signature stroke, normalised and cropped.

    Returns ``(alpha, writer_height)`` where ``alpha`` is float32 in [0, 1] with the
    stroke's bounding box tight, so a caller can place it at any size without
    carrying the scan's margins.
    """
    with Image.open(ref.path) as img:
        gray = np.asarray(img.convert("L"), dtype=np.float32)
    # UTSig scans are dark ink on light paper; threshold relative to the page.
    lo, hi = float(np.percentile(gray, 2)), float(np.percentile(gray, 98))
    if hi - lo < 32.0:
        # A thin stroke on a large sheet covers so few pixels that both percentiles land
        # on the paper, which would make *paper* the ink. Fall back to the true range.
        lo, hi = float(np.min(gray)), float(np.max(gray))
    if hi - lo < 8.0:
        # A blank or flat scan carries no signature. Return nothing rather than
        # amplifying paper grain into a solid black stroke.
        return np.zeros_like(gray, dtype=np.float32), 0
    norm = np.clip((gray - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    alpha = np.clip(1.0 - norm, 0.0, 1.0) ** 1.2
    rows = np.where(alpha.max(axis=1) > 0.15)[0]
    cols = np.where(alpha.max(axis=0) > 0.15)[0]
    if rows.size and cols.size:
        alpha = alpha[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    img_alpha = Image.fromarray((alpha * 255).astype(np.uint8), "L")
    scale = min(1.0, float(target_w) / max(1, img_alpha.width))
    if scale < 1.0:
        img_alpha = img_alpha.resize(
            (max(1, int(img_alpha.width * scale)), max(1, int(img_alpha.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return np.asarray(img_alpha, dtype=np.float32) / 255.0, img_alpha.height


def write_signature_png(
    ref: AssetRef, path: Path, *, ghost: float = 0.55, target_w: int = 520
) -> dict[str, object]:
    """Write one signature stroke as RGBA PNG and return its realised parameters.

    The stroke is emitted as *alpha*, not as white paper: a signature is photographed on
    the same sheet as the text, so the page's own paper texture, shadow and colour cast
    must show through it. ``ghost`` is the ink density of a pen relative to a printed
    glyph -- a signature that is as black as the body text reads as a pasted overlay.
    """
    alpha, height = signature_alpha(ref, target_w=target_w)
    alpha = np.clip(alpha * float(ghost), 0.0, 1.0)
    rgba = np.zeros((alpha.shape[0], alpha.shape[1], 4), dtype=np.uint8)
    rgba[..., 3] = (alpha * 255.0).astype(
        np.uint8
    )  # ink is black; alpha carries the form
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(path, "PNG")
    return {
        "asset_id": ref.asset_id,
        "kind": ref.kind,
        "licence": ref.licence,
        "source": ref.source,
        "redistribute": ref.redistribute,
        "contains_person_data": ref.contains_person_data,
        "ghost": round(float(ghost), 3),
        "width": int(alpha.shape[1]),
        "height": int(height),
        "ink_share": round(float((alpha > 0.15).mean()), 4),
    }


def licence_summary() -> dict[str, object]:
    """Counts and licence flags for the assets actually reachable right now."""
    textures = texture_pool()
    signatures = signature_pool()
    return {
        "texture": {
            "count": len(textures),
            "licence": "unverified_local",
            "redistribute": False,
            "ids": [t.asset_id for t in textures],
        },
        "signature": {
            "count": len(signatures),
            "licence": "research_use_local",
            "redistribute": False,
            "contains_person_data": True,
            "writers": len({s.source.rsplit("_", 1)[-1] for s in signatures}),
        },
        "logos": {"used": False, "reason": ASSET_POLICY["logos"]},
    }
