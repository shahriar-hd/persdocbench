"""Real, sourced images with a recorded licence for *each* image (D40, D68, D69/A4).

Why this module exists
----------------------
Every other bitmap this project places on a page is a **generated illustration**:
`render/figures.py` draws a stand-in and the recipe says so. Two cases cannot be
served by a drawing, and pretending otherwise is the defect this module closes:

* **A VQA item whose answer is in the picture.** "What colour is the bus in the
  photograph?" has no answer if the photograph was drawn by the same code that
  writes the question. The answer would be a property of the generator, not of an
  image, and a model could satisfy it from the prompt alone.
* **A poster or a comic page** (D69). These are *captured* documents in reality
  (P2 print and camera capture). A synthetic poster is a guess about a real-world
  artefact wearing the costume of evidence.

So a real image enters through this module, and it carries its provenance with it:
source page, author, licence, licence URL, and the SHA-256 of the exact bytes that
were placed on the page. Nothing here guesses. A field that is not known is `None`
and the record stays visibly incomplete rather than plausible.

What this module does *not* do
------------------------------
It performs no network access. Fetching is a data-acquisition step and lives in
`scripts/fetch_real_images.py`, which must be run deliberately and writes a
manifest this module can read. Keeping the network out of the package is the same
rule that keeps WeasyPrint out of CI.

Licence policy
--------------
`ALLOWED_LICENCES` is an allow-list, not a block-list: an unrecognised licence is a
`ForbiddenImage`, never a default. This is deliberately annoying. A redistributable
benchmark cannot carry an image whose terms nobody read, and "it was on Wikipedia"
is not a licence.
"""

from __future__ import annotations

import hashlib
import json
import re
import zlib
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any

from persdocbench.content.gates import fold_for_matching

__all__ = [
    "ALLOWED_LICENCES",
    "FORBIDDEN_SUBJECTS",
    "ForbiddenImage",
    "IncompleteManifest",
    "RealImage",
    "RealImageManifest",
    "aspect_policy_fit",
    "attribution_sidecar",
    "classify_licence",
    "load_manifest",
    "manifest_from_dict",
    "pick_for_slot",
    "record_from_dict",
    "sha256_file",
    "write_manifest",
]

#: Canonical licence tokens this project is willing to redistribute under. The
#: tokens are the ones the fetcher writes after reading Wikimedia Commons
#: ``extmetadata.License``; a short name such as "CC BY-SA 4.0" is mapped onto one of
#: them by :func:`classify_licence`.
ALLOWED_LICENCES: frozenset[str] = frozenset(
    {
        "CC0",
        "PD",
        "CC-BY-4.0",
        "CC-BY-SA-4.0",
        "CC-BY-3.0",
        "CC-BY-SA-3.0",
    }
)

#: Subject classes that are never placed on a page, whatever their licence
#: (``rendering_v1.proposed.real_images.never``). A licence governs redistribution;
#: it does not make it acceptable to put a private individual's face or a real
#: organisation's trademark on a fabricated Persian government form.
FORBIDDEN_SUBJECTS: tuple[str, ...] = (
    "real_person_portraits",
    "generated_logos_of_real_organisations",
)

#: ``contain``: scale to fit inside the slot, preserving the image's own aspect
#: ratio, and never crop. A crop would silently reframe a real photograph to the
#: shape a template wanted, which changes what the photograph is of.
ASPECT_POLICY = "contain_no_crop"


class ForbiddenImage(ValueError):
    """An image that must not be placed: unreadable licence, or a forbidden subject."""


class IncompleteManifest(ValueError):
    """A manifest that cannot be trusted to attribute what it lists."""


class UnknownImage(LookupError):
    """A clearance was requested for a title the manifest does not hold.

    Approval is per exact title and is never fuzzy-matched: a near-miss that silently
    cleared a different picture would defeat the review gate it exists to enforce.
    """


class UnsignedApproval(ValueError):
    """A clearance with no author. A boolean nobody signed cannot be audited."""


@dataclass(frozen=True)
class RealImage:
    """One sourced image, with everything needed to credit and re-verify it.

    ``path`` is relative to the manifest's directory, so a manifest directory can be
    moved (or copied into a sealed archive) and still resolve.
    """

    title: str
    path: str
    source: str
    page_url: str
    licence: str
    licence_url: str
    author: str
    width: int
    height: int
    sha256: str
    subject_classes: tuple[str, ...] = ()
    credit: str = ""
    curator_approved: bool = False
    #: The exact URL the stored bytes came from. Commons throttles full-resolution
    #: originals and asks callers to use its own ``/thumb/`` derivatives, so this is
    #: frequently *not* ``source_url``; ``sha256`` is the digest of the bytes at
    #: ``fetched_url``, which is what makes the claim checkable.
    fetched_url: str = ""
    #: The upstream file's own digest (Commons reports SHA-1), so a reader can tell which
    #: original a derivative thumbnail belongs to.
    source_sha1: str = ""
    #: Who cleared the subject, when, and what they wrote down. An approval with no
    #: author is not an approval: a boolean nobody signed cannot be audited, and the
    #: whole point of the flag is that a human looked at the picture.
    approved_by: str = ""
    approved_on: str = ""
    review_note: str = ""
    topics: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    description: str = ""
    dataset_id: str = ""
    dataset_revision: str = ""
    dataset_split: str = ""
    dataset_row_id: str = ""
    visible_object_fa: str = ""
    subject_verified_by: str = ""

    def __post_init__(self) -> None:
        if self.licence not in ALLOWED_LICENCES:
            raise ForbiddenImage(
                f"{self.title!r}: licence {self.licence!r} is not in the allow-list "
                f"({sorted(ALLOWED_LICENCES)})"
            )
        forbidden = sorted(set(self.subject_classes) & set(FORBIDDEN_SUBJECTS))
        if forbidden:
            raise ForbiddenImage(
                f"{self.title!r}: subject class {forbidden} is never placed on a page"
            )
        if len(self.sha256) != 64:
            raise IncompleteManifest(
                f"{self.title!r}: sha256 {self.sha256!r} is not a 64-hex digest"
            )
        if int(self.width) < 1 or int(self.height) < 1:
            raise IncompleteManifest(
                f"{self.title!r}: image dimensions {self.width}x{self.height} are not usable"
            )
        if self.curator_approved and not (self.approved_by and self.approved_on):
            raise IncompleteManifest(
                f"{self.title!r}: curator_approved needs the person and the date that "
                "cleared it (approved_by, approved_on)"
            )

    @property
    def aspect(self) -> float:
        return float(self.width) / float(self.height)

    @property
    def identity(self) -> str:
        """Identify the original across manifests and thumbnail sizes."""
        return self.page_url or self.title

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["subject_classes"] = list(self.subject_classes)
        data["topics"] = list(self.topics)
        data["keywords"] = list(self.keywords)
        return data


@dataclass
class RealImageManifest:
    """Real images grouped by the domain slot they were sourced for.

    ``root`` is the directory the manifest was read from, so ``RealImage.path`` can
    stay relative and the manifest survives being moved or archived.
    """

    source: str = "wikimedia_commons"
    aspect_ratio_policy: str = ASPECT_POLICY
    licence_allowlist: tuple[str, ...] = tuple(sorted(ALLOWED_LICENCES))
    forbidden_subjects: tuple[str, ...] = FORBIDDEN_SUBJECTS
    images: dict[str, list[RealImage]] = field(default_factory=dict)
    root: Path | None = None
    # What the fetch refused and why, as `reason -> count`. Printed to a console it is
    # lost the moment the terminal closes, and a refusal census is the evidence that the
    # allow-list is doing work rather than the pool being small (§3.1 of the A4 report).
    skipped: dict[str, int] = field(default_factory=dict)

    def pool(self, domain: str) -> list[RealImage]:
        return list(self.images.get(domain) or [])

    def resolve(self, image: RealImage) -> Path:
        """The bitmap ``image`` names, as a path on this filesystem.

        ``RealImage.path`` is stored relative so a manifest survives being moved; the
        root it is relative to belongs to the manifest, not to each record. When no root
        is known this raises rather than guessing a location.
        """
        if self.root is None:
            raise IncompleteManifest(
                f"{image.title!r}: path {image.path!r} is relative and the manifest "
                "has no root"
            )
        return Path(self.root) / image.path

    @property
    def count(self) -> int:
        return sum(len(v) for v in self.images.values())

    def unapproved(self) -> list[RealImage]:
        """Images whose subject a human has not yet cleared."""
        return [
            img
            for pool in self.images.values()
            for img in pool
            if not img.curator_approved
        ]

    def approved_only(self) -> RealImageManifest:
        """A copy holding only images a human has cleared (D67).

        A release uses this so that an unreviewed photograph is not shipped. Dropping the
        image does not licence a substitute: what a slot holds instead is decided by the
        caller and is recorded honestly as ``generated_illustration`` or ``none``.
        """
        return RealImageManifest(
            source=self.source,
            aspect_ratio_policy=self.aspect_ratio_policy,
            licence_allowlist=self.licence_allowlist,
            forbidden_subjects=self.forbidden_subjects,
            images={
                domain: [img for img in pool if img.curator_approved]
                for domain, pool in self.images.items()
            },
            root=self.root,
            skipped=dict(self.skipped),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "source": self.source,
            "aspect_ratio_policy": self.aspect_ratio_policy,
            "licence_allowlist": list(self.licence_allowlist),
            "forbidden_subjects": list(self.forbidden_subjects),
            "count": self.count,
            "per_domain": {k: len(v) for k, v in sorted(self.images.items())},
            "skipped": {k: int(v) for k, v in sorted(self.skipped.items())},
            "images": {
                domain: [img.to_dict() for img in pool]
                for domain, pool in sorted(self.images.items())
            },
        }


# --------------------------------------------------------------------------- #
# licence + record handling
# --------------------------------------------------------------------------- #

_ALIASES: dict[str, str] = {
    "cc0": "CC0",
    "cc-zero": "CC0",
    "cc0-1.0": "CC0",
    "public domain": "PD",
    "pd": "PD",
    "pd-us": "PD",
    "pd-old": "PD",
    "cc by 4.0": "CC-BY-4.0",
    "cc-by-4.0": "CC-BY-4.0",
    "cc by-sa 4.0": "CC-BY-SA-4.0",
    "cc-by-sa-4.0": "CC-BY-SA-4.0",
    "cc by 3.0": "CC-BY-3.0",
    "cc-by-3.0": "CC-BY-3.0",
    "cc by-sa 3.0": "CC-BY-SA-3.0",
    "cc-by-sa-3.0": "CC-BY-SA-3.0",
}


def index_by_title(manifest: RealImageManifest) -> dict[str, RealImage]:
    """Every image in the manifest by its exact title."""
    return {img.title: img for pool in manifest.images.values() for img in pool}


def set_clearance(
    manifest: RealImageManifest,
    titles: Iterable[str],
    *,
    approved: bool,
    by: str,
    on: str,
    note: str = "",
) -> tuple[RealImageManifest, int]:
    """Clear or withdraw ``titles``, signed by ``by`` on ``on``.

    Returns a new manifest (records are immutable, so a clearance is a new record rather
    than a mutation in place) and the number of records whose state changed.

    This is the D67 decision surface. Both directions of the decision are signed acts,
    and both are refused when the request cannot be audited:

    * an unsigned clearance (``by`` empty) is refused;
    * a title the manifest does not hold is refused, listed, and never guessed at;
    * a date that is not ``YYYY-MM-DD`` is refused, because an approval date nobody can
      parse is not a date.

    Withdrawing a clearance records nothing about the earlier approver: their approval
    is gone from the record because it no longer applies. The reviewer's ``note`` is the
    place to say why an image left.
    """
    if not by.strip():
        raise UnsignedApproval(
            "a clearance needs the person making it (approved_by); an unsigned "
            "boolean cannot be audited"
        )
    try:
        date.fromisoformat(on)
    except ValueError as exc:
        raise IncompleteManifest(f"approval date {on!r} is not YYYY-MM-DD") from exc

    known = index_by_title(manifest)
    wanted = sorted({t.strip() for t in titles if t.strip()})
    missing = [t for t in wanted if t not in known]
    if missing:
        raise UnknownImage("no such image in the manifest: " + "; ".join(missing))

    changed = 0
    for title in wanted:
        img = known[title]
        # records are frozen: a clearance is a new record, not an edited one, so a copy
        # already handed to a renderer can never change under it
        known[title] = replace(
            img,
            curator_approved=bool(approved),
            approved_by=by if approved else "",
            approved_on=on if approved else "",
            review_note=note or img.review_note,
        )
        changed += 1
    images = {
        domain: [known[img.title] for img in pool]
        for domain, pool in manifest.images.items()
    }
    return replace(manifest, images=images), changed


def classify_licence(value: Any) -> str:
    """Map a Commons licence string onto an allow-listed token, or refuse it.

    Commons hands back ``LicenseShortName`` values like ``"CC BY-SA 4.0"`` and
    ``"Public domain"``; a template that only knows the canonical tokens must not
    receive the free-form string, and an unknown string must not be passed through
    as if it were fine.
    """
    token = str(value or "").strip()
    if not token:
        raise ForbiddenImage("no licence recorded")
    key = token.lower()
    if key in _ALIASES:
        return _ALIASES[key]
    if token in ALLOWED_LICENCES:
        return token
    raise ForbiddenImage(f"licence {token!r} is not in the allow-list")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_from_dict(data: dict[str, Any]) -> RealImage:
    """Build a :class:`RealImage` from its JSON form (validating it on the way in)."""
    return RealImage(
        title=str(data.get("title") or ""),
        path=str(data.get("path") or ""),
        source=str(data.get("source") or ""),
        page_url=str(data.get("page_url") or ""),
        licence=str(data.get("licence") or ""),
        licence_url=str(data.get("licence_url") or ""),
        author=str(data.get("author") or ""),
        width=int(data.get("width") or 0),
        height=int(data.get("height") or 0),
        sha256=str(data.get("sha256") or ""),
        subject_classes=tuple(str(c) for c in (data.get("subject_classes") or ())),
        credit=str(data.get("credit") or ""),
        curator_approved=bool(data.get("curator_approved", False)),
        fetched_url=str(data.get("fetched_url") or ""),
        source_sha1=str(data.get("source_sha1") or ""),
        approved_by=str(data.get("approved_by") or ""),
        approved_on=str(data.get("approved_on") or ""),
        review_note=str(data.get("review_note") or ""),
        topics=tuple(str(t) for t in (data.get("topics") or ())),
        keywords=tuple(str(t) for t in (data.get("keywords") or ())),
        description=str(data.get("description") or ""),
        dataset_id=str(data.get("dataset_id") or ""),
        dataset_revision=str(data.get("dataset_revision") or ""),
        dataset_split=str(data.get("dataset_split") or ""),
        dataset_row_id=str(data.get("dataset_row_id") or ""),
        visible_object_fa=str(data.get("visible_object_fa") or ""),
        subject_verified_by=str(data.get("subject_verified_by") or ""),
    )


def manifest_from_dict(
    data: dict[str, Any], *, root: str | Path | None = None
) -> RealImageManifest:
    images: dict[str, list[RealImage]] = {}
    for domain, pool in (data.get("images") or {}).items():
        images[str(domain)] = [record_from_dict(item) for item in pool]
    return RealImageManifest(
        source=str(data.get("source") or "wikimedia_commons"),
        aspect_ratio_policy=str(data.get("aspect_ratio_policy") or ASPECT_POLICY),
        licence_allowlist=tuple(str(t) for t in (data.get("licence_allowlist") or ())),
        forbidden_subjects=tuple(str(s) for s in (data.get("forbidden_subjects") or ())),
        images=images,
        root=Path(root) if root is not None else None,
        skipped={str(k): int(v) for k, v in (data.get("skipped") or {}).items()},
    )


def load_manifest(path: str | Path) -> RealImageManifest:
    """Read a manifest directory's ``manifest.json``, remembering where it was."""
    root = Path(path)
    file = root / "manifest.json" if root.is_dir() or not root.suffix else root
    if not file.exists():
        raise FileNotFoundError(file)
    return manifest_from_dict(
        json.loads(file.read_text(encoding="utf-8")), root=file.parent
    )


def write_manifest(manifest: RealImageManifest, path: str | Path) -> Path:
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    file = root / "manifest.json"
    temporary = file.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2, sort_keys=False)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(file)
    return file


# --------------------------------------------------------------------------- #
# slot selection + fit policy
# --------------------------------------------------------------------------- #


def pick_for_slot(
    manifest: RealImageManifest,
    domain: str,
    index: int = 0,
    *,
    seed: int = 0,
    require_approved: bool = False,
    topic: str | None = None,
    context: str | None = None,
    excluded: set[str] | None = None,
) -> RealImage | None:
    """Deterministically choose a real image for one figure slot, or ``None``.

    ``None`` is a real answer: the slot then stays an empty placeholder, which the
    recipe records as ``figure_source: none``. It is never a reason to fall back to a
    generated illustration -- that is the whole point of D69.

    The renderer supplies an assigned topic ID or the figure caption. Exact topic IDs
    and whole keyword phrases restrict the pool before the seeded choice.
    """
    pool = manifest.pool(domain)
    if excluded:
        pool = [
            img for img in pool
            if not excluded.intersection((img.identity, img.sha256, img.source_sha1))
        ]
    if require_approved:
        pool = [img for img in pool if img.curator_approved]
    if topic:
        pool = [img for img in pool if topic in img.topics]
    elif context is not None:
        words = f" {_match_words(context)} "
        pool = [
            img
            for img in pool
            if any(
                phrase and f" {phrase} " in words
                for phrase in map(_match_words, img.keywords)
            )
        ]
    if not pool:
        return None
    key = f"{int(seed)}|{domain}|{int(index)}".encode()
    return pool[zlib.crc32(key) % len(pool)]


def _match_words(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", fold_for_matching(text)))


def aspect_policy_fit(
    width: int,
    height: int,
    max_width: int,
    max_height: int,
) -> tuple[int, int, bool]:
    """Scale a real image to fit a box under ``contain_no_crop``.

    Returns ``(drawn_width, drawn_height, scaled)``. The image is only ever shrunk,
    never enlarged (an upscaled photograph invents detail), and never cropped to the
    slot's shape: the slot adapts to the photograph, not the reverse.
    """
    w = max(1, int(width))
    h = max(1, int(height))
    limit_w = max(1, int(max_width))
    limit_h = max(1, int(max_height))
    scale = min(1.0, limit_w / w, limit_h / h)
    if scale >= 1.0:
        return w, h, False
    return max(1, round(w * scale)), max(1, round(h * scale)), True


def attribution_sidecar(
    images: list[RealImage],
    *,
    unit_id: str = "",
    placed_sha256: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The per-unit attribution record written next to the page images.

    CC-BY and CC-BY-SA require attribution wherever the work is distributed, and a
    page image leaves this repository. Carrying the credit in the same directory as
    the pixels is what makes the release legal without a manual lookup.

    ``placed_sha256`` maps a page's relative path to the digest of the bytes actually
    written there. They differ from ``sha256`` when the source file was re-wrapped
    (a JPEG decoded and re-encoded to PNG is the same pixels, different bytes), and
    keeping both is what lets a third party check each link of the chain.

    ``fetched_url`` is the URL the stored bytes came from. It is not always
    ``page_url``: Wikimedia serves full-resolution originals under a throttle and asks
    callers to take its own ``/thumb/`` derivatives instead, so the derivative URL is
    recorded next to the upstream ``page_url`` and upstream digest. Without it,
    ``sha256`` names bytes with no stated source.
    """
    placed = placed_sha256 or {}
    return {
        "schema_version": 1,
        "unit_id": unit_id,
        "aspect_ratio_policy": ASPECT_POLICY,
        "images": [
            {
                "title": img.title,
                "licence": img.licence,
                "licence_url": img.licence_url,
                "author": img.author,
                "credit": img.credit,
                "page_url": img.page_url,
                "source": img.source,
                "sha256": img.sha256,
                "source_sha1": img.source_sha1,
                "fetched_url": img.fetched_url,
                "placed_sha256": placed.get(img.path),
                "curator_approved": img.curator_approved,
                "topics": list(img.topics),
                "description": img.description,
                "dataset_id": img.dataset_id,
                "dataset_revision": img.dataset_revision,
                "dataset_split": img.dataset_split,
                "dataset_row_id": img.dataset_row_id,
            }
            for img in images
        ],
    }
