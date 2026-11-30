"""Tests for real-image sourcing: the licence gate, the slot picker, the sidecar (D40/D69).

The point of these tests is the *refusals*. A benchmark that quietly defaults an unknown
licence, or quietly draws a stand-in when a real image is missing, produces a corpus whose
provenance cannot be checked. So the assertions here are mostly about what must raise or
return `None`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from persdocbench.render import real_images as ri


def _record(**over) -> dict:
    base = {
        "title": "File:Bench in a park.jpg",
        "path": "bitmaps/park.png",
        "source": "wikimedia_commons",
        "page_url": "https://commons.wikimedia.org/wiki/File:Bench_in_a_park.jpg",
        "licence": "CC-BY-SA-4.0",
        "licence_url": "https://creativecommons.org/licenses/by-sa/4.0",
        "author": "A Photographer",
        "width": 800,
        "height": 600,
        "sha256": "a" * 64,
        # Cleared by a named person on a date: an unsigned boolean is not an approval.
        "curator_approved": True,
        "approved_by": "A Reviewer",
        "approved_on": "2026-11-26",
    }
    base.update(over)
    return base


def _manifest(tmp_path: Path, records: list[dict], domain: str = "news_web") -> Path:
    data = {
        "source": "wikimedia_commons",
        "images": {domain: records},
    }
    (tmp_path / "bitmaps").mkdir(exist_ok=True)
    (tmp_path / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return tmp_path


# --------------------------------------------------------------------------- #
# licence gate
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("given", "want"),
    [
        ("CC BY-SA 4.0", "CC-BY-SA-4.0"),
        ("cc by-sa 4.0", "CC-BY-SA-4.0"),
        ("CC BY 4.0", "CC-BY-4.0"),
        ("CC0", "CC0"),
        ("Public domain", "PD"),
        ("pd-old", "PD"),
    ],
)
def test_commons_short_names_map_onto_the_allow_list(given: str, want: str) -> None:
    assert ri.classify_licence(given) == want


@pytest.mark.parametrize(
    "given",
    ["", None, "All rights reserved", "CC BY-NC 4.0", "fair use", "GFDL"],
)
def test_an_unrecognised_licence_is_refused_not_defaulted(given: object) -> None:
    """An unknown licence must never pass through as if it were fine."""
    with pytest.raises(ri.ForbiddenImage):
        ri.classify_licence(given)


def test_a_noncommercial_licence_is_outside_the_allow_list() -> None:
    """NC forbids the redistribution a public benchmark implies, so it is not 'close enough'."""
    assert "CC-BY-NC-4.0" not in ri.ALLOWED_LICENCES
    with pytest.raises(ri.ForbiddenImage):
        ri.classify_licence("CC BY-NC 4.0")


# --------------------------------------------------------------------------- #
# record validation
# --------------------------------------------------------------------------- #


def test_a_record_with_a_licence_outside_the_list_cannot_be_constructed() -> None:
    with pytest.raises(ri.ForbiddenImage, match="not in the allow-list"):
        ri.record_from_dict(_record(licence="CC-BY-NC-4.0"))


@pytest.mark.parametrize("subject", ri.FORBIDDEN_SUBJECTS)
def test_a_forbidden_subject_is_refused_whatever_the_licence(subject: str) -> None:
    """A licence clears redistribution; it does not clear a private face or a real mark."""
    with pytest.raises(ri.ForbiddenImage, match="never placed"):
        ri.record_from_dict(_record(subject_classes=[subject]))


def test_an_unsigned_approval_is_incomplete() -> None:
    """A cleared image must name who cleared it and when; an unsigned boolean cannot be
    audited, and the flag exists precisely so that a human looked at the picture."""
    with pytest.raises(ri.IncompleteManifest, match="person and the date"):
        ri.record_from_dict(
            _record(curator_approved=True, approved_by="", approved_on="2026-11-26")
        )
    with pytest.raises(ri.IncompleteManifest, match="person and the date"):
        ri.record_from_dict(
            _record(curator_approved=True, approved_by="A Reviewer", approved_on="")
        )


def test_an_unapproved_image_needs_no_approver() -> None:
    """The default state is 'nobody has looked'; that must not require a signature."""
    rec = ri.record_from_dict(
        _record(curator_approved=False, approved_by="", approved_on="")
    )
    assert rec.curator_approved is False


def test_a_truncated_digest_is_incomplete_rather_than_plausible() -> None:
    with pytest.raises(ri.IncompleteManifest, match="64-hex"):
        ri.record_from_dict(_record(sha256="abc123"))


def test_zero_dimensions_are_rejected() -> None:
    with pytest.raises(ri.IncompleteManifest):
        ri.record_from_dict(_record(width=0))


def test_aspect_is_read_off_the_record() -> None:
    assert ri.record_from_dict(_record(width=800, height=400)).aspect == 2.0


# --------------------------------------------------------------------------- #
# round trip
# --------------------------------------------------------------------------- #


def test_manifest_round_trips_and_keeps_the_licence(tmp_path: Path) -> None:
    root = _manifest(tmp_path, [_record(), _record(title="File:B.jpg", licence="CC0")])
    manifest = ri.load_manifest(root)
    assert manifest.count == 2
    assert {img.licence for img in manifest.pool("news_web")} == {"CC0", "CC-BY-SA-4.0"}
    assert manifest.root == root

    again = ri.load_manifest(ri.write_manifest(manifest, tmp_path / "copy"))
    assert sorted(i.title for i in again.pool("news_web")) == [
        "File:B.jpg",
        "File:Bench in a park.jpg",
    ]


def test_a_missing_manifest_is_a_file_error_not_an_empty_pool(tmp_path: Path) -> None:
    """An absent manifest must fail loudly: silently rendering no real images is a
    different corpus from the one that was asked for."""
    with pytest.raises(FileNotFoundError):
        ri.load_manifest(tmp_path / "nope")


def test_unapproved_images_are_listed_separately(tmp_path: Path) -> None:
    root = _manifest(
        tmp_path,
        [_record(), _record(title="File:C.jpg", curator_approved=False)],
    )
    manifest = ri.load_manifest(root)
    assert [img.title for img in manifest.unapproved()] == ["File:C.jpg"]


# --------------------------------------------------------------------------- #
# slot picking
# --------------------------------------------------------------------------- #


def test_a_rootless_manifest_will_not_guess_where_its_bytes_are() -> None:
    manifest = ri.manifest_from_dict(
        {"source": "wikimedia_commons", "images": {"news_web": [_record()]}}
    )
    with pytest.raises(ri.IncompleteManifest, match="no root"):
        manifest.resolve(manifest.pool("news_web")[0])


def test_picking_is_deterministic_and_seed_dependent(tmp_path: Path) -> None:
    records = [_record(title=f"File:{n}.jpg") for n in range(6)]
    manifest = ri.load_manifest(_manifest(tmp_path, records))
    first = ri.pick_for_slot(manifest, "news_web", 0, seed=17)
    assert ri.pick_for_slot(manifest, "news_web", 0, seed=17) is first
    # across many seeds the choice must actually vary, or the "pool" is a single image
    seen = {
        ri.pick_for_slot(manifest, "news_web", i, seed=s)
        for s in range(40)
        for i in range(2)
    }
    assert len(seen) > 1


def test_an_empty_pool_returns_none_and_never_a_substitute(tmp_path: Path) -> None:
    """The critical refusal: no real image means an empty slot, not a drawing."""
    manifest = ri.load_manifest(_manifest(tmp_path, [], domain="poster"))
    assert ri.pick_for_slot(manifest, "poster", 0, seed=1) is None


def test_an_image_slot_requires_a_matching_topic_or_keyword(tmp_path: Path) -> None:
    records = [
        _record(title="File:Street.jpg"),
        _record(title="File:Library.jpg", topics=["library"], keywords=["قفسه‌های کتاب"]),
    ]
    manifest = ri.load_manifest(_manifest(tmp_path, records))
    expected = manifest.pool("news_web")[1]
    assert ri.pick_for_slot(manifest, "news_web", topic="library") == expected
    assert (
        ri.pick_for_slot(manifest, "news_web", context="قفسه‌های کتاب در تالار")
        == expected
    )
    assert ri.pick_for_slot(manifest, "news_web", context="خیابان") is None


def test_approved_only_keeps_the_root_so_paths_still_resolve(tmp_path: Path) -> None:
    """Filtering must not sever the link between a record and the bytes it names."""
    manifest = ri.load_manifest(
        _manifest(
            tmp_path,
            [_record(), _record(title="File:B.jpg", curator_approved=False)],
        )
    )
    kept = manifest.approved_only()
    assert kept.count == 1
    assert kept.root == manifest.root
    assert len(kept.unapproved()) == 0
    assert kept.resolve(kept.pool("news_web")[0]).name == "park.png"


def test_require_approved_excludes_pending_images(tmp_path: Path) -> None:
    manifest = ri.load_manifest(
        _manifest(tmp_path, [_record(curator_approved=False)], domain="news_web")
    )
    assert ri.pick_for_slot(manifest, "news_web", 0, seed=1) is not None
    assert (
        ri.pick_for_slot(manifest, "news_web", 0, seed=1, require_approved=True) is None
    )


# --------------------------------------------------------------------------- #
# contain_no_crop
# --------------------------------------------------------------------------- #


def test_fit_never_enlarges_and_never_changes_the_aspect() -> None:
    w, h, scaled = ri.aspect_policy_fit(200, 100, 400, 400)
    assert (w, h, scaled) == (200, 100, False)


def test_fit_shrinks_by_the_tighter_axis_only() -> None:
    w, h, scaled = ri.aspect_policy_fit(4000, 3000, 900, 1200)
    assert scaled is True
    assert (w, h) == (900, 675)
    assert abs(w / h - 4000 / 3000) < 1e-3


def test_fit_respects_a_short_slot() -> None:
    w, h, _ = ri.aspect_policy_fit(4000, 3000, 900, 300)
    assert (w, h) == (400, 300)


# --------------------------------------------------------------------------- #
# attribution sidecar
# --------------------------------------------------------------------------- #


def test_sidecar_carries_both_digests_and_the_licence() -> None:
    img = ri.record_from_dict(_record())
    sidecar = ri.attribution_sidecar(
        [img], unit_id="news_web_0007", placed_sha256={img.path: "b" * 64}
    )
    entry = sidecar["images"][0]
    assert entry["licence"] == "CC-BY-SA-4.0"
    assert entry["licence_url"].startswith("https://creativecommons.org")
    assert entry["sha256"] == "a" * 64
    assert entry["placed_sha256"] == "b" * 64
    assert sidecar["aspect_ratio_policy"] == "contain_no_crop"
    # the URL the digest describes, which is not the page URL when Commons handed back
    # a thumbnail derivative: without it, sha256 names bytes with no stated source
    assert entry["fetched_url"] == ""
    assert entry["source_sha1"] == ""


def test_the_sidecar_names_the_url_the_stored_bytes_came_from() -> None:
    """A thumbnail derivative is still free-licensed, but the record must say which
    artefact the digest belongs to -- the derivative, not the upstream original."""
    img = ri.record_from_dict(
        _record(
            fetched_url="https://thumb.wikimedia.org/wikipedia/commons/thumb/a/aa/x.jpg/1600px-x.jpg",
            source_sha1="c" * 40,
        )
    )
    entry = ri.attribution_sidecar([img])["images"][0]
    assert entry["fetched_url"].startswith("https://thumb.wikimedia.org/")
    assert entry["source_sha1"] == "c" * 40
    assert entry["page_url"] == img.page_url


def test_sidecar_without_a_placed_digest_records_none_rather_than_guessing() -> None:
    sidecar = ri.attribution_sidecar([ri.record_from_dict(_record())])
    assert sidecar["images"][0]["placed_sha256"] is None


# --------------------------------------------------------------------------- #
# end to end: a real image on a slot whose aspect differs from the box
# --------------------------------------------------------------------------- #


def test_a_wide_photograph_keeps_its_own_shape_in_a_tall_slot(tmp_path: Path) -> None:
    """A crop would silently reframe the photograph; `contain` must not."""
    src = tmp_path / "wide.png"
    Image.new("RGB", (1600, 400), (40, 90, 140)).save(src)
    w, h, scaled = ri.aspect_policy_fit(1600, 400, 900, 900)
    assert (w, h) == (900, 225)
    assert scaled is True
    with Image.open(src) as handle:
        assert abs(handle.width / handle.height - w / h) < 1e-3


# --------------------------------------------------------------------------- #
# D67: the human clearance, and what it refuses to do
# --------------------------------------------------------------------------- #


def _two_domain_manifest(tmp_path: Path) -> Path:
    """A manifest with an uninvolved second domain, to catch cross-domain edits."""
    data = {
        "source": "wikimedia_commons",
        "images": {
            "news_web": [_record(curator_approved=False, approved_by="", approved_on="")],
            "technical_manual": [
                _record(
                    title="File:Circuit diagram.png",
                    path="bitmaps/circuit.png",
                    curator_approved=False,
                    approved_by="",
                    approved_on="",
                )
            ],
        },
    }
    (tmp_path / "bitmaps").mkdir(exist_ok=True)
    (tmp_path / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return tmp_path


def test_a_clearance_records_who_decided_and_when(tmp_path: Path) -> None:
    """The flag alone is not the decision: the decision has an author and a date."""
    manifest = ri.load_manifest(_two_domain_manifest(tmp_path))
    cleared, changed = ri.set_clearance(
        manifest,
        ["File:Circuit diagram.png"],
        approved=True,
        by="A Reviewer",
        on="2026-11-26",
        note="circuit diagram, no faces, no logo",
    )
    assert changed == 1
    img = cleared.pool("technical_manual")[0]
    assert (img.curator_approved, img.approved_by, img.approved_on) == (
        True,
        "A Reviewer",
        "2026-11-26",
    )
    assert img.review_note == "circuit diagram, no faces, no logo"
    # records are frozen, so clearing cannot edit a manifest someone else already holds
    assert manifest.pool("technical_manual")[0].curator_approved is False
    # and the image that was not named is untouched
    assert cleared.pool("news_web")[0].curator_approved is False


def test_a_clearance_with_no_author_is_refused(tmp_path: Path) -> None:
    manifest = ri.load_manifest(_two_domain_manifest(tmp_path))
    with pytest.raises(ri.UnsignedApproval, match="cannot be audited"):
        ri.set_clearance(
            manifest,
            ["File:Circuit diagram.png"],
            approved=True,
            by="  ",
            on="2026-11-26",
        )


def test_a_title_the_manifest_does_not_hold_is_refused_not_guessed(
    tmp_path: Path,
) -> None:
    """A near-miss must never clear a different picture (approval is per exact title)."""
    manifest = ri.load_manifest(_two_domain_manifest(tmp_path))
    with pytest.raises(ri.UnknownImage, match="Circuit Diagram"):
        ri.set_clearance(
            manifest,
            ["File:Circuit Diagram.png"],
            approved=True,
            by="A Reviewer",
            on="2026-11-26",
        )


def test_an_unparseable_approval_date_is_refused(tmp_path: Path) -> None:
    manifest = ri.load_manifest(_two_domain_manifest(tmp_path))
    with pytest.raises(ri.IncompleteManifest, match="YYYY-MM-DD"):
        ri.set_clearance(
            manifest,
            ["File:Circuit diagram.png"],
            approved=True,
            by="A Reviewer",
            on="26/11/2026",
        )


def test_withdrawing_a_clearance_removes_the_signature(tmp_path: Path) -> None:
    """A withdrawn clearance must not keep a stale author on a record nothing cleared."""
    manifest = ri.load_manifest(_two_domain_manifest(tmp_path))
    cleared, _ = ri.set_clearance(
        manifest,
        ["File:Circuit diagram.png"],
        approved=True,
        by="A Reviewer",
        on="2026-11-26",
    )
    withdrawn, changed = ri.set_clearance(
        cleared,
        ["File:Circuit diagram.png"],
        approved=False,
        by="A Reviewer",
        on="2026-11-27",
        note="withdrawn: it was a fountain design, not a contract",
    )
    img = withdrawn.pool("technical_manual")[0]
    assert changed == 1
    assert (img.curator_approved, img.approved_by, img.approved_on) == (False, "", "")
    assert "fountain design" in img.review_note


def test_a_cleared_record_survives_a_write_and_read(tmp_path: Path) -> None:
    """A clearance that does not survive the file is not a record of anything."""
    manifest = ri.load_manifest(_two_domain_manifest(tmp_path))
    cleared, _ = ri.set_clearance(
        manifest,
        ["File:Circuit diagram.png"],
        approved=True,
        by="A Reviewer",
        on="2026-11-26",
        note="ok",
    )
    ri.write_manifest(cleared, tmp_path)
    again = ri.load_manifest(tmp_path)
    img = again.pool("technical_manual")[0]
    assert (img.curator_approved, img.approved_by, img.approved_on, img.review_note) == (
        True,
        "A Reviewer",
        "2026-11-26",
        "ok",
    )
    assert len(again.approved_only().pool("technical_manual")) == 1
    assert again.approved_only().pool("news_web") == []
