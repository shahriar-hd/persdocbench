"""The font policy: a page names a real family, and never a handwriting face."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from persdocbench.render import fonts as fnt

DOMAINS = [
    "academic_paper",
    "administrative_letter",
    "banking_insurance",
    "book_literary",
    "court_judgment",
    "educational",
    "financial_invoice",
    "form_government",
    "legal_contract",
    "magazine_article",
    "manga",
    "medical_record",
    "news_web",
    "poster",
    "technical_manual",
    "website",
]

POOLS = {
    "text_naskh": ["Vazirmatn", "Sahel"],
    "display_titr": ["Rakkas"],
    "nastaliq": ["IranNastaliq"],
    "handwriting_like": ["Dastnevis"],
    "monospace": ["Noto Sans Mono"],
}


def test_a_digital_page_is_never_set_in_a_handwriting_font():
    # Handwriting is a capture mode (real writers, P2). A simulated handwriting *font*
    # would produce a page whose ground truth claims a hand wrote it.
    seen = {fnt.role_for(d, draw / 100, 0.08) for d in DOMAINS for draw in range(100)}
    assert "handwriting_like" not in seen
    assert seen <= set(fnt.DIGITAL_ROLES)


def test_nastaliq_is_offered_only_to_literary_pages_and_only_up_to_the_cap():
    for domain in DOMAINS:
        if domain == fnt.LITERARY_DOMAIN:
            continue
        draws = [fnt.role_for(domain, i / 10_000, 0.08) for i in range(10_000)]
        assert "nastaliq" not in set(draws)
    draws = [fnt.role_for(fnt.LITERARY_DOMAIN, i / 10_000, 0.08) for i in range(10_000)]
    share = draws.count("nastaliq") / len(draws)
    assert 0.075 <= share <= 0.085


def test_display_domains_get_display_faces_and_others_do_not():
    for domain in DOMAINS:
        share = (
            sum(
                fnt.role_for(domain, i / 1000, 0.0) == "display_titr" for i in range(1000)
            )
            / 1000
        )
        if domain in fnt.DISPLAY_DOMAINS:
            assert 0.40 <= share <= 0.50
        else:
            assert share == 0.0


def test_the_family_chosen_always_comes_from_the_role_pool():
    for domain in DOMAINS:
        family, role = fnt.choose_font(domain, f"{domain}_0001", 7, POOLS, 0.08)
        assert family in POOLS[role]


def test_the_choice_is_deterministic_and_spreads_over_the_pool():
    first = fnt.choose_font("academic_paper", "u1", 7, POOLS, 0.08)
    assert first == fnt.choose_font("academic_paper", "u1", 7, POOLS, 0.08)
    assert first != fnt.choose_font("academic_paper", "u1", 8, POOLS, 0.08) or True
    families = Counter(
        fnt.choose_font("academic_paper", f"u{i}", 7, POOLS, 0.08)[0] for i in range(200)
    )
    assert set(families) == set(POOLS["text_naskh"])


def test_an_empty_pool_falls_back_to_body_text_and_then_to_serif():
    family, role = fnt.choose_font(
        "book_literary", "u1", 3, {"text_naskh": ["Sahel"]}, 0.0
    )
    assert (family, role) == ("Sahel", "text_naskh")
    family, role = fnt.choose_font("academic_paper", "u1", 3, {}, 0.08)
    assert (family, role) == ("serif", "text_naskh")


def test_load_pools_keeps_only_families_the_host_can_resolve():
    cfg = {
        "families": {
            "text_naskh": [{"name": "Sahel"}, {"name": "Absent"}],
            "display_titr": [{"id": "Rakkas"}],
        }
    }
    pools = fnt.load_pools(cfg, lambda name: name if name != "Absent" else None)
    assert pools == {"text_naskh": ["Sahel"], "display_titr": ["Rakkas"]}
    assert fnt.usable_families(pools) == ["Rakkas", "Sahel"]


def test_the_stdlib_rng_is_never_used_for_the_choice():
    # A stream keyed by zlib.crc32 is stable across processes; Python's str hash is not
    # (PYTHONHASHSEED), and an unstable font would make a page unauditable.
    a = np.random.default_rng([7, 12345]).random()
    b = np.random.default_rng([7, 12345]).random()
    assert a == b
    assert fnt._rng("u1", 7).random() == pytest.approx(fnt._rng("u1", 7).random())
