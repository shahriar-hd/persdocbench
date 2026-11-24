"""Which typeface a page is rendered in, and why that choice is policy.

A Persian page is rendered in a *named* family drawn from a role pool, not in a
placeholder. Two rules from ``fonts_v1.yaml`` and ``register_v1.yaml`` are enforced
here rather than in the renderer, so they can be tested without WeasyPrint:

1. **Handwriting is a capture mode, not a font.** ``handwriting_like`` families exist
   in the inventory for *review* material, but a page in any digital condition
   (P0/P1a/P1b) is never set in one: a simulated handwriting *font* would produce a
   page whose ground truth claims a hand wrote it. Handwritten pages come from real
   writers on paper (P2), so :func:`role_for` never returns ``handwriting_like``.
2. **Nastaliq is capped.** A nastaliq face is the right choice for a small share of
   literary pages and the wrong choice for a form, an invoice or a manual, so it is
   offered only to ``book_literary`` and only for the configured page share.

Everything here is deterministic given ``(unit_id, seed)``: the same unit renders in
the same family on every machine, which is what makes a page auditable.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

#: Roles a *digital* page may be set in. ``handwriting_like`` is absent on purpose.
DIGITAL_ROLES = ("text_naskh", "display_titr", "nastaliq", "monospace")

#: Domains whose page is display copy rather than body prose.
DISPLAY_DOMAINS = frozenset({"poster", "manga", "magazine_article"})

#: Domain that may be set in nastaliq (poetry and classical prose).
LITERARY_DOMAIN = "book_literary"

#: Share of display domains that get a titr (display) face instead of body naskh.
DISPLAY_SHARE = 0.45

#: Fallback role when a domain's preferred pool is empty on this host.
FALLBACK_ROLE = "text_naskh"


def _rng(unit_id: str, seed: int) -> np.random.Generator:
    """A stream keyed by ``(unit_id, seed)`` — never Python's salted ``hash()``."""
    tag = zlib.crc32(f"font|{unit_id}".encode())
    return np.random.default_rng([int(seed), tag])


def role_for(domain: str, draw: float, nastaliq_cap: float) -> str:
    """Map a domain and a draw in ``[0, 1)`` to a typographic role."""
    if domain == LITERARY_DOMAIN and draw < nastaliq_cap:
        return "nastaliq"
    if domain in DISPLAY_DOMAINS and draw < DISPLAY_SHARE:
        return "display_titr"
    return "text_naskh"


def load_pools(
    fonts_cfg: Mapping[str, Any],
    resolve: Callable[[str], str | None],
) -> dict[str, list[str]]:
    """Named families per role, keeping only those ``resolve`` can find on this host.

    ``fonts_v1.yaml`` groups *family entries* by role; a family whose file is absent is
    dropped from the pool instead of being named on a page and silently substituted by
    fontconfig (which would make the recipe disagree with the pixels).
    """
    pools: dict[str, list[str]] = {}
    for role, entries in (fonts_cfg.get("families") or {}).items():
        names = [
            str(entry.get("name") or entry.get("id"))
            for entry in entries
            if isinstance(entry, Mapping)
        ]
        pools[str(role)] = sorted(name for name in names if resolve(name))
    return pools


def usable_families(pools: Mapping[str, list[str]]) -> list[str]:
    """Every resolvable family, across all roles."""
    return sorted({name for pool in pools.values() for name in pool})


def choose_font(
    domain: str,
    unit_id: str,
    seed: int,
    pools: Mapping[str, list[str]],
    nastaliq_cap: float,
) -> tuple[str, str]:
    """Return ``(family, role)`` for one unit; never a placeholder when a pool exists."""
    rng = _rng(unit_id, seed)
    role = role_for(domain, float(rng.random()), nastaliq_cap)
    pool = list(pools.get(role) or pools.get(FALLBACK_ROLE) or [])
    if not pool:
        return "serif", role
    return pool[int(rng.integers(0, len(pool)))], role
