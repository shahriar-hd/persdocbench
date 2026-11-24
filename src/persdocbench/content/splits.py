"""Split allocation for the benchmark core (package code, CI-testable).

The benchmark fixes two things at once and they have to agree:

* **per-domain quotas** — ``benchmark_v1.yaml`` ``domains:`` gives every domain its
  page count (94 pages for twelve domains, 93 for the four administrative ones), and
  D2 makes the domain weights equal, so the domain counts are binding;
* **split sizes** — ``splits:`` gives dev 0.20 / test_public 0.40 / test_sealed 0.40 of
  the same 1,500 pages.

Allocating each domain independently cannot satisfy both: 20 % of 93 is not an integer.
This module allocates a whole matrix at once, so that every domain gets its exact quota
*and* every split gets its exact size, and it records which cell lost the rounding.

Unit selection is deterministic and seeded with ``zlib.crc32`` over
``seed|domain|unit_id`` — the same rule the renderer uses for fonts and figures, and
never ``hash()``, which is randomised per process and would make a split unreproducible.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

SPLIT_ORDER: tuple[str, ...] = ("dev", "test_public", "test_sealed")
SEALED_SPLIT = "test_sealed"


def crc32_rank(*parts: object) -> int:
    """Stable rank of a tuple of values; the seed is part of the caller's parts."""
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8"))


def _targets(quotas: Mapping[str, int], shares: Mapping[str, float]) -> dict[str, int]:
    total = sum(quotas.values())
    targets: dict[str, int] = {}
    for split in SPLIT_ORDER:
        share = float(shares.get(split, 0.0))
        targets[split] = round(total * share)
    if sum(targets.values()) != total:
        # The shares are the benchmark's; make the last split absorb the residue rather
        # than emitting a matrix that does not add up.
        targets[SPLIT_ORDER[-1]] += total - sum(targets.values())
    return targets


def allocate_split(
    quotas: Mapping[str, int], shares: Mapping[str, float]
) -> dict[str, dict[str, int]]:
    """Allocate ``quotas`` across splits so both margins are exact.

    Returns ``{domain: {split: n}}``; ``sum(alloc[d].values()) == quotas[d]`` for every
    domain and ``sum(alloc[d][s] for d in quotas) == target[s]`` for every split.
    """
    targets = _targets(quotas, shares)
    domains = sorted(quotas)
    alloc: dict[str, dict[str, int]] = {
        d: {s: int(quotas[d] * float(shares.get(s, 0.0))) for s in SPLIT_ORDER}
        for d in domains
    }
    # No residue is forced onto a split here: every cell is floored, so the shortfall is
    # per split (``deficit``) and the free capacity is per domain (``leftover``). Their
    # sums are equal by construction, and the two passes below always close the matrix.
    leftover = {d: quotas[d] - sum(alloc[d].values()) for d in domains}
    deficit = {s: targets[s] - sum(alloc[d][s] for d in domains) for s in SPLIT_ORDER}

    # First pass: hand each spare unit to the split that is short, in order of how much
    # rounding the (domain, split) cell gave up.
    tickets = sorted(
        (
            (
                quotas[d] * float(shares.get(s, 0.0))
                - int(quotas[d] * float(shares.get(s, 0.0))),
                d,
                s,
            )
            for d in domains
            for s in SPLIT_ORDER
        ),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    for _, d, s in tickets:
        if deficit[s] > 0 and leftover[d] > 0:
            alloc[d][s] += 1
            leftover[d] -= 1
            deficit[s] -= 1

    # Second pass: pair whatever is still short with whatever still has room.
    for _ in range(sum(deficit.values()) + 1):
        need = [s for s in SPLIT_ORDER if deficit[s] > 0]
        room = [d for d in domains if leftover[d] > 0]
        if not need or not room:
            break
        d = max(room, key=lambda x: (leftover[x], x))
        s = max(need, key=lambda x: (deficit[x], x))
        alloc[d][s] += 1
        leftover[d] -= 1
        deficit[s] -= 1

    if any(deficit.values()) or any(leftover.values()):
        raise ValueError(
            f"split allocation does not close: deficit={deficit} leftover={leftover}"
        )
    return alloc


def _rank_key(seed: int, domain: str) -> Callable[[str], int]:
    """Sort key binding the seed and domain; a closure keeps mypy able to infer it."""

    def key(unit_id: str) -> int:
        return crc32_rank(seed, domain, unit_id)

    return key


def select_units(
    by_domain: Mapping[str, Sequence[str]],
    allocation: Mapping[str, Mapping[str, int]],
    *,
    seed: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Pick the units each domain contributes to each split.

    Returns ``(rows, unchosen)`` where ``rows`` carry ``unit_id``/``domain``/``split``/
    ``rank`` and ``unchosen`` is every unit left over (the fine-tuning/dev pool), so the
    caller can prove the two sets are disjoint.
    """
    rows: list[dict[str, Any]] = []
    unchosen: list[str] = []
    for domain in sorted(by_domain):
        wanted = allocation.get(domain) or {}
        total = sum(int(wanted.get(s, 0) or 0) for s in SPLIT_ORDER)
        ranked = sorted(by_domain[domain], key=_rank_key(seed, domain))
        if total > len(ranked):
            raise ValueError(
                f"{domain}: quota {total} exceeds the {len(ranked)} available units"
            )
        cursor = 0
        for split in SPLIT_ORDER:
            take = int(wanted.get(split, 0) or 0)
            for offset, unit_id in enumerate(ranked[cursor : cursor + take]):
                rows.append(
                    {
                        "unit_id": unit_id,
                        "domain": domain,
                        "split": split,
                        "rank": cursor + offset,
                    }
                )
            cursor += take
        unchosen.extend(ranked[cursor:])
    return rows, unchosen


def cross_tab(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """``{domain: {split: n}}`` from selection rows, for target-vs-realised checks."""
    table: dict[str, dict[str, int]] = {}
    for row in rows:
        domain = str(row["domain"])
        split = str(row["split"])
        bucket = table.setdefault(domain, {})
        bucket[split] = bucket.get(split, 0) + 1
    return table
