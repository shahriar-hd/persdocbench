"""Tests for the core-split allocation (D61).

The allocation exists because two margins must hold at once, and independent
per-domain rounding cannot satisfy both. These tests pin the two invariants, the
determinism of the selection rule, and the disjointness the sealed split depends on.
"""

from __future__ import annotations

from persdocbench.content.splits import (
    SPLIT_ORDER,
    allocate_split,
    cross_tab,
    select_units,
)

# The benchmark's own numbers: 12 domains at 94 pages, 4 at 93, splits 20/40/40.
QUOTAS = {f"d{i}": 94 for i in range(12)} | {f"a{i}": 93 for i in range(4)}
SHARES = {"dev": 0.20, "test_public": 0.40, "test_sealed": 0.40}


def test_both_margins_are_exact() -> None:
    alloc = allocate_split(QUOTAS, SHARES)
    assert {d: sum(alloc[d].values()) for d in alloc} == QUOTAS
    assert {s: sum(alloc[d][s] for d in alloc) for s in SPLIT_ORDER} == {
        "dev": 300,
        "test_public": 600,
        "test_sealed": 600,
    }


def test_a_quota_that_is_not_divisible_still_closes_both_margins() -> None:
    # 93 pages cannot be split 20/40/40 in integers; the matrix must still close.
    alloc = allocate_split({"x": 93, "y": 94, "z": 94}, SHARES)
    assert sum(alloc["x"].values()) == 93
    # total 281: dev 56.2 -> 56, public 112.4 -> 112, sealed 112.4 -> 112 sums to 280,
    # so the last split absorbs the odd page and the margin is still exact.
    assert {s: sum(alloc[d][s] for d in alloc) for s in SPLIT_ORDER} == {
        "dev": 56,
        "test_public": 112,
        "test_sealed": 113,
    }


def test_allocation_never_allocates_more_than_a_domain_has() -> None:
    alloc = allocate_split(QUOTAS, SHARES)
    for domain, cells in alloc.items():
        assert all(n >= 0 for n in cells.values())
        assert sum(cells.values()) <= QUOTAS[domain]


def test_allocation_is_deterministic() -> None:
    assert allocate_split(QUOTAS, SHARES) == allocate_split(QUOTAS, SHARES)


def test_selection_is_reproducible_and_seed_dependent() -> None:
    by_domain = {d: [f"{d}_{i:03d}" for i in range(quota)] for d, quota in QUOTAS.items()}
    alloc = allocate_split(QUOTAS, SHARES)
    first, pool_a = select_units(by_domain, alloc, seed=17)
    again, pool_b = select_units(by_domain, alloc, seed=17)
    other, _ = select_units(by_domain, alloc, seed=18)
    assert first == again
    assert pool_a == pool_b
    assert [r["unit_id"] for r in first] != [r["unit_id"] for r in other]


def test_selection_respects_the_allocation_and_its_domain_isolation() -> None:
    by_domain = {d: [f"{d}_{i:03d}" for i in range(quota)] for d, quota in QUOTAS.items()}
    alloc = allocate_split(QUOTAS, SHARES)
    rows, pool = select_units(by_domain, alloc, seed=17)
    assert cross_tab(rows) == alloc
    chosen = {r["unit_id"] for r in rows}
    assert len(chosen) == 1500
    # A unit is selected from its own domain only, and never appears twice.
    assert all(r["unit_id"].split("_")[0] == r["domain"] for r in rows)
    assert not chosen & set(pool)
    assert len(chosen) + len(pool) == sum(QUOTAS.values())


def test_a_quota_larger_than_the_pool_is_an_error_not_a_silent_short_split() -> None:
    try:
        select_units({"x": ["x_0"]}, {"x": {"dev": 2}}, seed=1)
    except ValueError as exc:
        assert "exceeds" in str(exc)
    else:  # pragma: no cover - the raise above is the expected path
        raise AssertionError("a short pool must raise")
