"""Check the shared storage planner against exhaustive ancestor-closed sets."""

from fractions import Fraction
from itertools import product
from random import Random

import pytest

from lore.core.kv_branch_store import solve_tree_lagrangian


def _max_density(root, parents, gains, sizes):
    descendants = [root]
    for parent in descendants:
        descendants.extend(i for i, p in enumerate(parents) if p == parent)
    best = Fraction(0)
    for mask in product((False, True), repeat=len(descendants) - 1):
        selected = {root} | {i for i, use in zip(descendants[1:], mask, strict=True) if use}
        if any(i != root and parents[i] not in selected for i in selected):
            continue
        benefit = sum(gains[i] for i in selected)
        size = sum(sizes[i] for i in selected)
        best = max(best, Fraction(benefit, size))
    return float(best)


def test_roots_match_exhaustive_subset_ratios_and_respect_dependencies():
    rng = Random(42)
    for _ in range(200):
        n = rng.randrange(1, 10)
        permutation = rng.sample(range(n), n)
        parents = [None] * n
        for j, v in enumerate(permutation[1:], 1):
            if rng.random() < 0.8:
                parents[v] = rng.choice(permutation[:j])
        gains = [rng.randint(-20, 30) for _ in range(n)]
        sizes = [rng.randint(1, 8) for _ in range(n)]
        roots, effective, bundles = solve_tree_lagrangian(parents, gains, sizes)
        expected = [_max_density(v, parents, gains, sizes) for v in range(n)]
        assert roots == pytest.approx(expected, rel=1e-12, abs=1e-15)
        for v in permutation:
            if parents[v] is not None:
                expected[v] = min(expected[v], expected[parents[v]])
        assert effective == pytest.approx(expected, rel=1e-12, abs=1e-15)
        seen = set()
        for bundle in bundles:
            for v in bundle.node_ids:
                assert v not in seen and (parents[v] is None or parents[v] in seen)
                assert bundle.density == pytest.approx(effective[v])
                seen.add(v)
        assert seen == {i for i, lam in enumerate(expected) if lam > 0}


def test_equal_density_chain_needs_no_recursion_or_subtree_copies():
    n = 10_000
    roots, effective, bundles = solve_tree_lagrangian(
        [None, *range(n - 1)], [1] * n, [2] * n
    )
    assert roots == effective == [0.5] * n
    assert len(bundles) == 1 and bundles[0].node_ids == list(range(n))


def test_zero_and_negative_parent_gains_can_join_a_profitable_child():
    roots, effective, bundles = solve_tree_lagrangian([None, 0, 0, 1], [-3, 0, -5, 12], [1] * 4)
    assert roots == [3, 6, 0, 12]
    assert effective == [3, 3, 0, 3]
    assert len(bundles) == 1 and bundles[0].node_ids == [0, 1, 3]
