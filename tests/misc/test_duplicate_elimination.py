"""Tests for DefaultDuplicateElimination correctness and exact equivalence."""

import numpy as np
import pytest

from pymoo.core.duplicate import DefaultDuplicateElimination
from pymoo.core.population import Population


def _reference_is_duplicate(X, _X=None, eps=1e-16, init_dup=None):
    n = len(X)
    is_dup = np.zeros(n, dtype=bool) if init_dup is None else init_dup.copy()
    if n == 0:
        return is_dup

    de_ref = DefaultDuplicateElimination(epsilon=eps, func=lambda a: a)
    D = de_ref.calc_dist(X, _X)
    D[np.isnan(D)] = np.inf
    is_dup[np.any(D <= eps, axis=1)] = True
    return is_dup


@pytest.mark.parametrize("eps", [0.0, 1e-16, 0.05, 1.5, -1.0, np.inf])
def test_self_elimination_matches_reference(eps):
    rng = np.random.default_rng(42)
    u = rng.random((60, 12))
    dups = u[rng.integers(0, len(u), size=20)]
    X = np.vstack([u, dups])
    rng.shuffle(X)
    pop = Population.new("X", X)

    de = DefaultDuplicateElimination(epsilon=eps)
    got = de._do(pop, None, np.full(len(pop), False))
    expected = _reference_is_duplicate(X, None, eps)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("eps", [0.0, 1e-16, 0.25, 2.0, -0.5, np.inf])
def test_other_elimination_matches_reference(eps):
    rng = np.random.default_rng(7)
    base = rng.random((50, 10))
    X = np.vstack([base[:15], rng.random((35, 10))])
    _X = np.vstack([rng.random((20, 10)), base])
    pop = Population.new("X", X)
    other = Population.new("X", _X)

    de = DefaultDuplicateElimination(epsilon=eps)
    got = de._do(pop, other, np.full(len(pop), False))
    expected = _reference_is_duplicate(X, _X, eps)
    np.testing.assert_array_equal(got, expected)


def test_non_transitive_chain_small_and_large():
    de = DefaultDuplicateElimination(epsilon=1.0, func=lambda a: a)

    # Points spaced by 0.9 with eps=1.0: d(x_i, x_{i+1}) = 0.9 <= 1.0, so every i >= 1 is duplicate of i-1.
    chain_small = np.column_stack([np.arange(10) * 0.9, np.zeros(10)])
    got_small = de._do(chain_small, None, np.full(len(chain_small), False))
    np.testing.assert_array_equal(got_small, _reference_is_duplicate(chain_small, None, 1.0))

    # Chain with >512 points spaced by 1.8 with eps=1.0: exercises cover-ball branch with zero duplicates.
    chain_large = np.column_stack([np.arange(600) * 1.8, np.zeros(600)])
    got_large = de._do(chain_large, None, np.full(len(chain_large), False))
    np.testing.assert_array_equal(got_large, _reference_is_duplicate(chain_large, None, 1.0))


def test_large_unique_cluster_cover_ball():
    rng = np.random.default_rng(11)
    # All points within [0, 1e-17] -> diameter < 1e-15 -> all i >= 1 are duplicates of index 0.
    X = rng.random((600, 8)) * 1e-17
    de = DefaultDuplicateElimination(epsilon=1e-16, func=lambda a: a)
    got = de._do(X, None, np.full(len(X), False))
    expected = _reference_is_duplicate(X, None, 1e-16)
    np.testing.assert_array_equal(got, expected)
    assert not got[0]
    assert np.all(got[1:])


def test_non_finite_values_and_signed_zero():
    X = np.array(
        [
            [-0.0, 1.0],
            [0.0, 1.0],
            [np.nan, 1.0],
            [np.nan, 1.0],
            [np.inf, 1.0],
            [np.inf, 1.0],
            [-np.inf, 1.0],
        ]
    )
    pop = Population.new("X", X)

    for eps in [0.0, 1e-16]:
        got_self = DefaultDuplicateElimination(epsilon=eps)._do(pop, None, np.full(len(pop), False))
        np.testing.assert_array_equal(got_self, _reference_is_duplicate(X, None, eps))

        got_other = DefaultDuplicateElimination(epsilon=eps)._do(pop, pop, np.full(len(pop), False))
        np.testing.assert_array_equal(got_other, _reference_is_duplicate(X, X, eps))


def test_large_coordinate_offset_no_cancellation():
    rng = np.random.default_rng(99)
    X = 1e9 + rng.random((120, 40))
    X[10] = X[5]
    X[50] = X[5]
    de = DefaultDuplicateElimination(epsilon=1e-16, func=lambda a: a)
    got = de._do(X, None, np.full(len(X), False))
    np.testing.assert_array_equal(got, _reference_is_duplicate(X, None, 1e-16))
    assert not got[5]
    assert got[10] and got[50]


def test_preserves_existing_duplicate_flags_and_edge_shapes():
    de = DefaultDuplicateElimination(epsilon=1e-16, func=lambda a: a)
    X = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    init = np.array([False, True, False])
    got = de._do(X, None, init)
    np.testing.assert_array_equal(got, np.array([False, True, False]))

    # Empty and single-element inputs
    empty = Population.new("X", np.empty((0, 4)))
    assert len(DefaultDuplicateElimination().do(empty)) == 0
    got_empty_other = de._do(X, empty, np.full(len(X), False))
    assert not np.any(got_empty_other)

    # Zero-column features
    zero_d = np.empty((4, 0))
    np.testing.assert_array_equal(
        de._do(zero_d, None, np.full(4, False)),
        np.array([False, True, True, True]),
    )
    np.testing.assert_array_equal(
        de._do(zero_d, zero_d[:2], np.full(4, False)),
        np.array([True, True, True, True]),
    )


def test_subclass_calc_dist_override_respected():
    calls = []

    class CustomDistDupElim(DefaultDuplicateElimination):
        def calc_dist(self, pop, other=None):
            calls.append(len(pop))
            return super().calc_dist(pop, other)

    X = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    pop = Population.new("X", X)
    got = CustomDistDupElim(epsilon=1e-16)._do(pop, None, np.full(len(pop), False))
    assert calls == [3]
    np.testing.assert_array_equal(got, np.array([False, False, True]))


def test_do_return_indices_and_custom_func():
    rng = np.random.default_rng(123)
    X = rng.random((30, 5))
    X[5] = X[0]
    X[12] = X[2]
    F = rng.random((30, 2))
    F[7] = F[1]
    pop = Population.new("X", X, "F", F)

    de = DefaultDuplicateElimination()
    kept, no_dup, is_dup = de.do(pop, return_indices=True)
    assert len(kept) == 28
    assert is_dup == [5, 12]
    assert len(no_dup) == 28

    de_f = DefaultDuplicateElimination(func=lambda p: p.get("F"))
    kept_f = de_f.do(pop)
    assert len(kept_f) == 29
    assert kept_f[7] is pop[8]
