"""Tests for Dominator.calc_domination_matrix and calc_domination_matrix_loop."""

import numpy as np
import pytest

from pymoo.util.dominator import Dominator, get_relation


def _reference_domination_matrix(F, _F=None, epsilon=0.0):
    F_arr = np.asarray(F)
    R_arr = F_arr if _F is None else np.asarray(_F)
    n, m = F_arr.shape[0], R_arr.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.int64)

    L = np.repeat(F_arr, m, axis=0)
    R = np.tile(R_arr, (n, 1))
    smaller = np.reshape(np.any(L + epsilon < R, axis=1), (n, m))
    larger = np.reshape(np.any(L > R + epsilon, axis=1), (n, m))
    return np.logical_and(smaller, np.logical_not(larger)) * 1 + np.logical_and(larger, np.logical_not(smaller)) * -1


def _reference_domination_matrix_loop(F, G):
    n = F.shape[0]
    CV = np.sum(G * (G > 0).astype(float), axis=1)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = Dominator.get_relation(F[i, :], F[j, :], CV[i], CV[j])
            M[j, i] = -M[i, j]
    return M


@pytest.mark.parametrize("n_obj", [1, 2, 3, 5, 10])
@pytest.mark.parametrize("epsilon", [0.0, 0.05, -0.1])
def test_calc_domination_matrix_square_matches_reference(n_obj, epsilon):
    rng = np.random.default_rng(100 + n_obj)
    n = 150
    F = rng.random((n, n_obj))
    expected = _reference_domination_matrix(F, epsilon=epsilon)
    got = Dominator.calc_domination_matrix(F, epsilon=epsilon)
    assert got.dtype == expected.dtype
    assert got.shape == expected.shape
    np.testing.assert_array_equal(got, expected)
    # Verify antisymmetry
    np.testing.assert_array_equal(got, -got.T)
    np.testing.assert_array_equal(np.diag(got), 0)


@pytest.mark.parametrize(
    "n,m,n_obj,epsilon",
    [(0, 5, 3, 0.0), (5, 0, 3, 0.0), (10, 10, 0, 0.0), (73, 119, 4, 0.02), (64, 64, 3, -0.05), (130, 45, 2, 0.0)],
)
def test_calc_domination_matrix_rectangular_and_empty(n, m, n_obj, epsilon):
    rng = np.random.default_rng(7)
    F = rng.random((n, n_obj))
    _F = rng.random((m, n_obj))
    expected = _reference_domination_matrix(F, _F, epsilon=epsilon)
    got = Dominator.calc_domination_matrix(F, _F, epsilon=epsilon)
    assert got.dtype == expected.dtype
    assert got.shape == expected.shape
    np.testing.assert_array_equal(got, expected)


def test_calc_domination_matrix_ties_nans_and_degenerate():
    rng = np.random.default_rng(42)
    # Heavy ties across blocks (> block_size=64)
    F_ties = np.round(rng.random((140, 3)), 1)
    np.testing.assert_array_equal(
        Dominator.calc_domination_matrix(F_ties),
        _reference_domination_matrix(F_ties),
    )

    # All identical rows (dense non-zero ties + zero matrix)
    F_eq = np.ones((140, 4))
    np.testing.assert_array_equal(
        Dominator.calc_domination_matrix(F_eq),
        _reference_domination_matrix(F_eq),
    )

    # All identical rows with positive epsilon -> 1 strictly dominates only if eps < 0; with eps=0 all 0
    assert np.all(Dominator.calc_domination_matrix(F_eq, epsilon=0.0) == 0)
    # Single strictly dominating row against 150 dominated rows (tests dense block mirroring)
    F_dom = np.vstack([np.zeros((1, 3)), rng.uniform(1.0, 2.0, size=(150, 3))])
    got_dom = Dominator.calc_domination_matrix(F_dom)
    np.testing.assert_array_equal(got_dom, _reference_domination_matrix(F_dom))
    assert np.all(got_dom[0, 1:] == 1)
    assert np.all(got_dom[1:, 0] == -1)

    # Sparse Pareto-like front (> 128 rows, mixed sparse/dense blocks)
    F_pareto = rng.dirichlet(np.ones(3), size=180) + rng.uniform(0.0, 0.01, size=(180, 3))
    np.testing.assert_array_equal(
        Dominator.calc_domination_matrix(F_pareto),
        _reference_domination_matrix(F_pareto),
    )

    # NaN handling (both square and rectangular)
    F_nan = np.where(rng.random((90, 3)) < 0.1, np.nan, rng.random((90, 3)))
    np.testing.assert_array_equal(
        Dominator.calc_domination_matrix(F_nan),
        _reference_domination_matrix(F_nan),
    )
    R_nan = np.where(rng.random((75, 3)) < 0.1, np.nan, rng.random((75, 3)))
    np.testing.assert_array_equal(
        Dominator.calc_domination_matrix(F_nan, R_nan, epsilon=0.01),
        _reference_domination_matrix(F_nan, R_nan, epsilon=0.01),
    )


def test_calc_domination_matrix_loop_matches_reference():
    rng = np.random.default_rng(55)
    # Mixed feasible & infeasible with ties
    F = rng.random((60, 4))
    G = rng.uniform(-0.5, 0.5, size=(60, 2))
    np.testing.assert_array_equal(
        Dominator.calc_domination_matrix_loop(F, G),
        _reference_domination_matrix_loop(F, G),
    )

    # All feasible (zero constraint violation)
    G_zero = np.zeros((40, 2))
    np.testing.assert_array_equal(
        Dominator.calc_domination_matrix_loop(F[:40], G_zero),
        _reference_domination_matrix_loop(F[:40], G_zero),
    )

    # NaN in G and NaN in F
    G_nan = np.where(rng.random((30, 2)) < 0.2, np.nan, rng.uniform(-1.0, 1.0, size=(30, 2)))
    np.testing.assert_array_equal(
        Dominator.calc_domination_matrix_loop(F[:30], G_nan),
        _reference_domination_matrix_loop(F[:30], G_nan),
    )
    F_nan = np.where(rng.random((30, 3)) < 0.1, np.nan, rng.random((30, 3)))
    np.testing.assert_array_equal(
        Dominator.calc_domination_matrix_loop(F_nan, G[:30]),
        _reference_domination_matrix_loop(F_nan, G[:30]),
    )

    # Empty
    assert Dominator.calc_domination_matrix_loop(np.empty((0, 3)), np.empty((0, 1))).shape == (0, 0)


def test_get_relation():
    class _Ind:
        def __init__(self, F, cv=0.0):
            self.F = np.asarray(F, dtype=float)
            self.CV = np.asarray([cv], dtype=float)

    a = _Ind([1.0, 2.0], cv=0.0)
    b = _Ind([2.0, 3.0], cv=0.0)
    c = _Ind([0.5, 5.0], cv=0.0)
    d = _Ind([0.0, 0.0], cv=1.0)
    assert get_relation(a, b) == 1
    assert get_relation(a, c) == 0
    assert get_relation(a, d) == 1
