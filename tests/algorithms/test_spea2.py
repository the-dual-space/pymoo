"""Tests for SPEA2 survival, incremental truncation, and binary tournament selection."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from pymoo.algorithms.moo.spea2 import (
    SPEA2,
    SPEA2Survival,
    _truncation_candidate,
    _truncate_survivors,
    spea_binary_tournament,
)
from pymoo.core.population import Population
from pymoo.optimize import minimize
from pymoo.problems.multi import ZDT1


class NoConstraintsProblem:
    def has_constraints(self):
        return False


class ConstrainedProblem:
    def has_constraints(self):
        return True


def _ref_truncate(dists, survivors, n_survive):
    survivors = list(survivors)
    while len(survivors) > n_survive:
        i = _truncation_candidate(dists, survivors)
        survivors = [survivors[j] for j in range(len(survivors)) if j != i]
    return survivors


def test_spea2_truncation_keeps_extreme_solutions():
    F = np.array(
        [
            [2.0, 0.0],
            [1.0, 1.0],
            [0.0, 2.0],
        ]
    )

    pop = Population.new(F=F)
    survival = SPEA2Survival()
    survivors = survival.do(NoConstraintsProblem(), pop, n_survive=2)

    np.testing.assert_array_equal(
        survivors.get("F"),
        np.array(
            [
                [2.0, 0.0],
                [0.0, 2.0],
            ]
        ),
    )


def test_spea2_truncation_preserves_extremes_after_multiple_removals():
    F = np.array(
        [
            [3.0, 0.0],
            [2.0, 1.0],
            [1.0, 2.0],
            [0.0, 3.0],
        ]
    )

    pop = Population.new(F=F)
    survival = SPEA2Survival()
    survivors = survival.do(NoConstraintsProblem(), pop, n_survive=2)

    np.testing.assert_array_equal(
        survivors.get("F"),
        np.array(
            [
                [3.0, 0.0],
                [0.0, 3.0],
            ]
        ),
    )


@pytest.mark.parametrize(
    "F,n_survive",
    [
        (np.column_stack([t := np.linspace(0.0, 1.0, 40), 1.0 - t]), 10),
        (np.column_stack([np.repeat(np.arange(6.0), 6), np.tile(np.arange(6.0), 6)]) * 0.2, 10),
        (np.column_stack([np.repeat(np.arange(10.0), 10), np.tile(np.arange(10.0), 10)]), 15),
        (np.repeat(np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0], [0.25, 0.75]]), 4, axis=0), 5),
        (np.ones((20, 2)), 4),
        (np.array([[0.0, 1.0], [1.0, 0.0]]), 1),
        (np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]), 0),
    ],
)
def test_incremental_truncation_matches_reference_exact(F, n_survive):
    D = cdist(F, F, "euclidean")
    np.fill_diagonal(D, np.inf)
    survivors = np.arange(len(F), dtype=np.intp)

    expected = _ref_truncate(D, survivors, n_survive)
    got = _truncate_survivors(D, survivors, n_survive)
    np.testing.assert_array_equal(got, expected)


def test_spea2_normalize_degenerate_objectives_no_nan():
    F_const_obj = np.column_stack([np.linspace(0.0, 1.0, 12), np.ones(12)])
    pop = Population.new(F=F_const_obj)
    survival = SPEA2Survival(normalize=True)
    survivors = survival.do(NoConstraintsProblem(), pop, n_survive=6)

    assert len(survivors) == 6
    assert not np.isnan(pop.get("SPEA_F")).any()
    assert not np.isnan(pop.get("SPEA_D")).any()

    # All-equal population (ideal == nadir on every objective)
    pop_eq = Population.new(F=np.full((8, 3), 5.0))
    survival_eq = SPEA2Survival(normalize=True)
    survivors_eq = survival_eq.do(NoConstraintsProblem(), pop_eq, n_survive=4)
    assert len(survivors_eq) == 4
    assert not np.isnan(pop_eq.get("SPEA_F")).any()

    # Single-point population
    pop_one = Population.new(F=np.array([[1.0, 2.0]]))
    survival_one = SPEA2Survival(normalize=True)
    survivors_one = survival_one.do(NoConstraintsProblem(), pop_one, n_survive=1)
    assert len(survivors_one) == 1
    assert not np.isnan(pop_one.get("SPEA_F")).any()


def test_spea2_normalize_empty_nondominated_does_not_crash():
    # NaN objectives cause Dominator matrix to have no all-non-negative row
    F = np.array([[np.nan, 1.0], [0.5, np.nan]])
    pop = Population.new(F=F)
    survival = SPEA2Survival(normalize=True)
    survivors = survival.do(NoConstraintsProblem(), pop, n_survive=2)
    assert len(survivors) == 2


def test_spea_binary_tournament_exact_equivalence_and_constraints():
    rng = np.random.default_rng(17)
    n = 80
    cv = np.where(rng.random((n, 1)) < 0.6, 0.0, rng.integers(1, 4, size=(n, 1)) * 0.5)
    spea_f = rng.random(n)
    spea_f[0] = -1.0
    spea_f[1] = -1.0
    pop = Population.new(F=rng.random((n, 2)), CV=cv, SPEA_F=spea_f)
    P = rng.integers(0, n, size=(n, 2))

    # Reference loop
    S_ref = np.empty(n, dtype=int)
    rs_ref = np.random.default_rng(123)
    for i in range(n):
        a, b = int(P[i, 0]), int(P[i, 1])
        if cv[a, 0] > 0.0 or cv[b, 0] > 0.0:
            va, vb = cv[a, 0], cv[b, 0]
        else:
            va, vb = pop[a].get("SPEA_F"), pop[b].get("SPEA_F")
        if va < vb:
            S_ref[i] = a
        elif vb < va:
            S_ref[i] = b
        else:
            S_ref[i] = rs_ref.choice([a, b])

    rs_got = np.random.default_rng(123)
    S_got = spea_binary_tournament(pop, P, ConstrainedProblem(), random_state=rs_got)
    np.testing.assert_array_equal(S_got[:, 0], S_ref)
    # Exact RNG stream parity after tie-breaking
    assert rs_ref.integers(0, 10000) == rs_got.integers(0, 10000)

    # Unconstrained path skips CV cleanly
    pop_u = Population.new(F=rng.random((n, 2)), SPEA_F=spea_f)
    S_u = spea_binary_tournament(pop_u, P, NoConstraintsProblem(), random_state=np.random.default_rng(1))
    assert S_u.shape == (n, 1)

    # Empty tournament and non-binary guard
    assert spea_binary_tournament(pop_u, np.empty((0, 2), dtype=int), None).shape == (0, 1)
    with pytest.raises(ValueError, match="binary tournament"):
        spea_binary_tournament(pop_u, np.zeros((2, 3), dtype=int), None)


def test_spea2_end_to_end_deterministic():
    res1 = minimize(ZDT1(), SPEA2(pop_size=20), ("n_gen", 5), seed=7, verbose=False)
    res2 = minimize(ZDT1(), SPEA2(pop_size=20), ("n_gen", 5), seed=7, verbose=False)
    np.testing.assert_array_equal(res1.F, res2.F)
