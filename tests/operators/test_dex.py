"""Unit tests for differential evolution crossover and mutation operators."""

import numpy as np
import pytest

from pymoo.core.problem import Problem
from pymoo.core.population import Population
from pymoo.operators.crossover.dex import DEM, DEX, de_differential


def _make_pop(n_matings=4, n_diffs=1, n_var=4, seed=0):
    rng = np.random.default_rng(seed)
    n_parents = 1 + 2 * n_diffs
    X = rng.uniform(0.0, 1.0, size=(n_matings * n_parents, n_var))
    pop = Population.new("X", X)
    parents = np.arange(n_matings * n_parents).reshape(n_matings, n_parents)
    return pop, parents, X[parents].swapaxes(0, 1)


def test_de_differential_multidiff_vector_dither_does_not_mutate_base_F():
    rng = np.random.default_rng(7)
    n_matings, n_var, n_diffs = 64, 5, 3
    X = rng.uniform(-2.0, 2.0, size=(1 + 2 * n_diffs, n_matings, n_var))
    F_base = np.linspace(0.1, 0.7, n_matings)
    gamma = 0.01

    # Replicate exact RNG draws to verify each differential pair uses F_base independently.
    ref_rng = np.random.default_rng(123)
    expected_diffs = np.zeros((n_matings, n_var))
    for i, j in ((1, 2), (3, 4), (5, 6)):
        F_pair = F_base + ref_rng.random(n_matings) * (1.0 - F_base)
        F_pair = F_pair * (1.0 + gamma * (ref_rng.random(n_matings) - 0.5))
        expected_diffs += F_pair[:, None] * (X[i] - X[j])
    expected_Xp = X[0] + expected_diffs

    Xp, diffs = de_differential(
        X,
        F=F_base,
        dither="vector",
        jitter=True,
        gamma=gamma,
        return_differentials=True,
        random_state=np.random.default_rng(123),
    )

    np.testing.assert_allclose(diffs, expected_diffs, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(Xp, expected_Xp, rtol=1e-14, atol=1e-14)


def test_de_differential_multidiff_scalar_dither_independent_per_pair():
    rng = np.random.default_rng(11)
    n_matings, n_var = 32, 3
    X = rng.uniform(-1.0, 1.0, size=(5, n_matings, n_var))  # n_diffs = 2
    F_base = 0.25

    ref_rng = np.random.default_rng(99)
    f1 = F_base + ref_rng.random() * (1.0 - F_base)
    expected = f1 * (X[1] - X[2])
    f2 = F_base + ref_rng.random() * (1.0 - F_base)
    expected = expected + f2 * (X[3] - X[4])

    _, diffs = de_differential(
        X,
        F=F_base,
        dither="scalar",
        jitter=False,
        return_differentials=True,
        random_state=np.random.default_rng(99),
    )
    np.testing.assert_allclose(diffs, expected, rtol=1e-14, atol=1e-14)


def test_de_differential_multidiff_jitter_independent_per_pair():
    n_matings, n_var = 40, 4
    # n_diffs = 3: set X[2k-1] - X[2k] = 1 so diffs equals the sum of pair weights.
    X = np.zeros((7, n_matings, n_var))
    X[1::2] = 1.0
    gamma = 0.2

    ref_rng = np.random.default_rng(55)
    expected_weights = np.zeros(n_matings)
    for _ in range(3):
        expected_weights += 0.5 * (1.0 + gamma * (ref_rng.random(n_matings) - 0.5))

    _, diffs = de_differential(
        X,
        F=0.5,
        dither=None,
        jitter=True,
        gamma=gamma,
        return_differentials=True,
        random_state=np.random.default_rng(55),
    )
    np.testing.assert_allclose(diffs[:, 0], expected_weights, rtol=1e-14, atol=1e-14)


def test_de_differential_invalid_dither_raises():
    X = np.zeros((3, 4, 2))
    with pytest.raises(ValueError, match="Unknown dither"):
        de_differential(X, F=0.5, dither="invalid", random_state=np.random.default_rng(0))


def test_de_differential_empty_matings():
    X = np.zeros((3, 0, 4))
    Xp, diffs = de_differential(X, F=0.5, dither="vector", jitter=True, return_differentials=True)
    assert Xp.shape == (0, 4)
    assert diffs.shape == (0, 4)


@pytest.mark.parametrize(
    "dither,jitter",
    [
        ("vector", False),
        ("scalar", False),
        (None, True),
        ("vector", True),
    ],
)
@pytest.mark.parametrize("variant", ["bin", "exp"])
def test_dex_forwards_dither_and_jitter(dither, jitter, variant):
    prob_unbounded = Problem(n_var=4)
    pop, parents, X = _make_pop(n_matings=20, n_diffs=2, n_var=4, seed=3)

    baseline = (
        DEX(F=0.5, CR=1.0, variant=variant, dither=None, jitter=False, n_diffs=2)
        .do(prob_unbounded, pop, parents, random_state=np.random.default_rng(42))
        .get("X")
    )
    actual = (
        DEX(F=0.5, CR=1.0, variant=variant, dither=dither, jitter=jitter, n_diffs=2)
        .do(prob_unbounded, pop, parents, random_state=np.random.default_rng(42))
        .get("X")
    )

    expected = de_differential(
        X,
        F=0.5,
        dither=dither,
        jitter=jitter,
        random_state=np.random.default_rng(42),
    )
    assert not np.array_equal(baseline, actual)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)

    # Bounded problem keeps offspring within bounds
    prob_bounded = Problem(n_var=4, xl=np.zeros(4), xu=np.ones(4))
    bounded = (
        DEX(F=0.5, CR=0.7, variant=variant, dither=dither, jitter=jitter, n_diffs=2)
        .do(prob_bounded, pop, parents, random_state=np.random.default_rng(42))
        .get("X")
    )
    assert np.all(bounded >= prob_bounded.xl) and np.all(bounded <= prob_bounded.xu)


def test_dex_retry_preserves_explicit_scalar_and_array_F(monkeypatch):
    import pymoo.operators.crossover.dex as dex_mod

    prob = Problem(n_var=2, xl=np.zeros(2), xu=np.ones(2))
    # mating 0: 0 + F*(0 - 1) = -F (out of bounds for F > 0)
    # mating 1: 1 + F*(1 - 0) = 1 + F (out of bounds for F > 0)
    X_pop = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [0.0, 0.0],
        ]
    )
    pop = Population.new("X", X_pop)
    parents = np.array([[0, 1, 2], [3, 4, 5]])

    orig = dex_mod.de_differential
    calls = []

    def spy(X, F, dither=None, jitter=True, gamma=0.0001, return_differentials=False, random_state=None):
        calls.append((X.shape[1], np.array(F, dtype=float), dither, jitter))
        return orig(
            X,
            F,
            dither=dither,
            jitter=jitter,
            gamma=gamma,
            return_differentials=return_differentials,
            random_state=random_state,
        )

    monkeypatch.setattr(dex_mod, "de_differential", spy)

    # 1. Scalar explicit F is preserved on retry, along with dither and jitter
    off_scalar = (
        DEX(F=1.5, CR=1.0, dither="vector", jitter=True, n_iter=1)
        .do(prob, pop, parents, random_state=np.random.default_rng(7))
        .get("X")
    )
    assert np.all(off_scalar >= prob.xl) and np.all(off_scalar <= prob.xu)
    assert len(calls) == 2
    np.testing.assert_allclose(calls[0][1], [1.5, 1.5])
    np.testing.assert_allclose(calls[1][1], [1.5, 1.5])
    assert calls[0][2:] == ("vector", True)
    assert calls[1][2:] == ("vector", True)

    # 2. Per-mating array F preserves exact slice F[m] on retry
    calls.clear()
    off_arr = (
        DEX(F=np.array([-0.2, 1.5]), CR=1.0, dither=None, jitter=False, n_iter=1)
        .do(prob, pop, parents, random_state=np.random.default_rng(7))
        .get("X")
    )
    np.testing.assert_allclose(off_arr[0], [0.2, 0.2], atol=1e-14)
    assert np.all(off_arr[1] >= prob.xl) and np.all(off_arr[1] <= prob.xu)
    assert len(calls) == 2
    np.testing.assert_allclose(calls[0][1], [-0.2, 1.5])
    np.testing.assert_allclose(calls[1][1], [1.5])

    # 3. When all donors are already within bounds, retry loop skips empty de_differential call
    calls.clear()
    DEX(F=np.array([-0.2, -0.2]), CR=1.0, n_iter=2).do(prob, pop, parents, random_state=np.random.default_rng(7))
    assert len(calls) == 1


def test_dex_and_dem_default_random_state_and_invalid_variant():
    prob = Problem(n_var=4, xl=np.zeros(4), xu=np.ones(4))
    pop, parents, _ = _make_pop(n_matings=4, n_diffs=1, n_var=4, seed=1)

    # Direct .do() calls without random_state must succeed (matching Crossover.do)
    off_dex = DEX().do(prob, pop, parents)
    assert off_dex.get("X").shape == (4, 4)

    off_dem = DEM().do(prob, pop, parents)
    assert off_dem.get("X").shape == (4, 4)

    # Reproducibility with explicit random_state
    off_dem_1 = DEM().do(prob, pop, parents, random_state=np.random.default_rng(5)).get("X")
    off_dem_2 = DEM().do(prob, pop, parents, random_state=np.random.default_rng(5)).get("X")
    np.testing.assert_array_equal(off_dem_1, off_dem_2)

    # Invalid DEX variant raises ValueError
    with pytest.raises(ValueError, match="Unknown variant"):
        DEX(variant="bad").do(prob, pop, parents, random_state=np.random.default_rng(0))


def test_dem_zero_d_array_F_and_multidiff():
    prob = Problem(n_var=3)
    pop, parents, X = _make_pop(n_matings=5, n_diffs=2, n_var=3, seed=2)

    # 0-d numpy array F should behave like scalar F, not fail on indexing
    off_scalar = (
        DEM(F=0.4, gamma=None, n_diffs=2).do(prob, pop, parents, random_state=np.random.default_rng(1)).get("X")
    )
    off_0d = (
        DEM(F=np.array(0.4), gamma=None, n_diffs=2)
        .do(prob, pop, parents, random_state=np.random.default_rng(1))
        .get("X")
    )
    expected = X[0] + 0.4 * (X[1] - X[2]) + 0.4 * (X[3] - X[4])
    np.testing.assert_allclose(off_scalar, expected, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(off_0d, expected, rtol=1e-14, atol=1e-14)
