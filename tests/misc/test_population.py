"""Tests for Population container operations."""

from copy import deepcopy

import pytest

from pymoo.core.individual import Individual
from pymoo.core.population import Population

import numpy as np


def test_init():
    pop = Population.empty(100)
    assert len(pop) == 100

    pop = Population([Individual() for _ in range(50)])
    assert len(pop) == 50


def test_copy():
    a = Population.new(X=np.random.random((100, 2)))
    b = deepcopy(a)
    b[0].X[:] = -1

    assert a[0] != b[0]
    assert np.all(a[0].X != b[0].X)


def test_has_method():
    pop = Population.empty(100)
    assert pop.has("X")
    assert not pop.has("opt")

    pop[:-1].set("opt", False)
    assert not pop.has("opt")

    pop[-1].set("opt", True)
    assert pop.has("opt")


def test_get_and_set_exact_semantics_and_view_isolation():
    rng = np.random.default_rng(42)
    n = 40
    X = rng.random((n, 5))
    F = rng.random((n, 3))
    G = rng.uniform(-1.0, 1.0, size=(n, 2))
    ranks = rng.integers(0, 5, size=n)
    cd = rng.random(n)

    pop = Population.new("X", X, "F", F, "G", G, "rank", ranks, "crowding", cd)

    # Mutating original input array must not affect stored individual arrays (#455)
    X_orig = X.copy()
    X[0, 0] = -999.0
    np.testing.assert_array_equal(pop.get("X")[0], X_orig[0])

    # Single and multi-key get (to_numpy=True and False)
    np.testing.assert_array_equal(pop.get("X"), X_orig)
    np.testing.assert_array_equal(pop.get("rank"), ranks)
    F_g, X_g, CV_g, rank_g, cd_g, FEAS_g = pop.get("F", "X", "CV", "rank", "crowding", "FEAS")
    np.testing.assert_array_equal(F_g, F)
    np.testing.assert_array_equal(X_g, X_orig)
    assert CV_g.shape == (n, 1)
    np.testing.assert_array_equal(rank_g, ranks)
    np.testing.assert_array_equal(cd_g, cd)
    np.testing.assert_array_equal(FEAS_g, pop.get("FEAS"))

    # Missing custom key returns None per individual
    missing = pop.get("does_not_exist")
    assert len(missing) == n
    assert all(v is None for v in missing)

    # to_numpy=False returns Python lists
    r_list, c_list = pop.get("rank", "crowding", to_numpy=False)
    assert isinstance(r_list, list) and isinstance(c_list, list)
    assert r_list == list(ranks)

    # Empty population and zero-arg get
    assert pop.get() == ()
    empty = Population.empty(0)
    assert len(empty.get("X")) == 0
    assert empty.has("X")


def test_get_and_set_with_custom_individual_subclass():
    class CustomIndividual(Individual):
        def get(self, *keys, **kwargs):
            if keys == ("tag",):
                return "custom-tag"
            return super().get(*keys, **kwargs)

        def set(self, key, value):
            super().set(f"custom_{key}", value)
            return self

    inds = [CustomIndividual(X=np.array([float(i)])) for i in range(6)]
    pop = Population(inds)
    np.testing.assert_array_equal(pop.get("tag"), np.full(6, "custom-tag"))

    pop.set("score", np.arange(6, dtype=float))
    assert all(ind.get("custom_score") == float(i) for i, ind in enumerate(pop))

    # Read-only property still raises AttributeError on set
    std_pop = Population.new("X", np.ones((3, 2)))
    with pytest.raises(AttributeError):
        std_pop.set("FEAS", np.ones(3))
