"""Tests for MOEA/D and ParallelMOEA/D performance paths, decomposition equivalence, and bug fixes."""

import numpy as np
import pytest

from pymoo.algorithms.moo.moead import (
    MOEAD,
    NeighborhoodSelection,
    ParallelMOEAD,
    _pm_single,
    _sbx_single_pair,
)
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.decomposition.aasf import AASF
from pymoo.decomposition.asf import ASF
from pymoo.decomposition.pbi import PBI
from pymoo.decomposition.tchebicheff import Tchebicheff
from pymoo.decomposition.weighted_sum import WeightedSum
from pymoo.indicators.igd import IGD
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from pymoo.util.ref_dirs import get_reference_directions


class _ClampRepair(Repair):
    def _do(self, problem, X, **kwargs):
        return np.clip(X, problem.xl, problem.xu)


@pytest.mark.parametrize("decomp_cls", [Tchebicheff, PBI, WeightedSum, ASF, lambda: AASF(beta=0.1)])
def test_moead_replace_exact_equivalence_with_decomposition(decomp_cls):
    rng = np.random.default_rng(17)
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=8)
    n_pop, n_obj = len(ref_dirs), 3

    class _DummyMO3(Problem):
        def __init__(self):
            super().__init__(n_var=6, n_obj=3, xl=np.zeros(6), xu=np.ones(6))

        def _evaluate(self, X, out, *args, **kwargs):
            out["F"] = np.column_stack([X[:, 0], X[:, 1], X[:, 2]])

    prob = _DummyMO3()
    decomp = decomp_cls()

    # Create two identical algorithms with identical initial populations
    algo_fast = MOEAD(ref_dirs=ref_dirs, n_neighbors=15, decomposition=decomp)
    algo_fast.setup(prob, seed=42)
    X0 = rng.random((n_pop, 6))
    F0 = np.column_stack([X0[:, 0], X0[:, 1], X0[:, 2]])
    pop = Population.new(X=X0, F=F0)
    algo_fast.pop = pop
    algo_fast._initialize_advance()

    pop_ref = pop.copy()
    F_ref = F0.copy()
    ideal_ref = algo_fast.ideal.copy()

    # Apply 50 random offspring updates and verify exact equivalence with Decomposition.do
    for step in range(50):
        k = int(rng.integers(n_pop))
        off = Population.new(X=rng.random(6))[0]
        off.F = rng.random(3)
        off.evaluated = True

        algo_fast.ideal = np.minimum(algo_fast.ideal, off.F)
        algo_fast._replace(k, off)

        ideal_ref = np.minimum(ideal_ref, off.F)
        N = algo_fast.neighbors[k]
        fv_ref = decomp.do(F_ref[N], weights=ref_dirs[N, :], ideal_point=ideal_ref)
        off_fv_ref = decomp.do(off.F[None, :], weights=ref_dirs[N, :], ideal_point=ideal_ref)
        rep_ref = N[off_fv_ref < fv_ref]
        pop_ref[rep_ref] = off
        F_ref[rep_ref] = off.F

    np.testing.assert_allclose(algo_fast.ideal, ideal_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(algo_fast._F, F_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(algo_fast.pop.get("F"), F_ref, rtol=1e-14, atol=1e-14)


def test_moead_default_ref_dirs_none_does_not_crash():
    # Regression: MOEAD() / ParallelMOEAD() previously crashed with TypeError: object of type 'NoneType' has no len()
    prob_2d = get_problem("dtlz2", n_var=11, n_obj=2)
    res_2d = minimize(prob_2d, MOEAD(n_neighbors=10), ("n_gen", 5), seed=1, verbose=False)
    assert len(res_2d.pop) == 100
    assert np.all(np.isfinite(res_2d.F))

    res_par = minimize(prob_2d, ParallelMOEAD(n_neighbors=10), ("n_gen", 5), seed=1, verbose=False)
    assert len(res_par.pop) == 100
    assert np.all(np.isfinite(res_par.F))


def test_moead_invalid_n_neighbors_raises():
    prob = get_problem("dtlz2", n_var=11, n_obj=2)
    ref_dirs = get_reference_directions("uniform", 2, n_partitions=19)
    with pytest.raises(ValueError, match="n_neighbors"):
        minimize(prob, MOEAD(ref_dirs=ref_dirs, n_neighbors=0), ("n_gen", 2), seed=1, verbose=False)
    with pytest.raises(ValueError, match="n_neighbors"):
        minimize(prob, MOEAD(ref_dirs=ref_dirs, n_neighbors=1), ("n_gen", 2), seed=1, verbose=False)


def test_moead_fixed_variables_and_custom_fallback():
    # Include a fixed variable (xl == xu) and verify both fast path and custom repair fallback keep bounds
    class _FixedVarProb(Problem):
        def __init__(self):
            xl = np.array([0.0, 0.5, 0.0, 0.0])
            xu = np.array([1.0, 0.5, 1.0, 1.0])
            super().__init__(n_var=4, n_obj=2, xl=xl, xu=xu)

        def _evaluate(self, X, out, *args, **kwargs):
            out["F"] = np.column_stack([X[:, 0] + X[:, 2], X[:, 3] + (X[:, 1] - 0.2) ** 2])

    ref_dirs = get_reference_directions("uniform", 2, n_partitions=19)
    prob = _FixedVarProb()

    res_fast = minimize(prob, MOEAD(ref_dirs=ref_dirs, n_neighbors=10), ("n_gen", 10), seed=3, verbose=False)
    assert np.all(res_fast.X[:, 1] == 0.5)
    assert np.all(res_fast.X >= prob.xl) and np.all(res_fast.X <= prob.xu)

    # Custom repair forces general fallback path cleanly
    res_fb = minimize(
        prob,
        MOEAD(ref_dirs=ref_dirs, n_neighbors=10, repair=_ClampRepair()),
        ("n_gen", 10),
        seed=3,
        verbose=False,
    )
    assert np.all(res_fb.X[:, 1] == 0.5)
    assert np.all(res_fb.X >= prob.xl) and np.all(res_fb.X <= prob.xu)


def test_sbx_and_pm_single_vector_exact_equivalence():
    rng = np.random.default_rng(99)
    xl = np.array([0.0, -2.0, 1.0, 0.0, -5.0])
    xu = np.array([1.0, 2.0, 1.0, 5.0, 5.0])  # var 2 is fixed
    span = xu - xl
    fixed_mask = xl == xu

    for _ in range(50):
        x0 = rng.uniform(xl, xu)
        x1 = rng.uniform(xl, xu)
        c_fast = _sbx_single_pair(x0, x1, xl, xu, fixed_mask, 20.0, 0.7, 0.5, rng)
        assert c_fast[2] in (x0[2], x1[2])
        assert np.all(c_fast >= xl) and np.all(c_fast <= xu)

        m_fast = _pm_single(c_fast, xl, xu, span, fixed_mask, 20.0, 0.6, rng)
        assert m_fast[2] == c_fast[2]
        assert np.all(m_fast >= xl) and np.all(m_fast <= xu)


def test_neighborhood_selection_distinct_and_list_input():
    rng = np.random.default_rng(5)
    pop = Population.new(X=np.zeros((30, 2)))
    neighbors = np.array([np.arange(0, 10), np.arange(10, 20), np.arange(20, 30)])
    sel = NeighborhoodSelection(prob=0.5)
    P = sel.do(None, pop, 3, n_parents=2, neighbors=list(neighbors), random_state=rng)
    assert P.shape == (3, 2)
    assert np.all(P[:, 0] != P[:, 1])
    # Also works with list input for small pop
    small_pop = Population.new(X=np.zeros((5, 2)))
    P2 = sel.do(None, small_pop, 1, n_parents=2, neighbors=[np.array([0, 1, 2])], random_state=rng)
    assert P2.shape == (1, 2) and P2[0, 0] != P2[0, 1]


@pytest.mark.parametrize("decomp", [Tchebicheff(), PBI(theta=5.0)])
def test_moead_and_parallel_moead_convergence(decomp):
    prob = get_problem("dtlz2", n_var=12, n_obj=3)
    pf = prob.pareto_front()
    ref_dirs = get_reference_directions("uniform", 3, n_partitions=12)

    res = minimize(
        prob,
        MOEAD(ref_dirs=ref_dirs, n_neighbors=20, decomposition=decomp),
        ("n_gen", 60),
        seed=1,
        verbose=False,
    )
    assert np.all(np.isfinite(res.F))
    assert IGD(pf).do(res.F) < 0.15

    res_p = minimize(
        prob,
        ParallelMOEAD(ref_dirs=ref_dirs, n_neighbors=20, decomposition=decomp),
        ("n_gen", 60),
        seed=1,
        verbose=False,
    )
    assert np.all(np.isfinite(res_p.F))
    assert IGD(pf).do(res_p.F) < 0.15


def test_moead_weighted_sum_convex_front():
    # WeightedSum converges to a simple convex 2D linear Pareto front
    class _LinearMO(Problem):
        def __init__(self):
            super().__init__(n_var=2, n_obj=2, xl=np.zeros(2), xu=np.ones(2))

        def _evaluate(self, X, out, *args, **kwargs):
            out["F"] = np.column_stack([X[:, 0], X[:, 1]])

    ref_dirs = get_reference_directions("uniform", 2, n_partitions=19)
    res = minimize(
        _LinearMO(),
        MOEAD(ref_dirs=ref_dirs, n_neighbors=10, decomposition=WeightedSum()),
        ("n_gen", 30),
        seed=1,
        verbose=False,
    )
    assert np.all(np.isfinite(res.F))
    # On linear front f1 + f2 = 1, optimal solutions minimize w1*f1 + w2*f2 to corners
    assert np.min(res.F.sum(axis=1)) < 0.05


def test_moead_determinism_and_non_default_crossover():
    prob = get_problem("dtlz2", n_var=12, n_obj=3)
    ref_dirs = get_reference_directions("uniform", 3, n_partitions=9)
    r1 = minimize(prob, MOEAD(ref_dirs=ref_dirs, n_neighbors=15), ("n_gen", 15), seed=7, verbose=False).F
    r2 = minimize(prob, MOEAD(ref_dirs=ref_dirs, n_neighbors=15), ("n_gen", 15), seed=7, verbose=False).F
    np.testing.assert_array_equal(r1, r2)

    # Non-default SBX n_offsprings=1 & PM at_least_once=True exercises general fallback cleanly
    algo_custom = MOEAD(
        ref_dirs=ref_dirs,
        n_neighbors=15,
        crossover=SBX(prob=0.8, eta=15, n_offsprings=1),
        mutation=PM(prob=0.5, eta=10, at_least_once=True),
    )
    res_c = minimize(prob, algo_custom, ("n_gen", 10), seed=7, verbose=False)
    assert np.all(np.isfinite(res_c.F))
