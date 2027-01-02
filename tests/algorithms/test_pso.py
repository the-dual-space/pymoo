"""Tests for PSO velocity equation, adaptive parameter distance computation, and bug fixes."""

import numpy as np

from pymoo.algorithms.soo.nonconvex.pso import (
    PSO,
    _repair_random_init_rows,
    pso_equation,
)
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from pymoo.util.misc import norm_eucl_dist


def test_pso_equation_1d_and_2d_social_best_equivalence():
    rng = np.random.default_rng(11)
    n_particles, n_var = 40, 10
    X = rng.random((n_particles, n_var))
    P_X = rng.random((n_particles, n_var))
    V = rng.uniform(-0.2, 0.2, size=(n_particles, n_var))
    sbest_1d = rng.random(n_var)
    sbest_2d = np.broadcast_to(sbest_1d, (n_particles, n_var)).copy()
    V_max = np.full(n_var, 0.2)

    Xp_1d, Vp_1d = pso_equation(X, P_X, sbest_1d, V, V_max, 0.7, 1.8, 2.1, random_state=np.random.default_rng(7))
    Xp_2d, Vp_2d = pso_equation(X, P_X, sbest_2d, V, V_max, 0.7, 1.8, 2.1, random_state=np.random.default_rng(7))

    np.testing.assert_allclose(Xp_1d, Xp_2d, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(Vp_1d, Vp_2d, rtol=1e-14, atol=1e-14)
    assert np.all(Vp_1d >= -V_max - 1e-15) and np.all(Vp_1d <= V_max + 1e-15)


def test_pso_adapt_matches_norm_eucl_dist_reference():
    # Verify adaptive evolutionary factor f and w/c1/c2 match norm_eucl_dist definition exactly
    rng = np.random.default_rng(23)
    prob = get_problem("sphere", n_var=15)
    algo = PSO(pop_size=30, adaptive=True, seed=1)
    algo.setup(prob, seed=1)
    X = rng.uniform(prob.xl, prob.xu, size=(30, 15))
    F = np.sum((X - 10.0) ** 2, axis=1, keepdims=True)
    pop = Population.new(X=X, F=F)
    best_idx = int(np.argmin(F))
    algo.pop = pop
    algo.opt = pop[[best_idx]]
    algo.sbest = Population([pop[best_idx]])

    # Reference distance computation
    D = norm_eucl_dist(prob, X, X)
    mD = D.sum(axis=1) / (len(pop) - 1)
    _min, _max = mD.min(), mD.max()
    g_D = norm_eucl_dist(prob, np.broadcast_to(X[best_idx], X.shape), X).mean()
    f_ref = (g_D - _min) / (_max - _min + 1e-32)

    algo._adapt()
    np.testing.assert_allclose(algo.f, f_ref, rtol=1e-12, atol=1e-12)
    assert 1.5 <= algo.c1 <= 2.5
    assert 1.5 <= algo.c2 <= 2.5
    assert 0.4 <= algo.w <= 0.9


def test_pso_pop_size_one_adaptive_no_nan():
    # Regression: pop_size=1 with adaptive=True previously divided by (len(pop) - 1) == 0 -> NaN
    prob = get_problem("sphere", n_var=6)
    res = minimize(prob, PSO(pop_size=1, adaptive=True), ("n_gen", 10), seed=1, verbose=False)
    assert np.all(np.isfinite(res.X))
    assert np.isfinite(res.F)
    assert np.isfinite(res.algorithm.w)
    assert np.isfinite(res.algorithm.c1)
    assert np.isfinite(res.algorithm.c2)


def test_pso_unbounded_problem_vmax_is_finite():
    # Regression: unbounded problems produced inf V_max
    class _UnboundedSphere(Problem):
        def __init__(self):
            super().__init__(n_var=4, n_obj=1, xl=-np.inf, xu=np.inf)

        def _evaluate(self, X, out, *args, **kwargs):
            out["F"] = np.sum(X**2, axis=1, keepdims=True)

    algo = PSO(pop_size=20, adaptive=False)
    algo.setup(_UnboundedSphere(), seed=1)
    assert np.all(np.isfinite(algo.V_max))
    np.testing.assert_allclose(algo.V_max, np.full(4, algo.max_velocity_rate))


def test_pso_fixed_variables_and_randomized_repair_forwarding():
    class _RandomJitterRepair(Repair):
        def _do(self, problem, X, random_state=None, **kwargs):
            assert random_state is not None
            # Consume a random draw to verify seed reproducibility is forwarded to repair
            _ = random_state.random()
            return np.clip(X, problem.xl, problem.xu)

    class _FixedVarSO(Problem):
        def __init__(self):
            xl = np.array([-5.0, 2.0, -5.0, -5.0])
            xu = np.array([5.0, 2.0, 5.0, 5.0])
            super().__init__(n_var=4, n_obj=1, xl=xl, xu=xu)

        def _evaluate(self, X, out, *args, **kwargs):
            out["F"] = np.sum((X - 1.0) ** 2, axis=1, keepdims=True)

    prob = _FixedVarSO()
    r1 = minimize(prob, PSO(pop_size=20, repair=_RandomJitterRepair()), ("n_gen", 10), seed=7, verbose=False)
    r2 = minimize(prob, PSO(pop_size=20, repair=_RandomJitterRepair()), ("n_gen", 10), seed=7, verbose=False)
    np.testing.assert_array_equal(r1.X, r2.X)
    assert r1.X[1] == 2.0


def test_pso_end_to_end_convergence_and_repair_rows():
    # Unit test _repair_random_init_rows
    rng = np.random.default_rng(3)
    xl = np.array([0.0, -2.0])
    xu = np.array([1.0, 2.0])
    X = np.array([[0.2, 0.0], [0.8, -1.0]])
    Xp = np.array([[-0.5, 1.5], [1.4, -2.5]])
    rep = _repair_random_init_rows(Xp.copy(), X, xl, xu, rng)
    assert np.all(rep >= xl) and np.all(rep <= xu)

    # Convergence on 50D Sphere
    prob = get_problem("sphere", n_var=50)
    res = minimize(prob, PSO(pop_size=100), ("n_gen", 120), seed=1, verbose=False)
    assert res.F < 5e-2

    # Zero initial velocity mode
    res_zero = minimize(prob, PSO(pop_size=30, initial_velocity="zero"), ("n_gen", 15), seed=1, verbose=False)
    assert np.isfinite(res_zero.F)
