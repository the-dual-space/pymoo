"""Unit tests for the Nelder-Mead local search algorithm."""

import numpy as np
import pytest
from scipy.optimize import minimize as scipy_minimize

from pymoo.algorithms.soo.nonconvex.nelder import (
    NelderAndMeadTermination,
    NelderMead,
    initialize_simplex,
)
from pymoo.core.problem import Problem
from pymoo.core.termination import Termination
from pymoo.optimize import minimize
from pymoo.problems import get_problem


def test_no_bounds():
    problem = get_problem("sphere", n_var=2)
    problem.xl = None
    problem.xu = None
    method = NelderMead(x0=np.array([1, 1]), max_restarts=0)
    minimize(problem, method, verbose=False)
    assert True


def test_with_bounds_no_restart():
    problem = get_problem("sphere", n_var=2)
    method = NelderMead(x0=np.array([1, 1]), max_restarts=0)
    minimize(problem, method, verbose=False)


def test_with_bounds_no_initial_point():
    problem = get_problem("sphere", n_var=2)
    method = NelderMead(max_restarts=0)
    minimize(problem, method, verbose=False)


def test_with_bounds_with_restart():
    problem = get_problem("sphere", n_var=2)
    method = NelderMead(x0=np.array([1, 1]), max_restarts=2)
    minimize(problem, method, verbose=False)


def test_against_scipy():
    problem = get_problem("rosenbrock")
    problem.xl = None
    problem.xu = None
    x0 = np.array([0.5, 0.5])

    hist_scipy = []

    def fun(x):
        hist_scipy.append(x)
        return problem.evaluate(x)

    scipy_minimize(fun, x0, method="Nelder-Mead")
    hist_scipy = np.array(hist_scipy)

    hist = []

    def callback(x, _):
        if x.shape == 2:
            hist.extend(x)
        else:
            hist.append(x)

    problem.callback = callback
    minimize(problem, NelderMead(x0=x0), termination=("n_eval", len(hist_scipy)))
    hist = np.vstack(hist)[: len(hist_scipy)]

    np.testing.assert_allclose(hist, hist_scipy, rtol=1e-04)


def test_init_simplex_scale_is_respected(monkeypatch):
    problem = get_problem("sphere", n_var=3)
    seen = []
    orig_init = NelderMead._initialize_simplex

    def spy(self):
        simplex = orig_init(self)
        seen.append(simplex.get("X").copy())
        return simplex

    monkeypatch.setattr(NelderMead, "_initialize_simplex", spy)
    minimize(problem, NelderMead(x0=np.array([1.0, 1.0, 1.0]), init_simplex_scale=0.25), ("n_gen", 2), verbose=False)

    assert len(seen) == 1
    # Each simplex vertex offsets one coordinate from x0=[1, 1, 1] by +/- 0.25 (span = 20)
    diffs = np.abs(seen[0][1:] - seen[0][0])
    np.testing.assert_allclose(diffs, np.eye(3) * 0.25, atol=1e-12)


def test_custom_termination_is_preserved():
    class StopAfterInit(Termination):
        def _update(self, algorithm):
            return 1.0 if algorithm.evaluator.n_eval >= 2 else 0.0

    custom = StopAfterInit()
    method = NelderMead(x0=np.array([1.0, 1.0]), termination=custom)
    assert method.termination is custom

    res = minimize(get_problem("sphere", n_var=2), method, verbose=False)
    assert isinstance(res.algorithm.termination, StopAfterInit)
    assert res.algorithm.termination.has_terminated()
    assert res.algorithm.evaluator.n_eval <= 3

    assert isinstance(NelderMead().termination, NelderAndMeadTermination)
    assert isinstance(NelderMead(termination=None).termination, NelderAndMeadTermination)


def test_termination_converged_tolerances_fixed_vars_and_uninitialized():
    problem = get_problem("sphere", n_var=2)
    res = minimize(problem, NelderMead(x0=np.array([0.0, 0.0])), ("n_gen", 2), verbose=False)
    alg = res.algorithm

    # Uninitialized algorithm (pop is None) must return 0.0 without TypeError
    uninit = NelderMead(x0=np.array([0.0, 0.0]))
    assert NelderAndMeadTermination().update(uninit) == 0.0

    # Converged simplex with tol == 1.0 or tol > 1.0 must return finite 1.0 (no inf / negative)
    alg.pop = alg.pop.copy()
    alg.pop.set("X", np.zeros((3, 2)))
    alg.pop.set("F", np.zeros((3, 1)))
    assert NelderAndMeadTermination(x_tol=1.0, f_tol=1.0).update(alg) == 1.0
    assert NelderAndMeadTermination(x_tol=2.0, f_tol=2.0).update(alg) == 1.0

    # Non-finite F values must not raise AssertionError or return NaN
    alg.pop.set("F", np.array([[0.0], [np.inf], [np.nan]]))
    alg.pop.set("X", np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]))
    prog_nonfinite = NelderAndMeadTermination(x_tol=1e-6, f_tol=1e-6).update(alg)
    assert 0.0 <= prog_nonfinite < 1.0

    # Fixed decision variable (xl[j] == xu[j]) must not divide by zero or produce NaN
    prob_partial_fixed = Problem(n_var=2, n_obj=1, xl=np.array([-1.0, 0.5]), xu=np.array([1.0, 0.5]))
    alg.problem = prob_partial_fixed
    alg.pop.set("X", np.array([[0.0, 0.5], [0.5, 0.5], [1.0, 0.5]]))
    alg.pop.set("F", np.array([[0.0], [1.0], [2.0]]))
    prog_fixed = NelderAndMeadTermination(x_tol=1e-6, f_tol=1e-6).update(alg)
    assert np.isfinite(prog_fixed) and 0.0 < prog_fixed < 1.0

    # All variables fixed -> x_delta == 0 -> terminates cleanly
    prob_all_fixed = Problem(n_var=2, n_obj=1, xl=np.array([0.5, 0.5]), xu=np.array([0.5, 0.5]))
    alg.problem = prob_all_fixed
    alg.pop.set("X", np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]))
    assert NelderAndMeadTermination(x_tol=1e-6, f_tol=1e-6).update(alg) == 1.0


def test_initialize_simplex_accepts_int_and_list_x0():
    prob_bounded = Problem(n_var=2, xl=np.zeros(2), xu=np.full(2, 10.0))
    X_int = initialize_simplex(prob_bounded, np.array([5, 5]), scale=0.05)
    np.testing.assert_allclose(X_int, np.array([[5.5, 5.0], [5.0, 5.5]]), atol=1e-12)

    prob_unbounded = Problem(n_var=2)
    X_list = initialize_simplex(prob_unbounded, [1, 2], scale=0.05)
    np.testing.assert_allclose(X_list, np.array([[1.05, 2.0], [1.0, 2.1]]), atol=1e-12)

    # Fixed variable remains unchanged
    prob_fixed = Problem(n_var=2, xl=np.array([0.0, 3.0]), xu=np.array([10.0, 3.0]))
    X_fixed = initialize_simplex(prob_fixed, np.array([5.0, 3.0]), scale=0.1)
    np.testing.assert_allclose(X_fixed, np.array([[6.0, 3.0], [5.0, 3.0]]), atol=1e-12)


@pytest.mark.parametrize("scale", [0.01, 0.25, 0.5])
def test_init_simplex_scale_unbounded(scale):
    problem = get_problem("sphere", n_var=2)
    problem.xl = None
    problem.xu = None
    X = initialize_simplex(problem, np.array([2.0, -4.0]), scale=scale)
    np.testing.assert_allclose(X, np.array([[2.0 + 2.0 * scale, -4.0], [2.0, -4.0 - 4.0 * scale]]), atol=1e-12)
