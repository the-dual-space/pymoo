"""Regression tests for univariate bracketing and quadratic interpolation search."""

import numpy as np
import pytest

from pymoo.algorithms.soo.univariate.golden import GoldenSectionSearch
from pymoo.algorithms.soo.univariate.quadr_interp import (
    QuadraticInterpolationSearch,
    quadr_interp_equ,
)
from pymoo.core.individual import Individual
from pymoo.core.problem import Problem
from pymoo.optimize import minimize


class ShiftedQuadratic1D(Problem):
    def __init__(self, x_min=13.0, xl=10.0, xu=20.0):
        super().__init__(n_var=1, n_obj=1, xl=xl, xu=xu)
        self.x_min = x_min

    def _evaluate(self, x, out, *args, **kwargs):
        out["F"] = (x - self.x_min) ** 2


@pytest.mark.parametrize(
    "xa, xb, xc, a_coef, b_coef, c_coef",
    [
        (0.0, 2.0, 1.0, 1.0, -6.0, 9.0),  # vertex at x = 3.0
        (0.0, 1.0, 2.0, 1.0, -6.0, 9.0),  # vertex at x = 3.0 (xc > xb)
        (10.0, 20.0, 15.0, 2.5, -65.0, 430.0),  # shifted interval, vertex at x = 13.0
        (-5.0, -1.0, -3.0, 3.0, 12.0, 20.0),  # negative interval, vertex at x = -2.0
    ],
)
def test_quadr_interp_equ_exact_vertex(xa, xb, xc, a_coef, b_coef, c_coef):
    fa = a_coef * xa**2 + b_coef * xa + c_coef
    fb = a_coef * xb**2 + b_coef * xb + c_coef
    fc = a_coef * xc**2 + b_coef * xc + c_coef

    xd = quadr_interp_equ(xa, fa, xb, fb, xc, fc)
    expected = -b_coef / (2.0 * a_coef)
    np.testing.assert_allclose(xd, expected, rtol=1e-12, atol=1e-12)


def test_quadratic_interpolation_search_shifted_bounds():
    problem = ShiftedQuadratic1D(x_min=13.0, xl=10.0, xu=20.0)
    res = minimize(problem, QuadraticInterpolationSearch(), ("n_gen", 15), seed=1, verbose=False)

    np.testing.assert_allclose(res.X[0], 13.0, atol=1e-3)
    assert 10.0 <= res.X[0] <= 20.0


def test_quadratic_interpolation_search_near_boundary_and_non_quadratic():
    # Near left endpoint: previously collapsed b onto c and discarded the true minimum.
    near_left = ShiftedQuadratic1D(x_min=10.2, xl=10.0, xu=20.0)
    res_left = minimize(near_left, QuadraticInterpolationSearch(), ("n_gen", 15), seed=1, verbose=False)
    np.testing.assert_allclose(res_left.X[0], 10.2, atol=1e-3)

    class Cosh1D(Problem):
        def __init__(self):
            super().__init__(n_var=1, n_obj=1, xl=10.0, xu=20.0)

        def _evaluate(self, x, out, *args, **kwargs):
            out["F"] = np.cosh(x - 13.0)

    res_cosh = minimize(Cosh1D(), QuadraticInterpolationSearch(), ("n_gen", 15), seed=1, verbose=False)
    np.testing.assert_allclose(res_cosh.X[0], 13.0, atol=1e-3)


@pytest.mark.parametrize("algorithm_cls", [GoldenSectionSearch, QuadraticInterpolationSearch])
def test_bracket_search_preserves_bounds_and_evaluates_individuals(algorithm_cls):
    # Unbounded problem: bounds come solely from the unevaluated Individual arguments a and b.
    problem = ShiftedQuadratic1D(x_min=13.0, xl=None, xu=None)
    algorithm = algorithm_cls(
        a=Individual(X=np.array([10.0])),
        b=Individual(X=np.array([20.0])),
    )
    res = minimize(problem, algorithm, ("n_gen", 15), seed=1, verbose=False)

    np.testing.assert_allclose(res.X[0], 13.0, atol=1e-3)
    assert 10.0 <= res.X[0] <= 20.0


def test_bracket_search_checks_xu_when_b_is_none():
    problem = ShiftedQuadratic1D(x_min=13.0, xl=10.0, xu=None)
    with pytest.raises(AssertionError, match="xu"):
        minimize(problem, GoldenSectionSearch(), ("n_gen", 2), seed=1, verbose=False)
