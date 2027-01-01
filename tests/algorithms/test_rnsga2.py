"""Regression tests for R-NSGA-II survival selection."""

import warnings

import numpy as np

from pymoo.algorithms.moo.rnsga2 import RNSGA2
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.problems.multi.zdt import ZDT1


def test_extreme_points_as_reference_points_does_not_grow_across_generations():
    """extreme_points_as_reference_points must not permanently append to self.ref_points every generation."""
    user_ref_points = np.array([[0.2, 0.2]])
    res = minimize(
        ZDT1(),
        RNSGA2(
            ref_points=user_ref_points,
            pop_size=12,
            extreme_points_as_reference_points=True,
        ),
        ("n_gen", 8),
        seed=1,
        verbose=False,
    )

    # self.ref_points on the executed algorithm must stay equal to the user-supplied reference points
    # instead of growing by n_obj on every generation.
    np.testing.assert_array_equal(res.algorithm.survival.ref_points, user_ref_points)


def test_front_normalization_handles_single_point_front_and_constant_objective():
    """normalization='front' must stay finite on a single-point front and on constant objectives."""

    class ConstantSecondObjective(Problem):
        def __init__(self):
            super().__init__(n_var=2, n_obj=2, xl=0.0, xu=1.0)

        def _evaluate(self, x, out, *args, **kwargs):
            out["F"] = np.column_stack([x[:, 0], np.ones(len(x))])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        res_const = minimize(
            ConstantSecondObjective(),
            RNSGA2(ref_points=np.array([[0.2, 1.0]]), pop_size=10, normalization="front"),
            ("n_gen", 5),
            seed=1,
            verbose=False,
        )

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(runtime_warnings) == 0
    assert np.all(np.isfinite(res_const.pop.get("crowding")))
    assert np.all(np.isfinite(res_const.algorithm.survival.ideal_point))
    assert np.all(np.isfinite(res_const.algorithm.survival.nadir_point))

    # Single non-dominated point on front 0 (len(front) == 1).
    algo = RNSGA2(ref_points=np.array([[0.2, 0.2]]), pop_size=4, normalization="front")
    problem = ZDT1(n_var=2)
    algo.setup(problem, seed=1)

    pop = Population.new(
        X=np.array([[0.0, 0.0], [0.5, 0.5], [0.8, 0.8], [0.9, 0.9]]),
        F=np.array([[0.0, 0.0], [0.5, 0.5], [0.8, 0.8], [0.9, 0.9]]),
    )
    survivors = algo.survival.do(problem, pop, n_survive=4)

    assert np.all(np.isfinite(algo.survival.ideal_point))
    assert np.all(np.isfinite(algo.survival.nadir_point))
    np.testing.assert_allclose(algo.survival.ideal_point, [0.0, 0.0])
    np.testing.assert_allclose(algo.survival.nadir_point, [0.0, 0.0])
    assert np.all(np.isfinite(survivors.get("crowding")))
