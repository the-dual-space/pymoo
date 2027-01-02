"""Regression tests for DIRECT archive truncation and candidate capping."""

import numpy as np

from pymoo.algorithms.soo.nonconvex.direct import DIRECT
from pymoo.core.population import Population
from pymoo.optimize import minimize
from pymoo.problems.single.sphere import Sphere


def test_archive_truncation_preserves_candidate_bounds():
    """After archive truncation, surviving candidates must keep their own xl/xu bounds."""
    problem = Sphere(n_var=2)
    algo = DIRECT(n_max_archive=6, archive_reduct=0.66, n_max_candidates=10)
    algo.setup(problem, seed=1)

    # First four boxes are strictly dominated (smallest box AND worst F) so they are dropped by truncation.
    # Last three boxes (indices 4, 5, 6) are rank 0 (val=0.3, 0.2, 0.1 with F=0.3, 0.15, 0.0) and survive
    # truncation at indices 0, 1, 2.
    algo.pop = Population.new(
        X=np.array(
            [
                [0.5, 0.5],
                [0.5, 0.5],
                [0.5, 0.5],
                [0.5, 0.5],
                [0.5, 0.5],
                [0.5, 0.5],
                [0.3, 0.3],
            ]
        ),
        F=np.array([[0.9], [0.91], [0.92], [0.93], [0.3], [0.15], [0.0]]),
        CV=np.zeros((7, 1)),
        xl=np.array(
            [
                [0.45, 0.45],
                [0.45, 0.45],
                [0.45, 0.45],
                [0.45, 0.45],
                [0.2, 0.2],
                [0.3, 0.3],
                [0.2, 0.2],
            ]
        ),
        xu=np.array(
            [
                [0.55, 0.55],
                [0.55, 0.55],
                [0.55, 0.55],
                [0.55, 0.55],
                [0.8, 0.8],
                [0.7, 0.7],
                [0.4, 0.4],
            ]
        ),
    )

    candidates = algo._potential_optimal()

    assert len(algo.pop) == 3
    assert len(candidates) == 3
    f_to_bounds = {round(float(c.F[0]), 6): (c.get("xl"), c.get("xu")) for c in candidates}
    np.testing.assert_allclose(f_to_bounds[0.3][0], [0.2, 0.2])
    np.testing.assert_allclose(f_to_bounds[0.3][1], [0.8, 0.8])
    np.testing.assert_allclose(f_to_bounds[0.15][0], [0.3, 0.3])
    np.testing.assert_allclose(f_to_bounds[0.15][1], [0.7, 0.7])
    np.testing.assert_allclose(f_to_bounds[0.0][0], [0.2, 0.2])
    np.testing.assert_allclose(f_to_bounds[0.0][1], [0.4, 0.4])


def test_archive_truncation_with_mixed_survivors_keeps_matched_bounds():
    """When an earlier index also survives truncation, later survivors must still receive their own bounds."""
    problem = Sphere(n_var=2)
    algo = DIRECT(n_max_archive=6, archive_reduct=0.66, n_max_candidates=10)
    algo.setup(problem, seed=1)

    # Indices kept by truncation are [0, 4, 1] (rank-0 boxes 0 and 4, plus rank-1 box 1).
    # Before the fix, truncated index 1 (original box 4, xu=[0.2, 0.2]) received dropped box 1's xu=[1.0, 1.0].
    algo.pop = Population.new(
        X=np.array(
            [
                [0.5, 0.5],
                [0.5, 0.5],
                [0.5, 0.5],
                [0.5, 0.5],
                [0.1, 0.1],
                [0.3, 0.3],
                [0.5, 0.5],
            ]
        ),
        F=np.array([[0.8], [0.85], [0.9], [0.95], [0.1], [0.2], [0.3]]),
        CV=np.zeros((7, 1)),
        xl=np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.2, 0.2],
                [0.4, 0.4],
            ]
        ),
        xu=np.array(
            [
                [1.0, 1.0],
                [1.0, 1.0],
                [1.0, 1.0],
                [1.0, 1.0],
                [0.2, 0.2],
                [0.4, 0.4],
                [0.6, 0.6],
            ]
        ),
    )

    candidates = algo._potential_optimal()

    f_to_xu = {round(float(c.F[0]), 6): c.get("xu") for c in candidates}
    np.testing.assert_allclose(f_to_xu[0.1], [0.2, 0.2])
    np.testing.assert_allclose(f_to_xu[0.8], [1.0, 1.0])


def test_candidate_cap_selects_only_non_dominated():
    """When more than n_max_candidates are potentially optimal, dominated boxes must not be selected."""
    problem = Sphere(n_var=2)
    algo = DIRECT(n_max_candidates=2, n_max_archive=400)
    algo.setup(problem, seed=1)

    # Boxes 0, 1, 2 are mutually non-dominated in (-val, F) (smaller boxes have better F):
    #   Box 0: val=0.50, F=0.6
    #   Box 1: val=0.30, F=0.3
    #   Box 2: val=0.10, F=0.0
    # Box 3 has the same small box size as Box 2 (val=0.10) and strictly worse F=0.15 -> dominated by Box 2.
    # Box 4 has the same large box size as Box 0 (val=0.50) and strictly worse F=1.00 -> dominated by Box 0.
    algo.pop = Population.new(
        X=np.array(
            [
                [0.5, 0.5],
                [0.5, 0.5],
                [0.5, 0.5],
                [0.5, 0.5],
                [0.5, 0.5],
            ]
        ),
        F=np.array([[0.6], [0.3], [0.0], [0.15], [1.0]]),
        CV=np.zeros((5, 1)),
        xl=np.array(
            [
                [0.0, 0.0],
                [0.2, 0.2],
                [0.4, 0.4],
                [0.4, 0.4],
                [0.0, 0.0],
            ]
        ),
        xu=np.array(
            [
                [1.0, 1.0],
                [0.8, 0.8],
                [0.6, 0.6],
                [0.6, 0.6],
                [1.0, 1.0],
            ]
        ),
    )

    candidates = algo._potential_optimal()

    assert len(candidates) == 2
    returned_F = set(candidates.get("F").flatten().tolist())
    assert returned_F.issubset({0.0, 0.3, 0.6})


def test_archive_truncation_and_candidate_cap_end_to_end():
    """DIRECT must converge cleanly when both archive truncation and candidate cap are exercised."""
    res = minimize(
        Sphere(n_var=3),
        DIRECT(n_max_archive=20, archive_reduct=0.66, n_max_candidates=3),
        ("n_eval", 80),
        seed=1,
        verbose=False,
    )
    assert res.F[0] < 0.05
