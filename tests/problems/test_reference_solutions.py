import numpy as np
import pytest

from pymoo.problems import get_problem
from pymoo.util.nds.non_dominated_sorting import find_non_dominated


def evaluate_dense_sample(problem, n_points=20000):
    """Evaluate random points on the surface that contains the Pareto front."""
    position = np.random.default_rng(1).random((n_points, problem.n_obj - 1))
    if hasattr(problem, "_positional_to_optimal"):
        X = problem._positional_to_optimal(np.repeat(position, problem.k // (problem.n_obj - 1), axis=1))
    else:
        X = np.zeros((n_points, problem.n_var))
        X[:, : problem.n_obj - 1] = position
    return problem.evaluate(X)


def is_dominated(F, by, eps=1e-4):
    return np.array([((by <= f).all(axis=1) & (by < f - eps).any(axis=1)).any() for f in F])


@pytest.mark.parametrize("n_obj", [2, 4, 5])
def test_dtlz7_front_has_no_dominated_points(n_obj):
    problem = get_problem("dtlz7", n_var=n_obj + 5, n_obj=n_obj)
    pf = problem.pareto_front()[::25]

    assert not is_dominated(pf, evaluate_dense_sample(problem)).any()


@pytest.mark.parametrize("n_obj", [2, 3])
def test_wfg2_front_and_set_have_no_dominated_points(n_obj):
    problem = get_problem("wfg2", n_var=12, n_obj=n_obj, k=4)
    F = evaluate_dense_sample(problem)

    assert not is_dominated(problem.pareto_front(), F).any()

    ps = problem.pareto_set()
    assert len(ps) == 500
    assert not is_dominated(problem.evaluate(ps), F).any()


def test_wfg2_front_covers_all_segments():
    problem = get_problem("wfg2", n_var=12, n_obj=2, k=4)
    F = evaluate_dense_sample(problem, 5000)
    F = F[find_non_dominated(F)]
    pf = problem.pareto_front()

    dist = np.linalg.norm((F[:, None] - pf[None]) / np.ptp(F, axis=0), axis=2)
    assert dist.min(axis=1).max() < 0.05


@pytest.mark.parametrize("n_obj", [6, 10])
def test_wfg_pareto_set_with_many_objectives(n_obj):
    problem = get_problem("wfg4", n_var=2 * (n_obj - 1) + 4, n_obj=n_obj)
    ps = problem.pareto_set()

    # all corners of the position space
    assert ps.shape == (2**problem.k, problem.n_var)


@pytest.mark.parametrize("n_obj", [2, 3])
def test_inverted_dtlz1_front(n_obj):
    problem = get_problem("dtlz1^-1", n_var=n_obj + 4, n_obj=n_obj)
    pf = problem.pareto_front()

    X = np.full((500, problem.n_var), 0.5)
    X[:, : n_obj - 1] = np.random.default_rng(1).random((500, n_obj - 1))
    F = problem.evaluate(X)

    # the front is the part of this plane with 0 <= f <= 0.5
    np.testing.assert_allclose(F.sum(axis=1), 0.5 * (n_obj - 1))
    np.testing.assert_allclose(pf.sum(axis=1), 0.5 * (n_obj - 1))
    np.testing.assert_allclose(pf.min(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(pf.max(axis=0), 0.5)


@pytest.mark.parametrize("name", ["convex_dtlz2", "convex_dtlz4"])
def test_convex_dtlz_front_without_reference_directions(name):
    problem = get_problem(name)
    base = problem.problem.pareto_front()

    np.testing.assert_allclose(problem.pareto_front(), base ** np.array([4, 4, 2]))


@pytest.mark.parametrize("name, n_solutions", [("himmelblau", 4), ("pressure_vessel", 1)])
def test_single_objective_pareto_set_reaches_the_optimum(name, n_solutions):
    problem = get_problem(name)
    ps = problem.pareto_set()
    assert ps.shape == (n_solutions, problem.n_var)

    out = problem.evaluate(ps, return_as_dictionary=True)
    np.testing.assert_allclose(out["F"], np.repeat(problem.pareto_front(), n_solutions, axis=0), atol=1e-3)
    if problem.has_constraints():
        assert (out["G"] <= 0).all()
