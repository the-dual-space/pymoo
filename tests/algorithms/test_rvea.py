import numpy as np

from pymoo.algorithms.moo.rvea import APDSurvival, RVEA, calc_gamma, calc_V

from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.problems.many import DTLZ2
from pymoo.util.ref_dirs import get_reference_directions
from tests.test_util import load_to_test_resource


def test_survival():
    problem = DTLZ2(n_obj=3)

    for k in range(1, 11):
        print("TEST RVEA GEN", k)

        ref_dirs = np.loadtxt(load_to_test_resource('rvea', f"ref_dirs_{k}.txt"))
        F = np.loadtxt(load_to_test_resource('rvea', f"F_{k}.txt"))
        pop = Population.new(F=F)

        algorithm = RVEA(ref_dirs)
        algorithm.setup(problem, termination=('n_gen', 500))
        algorithm.n_gen = k
        algorithm.pop = pop

        algorithm.termination.update(algorithm)

        survival = APDSurvival(ref_dirs)
        survivors = survival.do(problem, algorithm.pop, n_survive=len(pop), algorithm=algorithm, return_indices=True)

        apd = pop[survivors].get("apd")
        correct_apd = np.loadtxt(load_to_test_resource('rvea', f"apd_{k}.txt"))
        np.testing.assert_allclose(apd, correct_apd)


def test_survival_aligned_with_ref_dirs_no_nan():
    problem = DTLZ2(n_obj=3)
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12)
    V = calc_V(ref_dirs)

    # Put dominated solutions (norm 5) before better solutions (norm 1) along exact reference rays
    F = np.vstack([np.zeros((1, 3)), V * 5.0, V])
    pop = Population.new(F=F)

    survival = APDSurvival(ref_dirs)
    ret = survival._do(problem, pop, n_survive=len(ref_dirs), n_gen=5, n_max_gen=10)

    assert not np.isnan(ret.get("theta")).any()
    assert not np.isnan(ret.get("apd")).any()
    assert np.all(np.linalg.norm(ret.get("F"), axis=1) <= 1.0 + 1e-12)


def test_calc_gamma_coincident_directions_no_nan():
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12)
    V = calc_V(ref_dirs)
    dup = np.vstack([V, V])
    gamma = calc_gamma(dup)

    assert not np.isnan(gamma).any()
    assert np.all(gamma >= 1e-64)


def test_adapt_constant_objective_no_nan():
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=8)
    survival = APDSurvival(ref_dirs)
    survival.ideal = np.array([0.0, 0.0, 0.5])
    survival.nadir = np.array([1.0, 1.0, 0.5])

    survival.adapt()

    assert not np.isnan(survival.V).any()
    assert not np.isnan(survival.gamma).any()
    np.testing.assert_allclose(np.linalg.norm(survival.V, axis=1), 1.0)


def test_constant_objective_keeps_population():
    problem = Problem(n_var=5, n_obj=3, xl=0.0, xu=1.0)
    problem._evaluate = lambda x, out, *args, **kwargs: out.__setitem__(
        "F", np.column_stack([x[:, 0], 1 - np.sqrt(x[:, 0]) + x[:, 1], np.full(len(x), 0.5)])
    )
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=8)

    res = minimize(problem, RVEA(ref_dirs), ("n_gen", 30), seed=1, verbose=False)

    assert not np.isnan(res.F).any()
    assert len(res.F) > 1
