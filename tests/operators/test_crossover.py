import numpy as np
import pytest

from pymoo.operators.crossover.erx import ERX
from pymoo.operators.crossover.hux import HUX
from pymoo.operators.crossover.nox import NoCrossover
from pymoo.operators.crossover.ox import OrderCrossover
from pymoo.operators.crossover.spx import SPX

from pymoo.operators.crossover.dex import DEX

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.evaluator import Evaluator
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.crossover.ux import UX
from pymoo.operators.mutation.inversion import InversionMutation
from pymoo.operators.sampling.rnd import FloatRandomSampling, PermutationRandomSampling
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from pymoo.problems.single.traveling_salesman import create_random_tsp_problem


@pytest.mark.parametrize('crossover', [DEX(), SBX()])
def test_crossover_real(crossover):
    method = GA(pop_size=20, crossover=crossover)
    minimize(get_problem("sphere"), method, ("n_gen", 20))
    assert True


@pytest.mark.parametrize('crossover', [UX(), HUX(), SPX(), TwoPointCrossover()])
def test_crossover_bin(crossover):
    method = NSGA2(pop_size=20, crossover=crossover)
    minimize(get_problem("zdt5"), method, ("n_gen", 20))
    assert True


@pytest.mark.parametrize('crossover', [OrderCrossover(), ERX()])
def test_crossover_perm(crossover):
    method = GA(pop_size=20, crossover=crossover, mutation=InversionMutation(), sampling=PermutationRandomSampling())
    minimize(create_random_tsp_problem(10), method, ("n_gen", 20))
    assert True


@pytest.mark.parametrize('crossover', [NoCrossover(), NoCrossover(n_parents=2), NoCrossover(n_parents=2, n_offsprings=1), NoCrossover(n_parents=2, n_offsprings=3)])
def test_no_crossover(crossover):
    method = NSGA2(pop_size=20, crossover=crossover)
    minimize(get_problem("zdt1"), method, ("n_gen", 20))
    assert True




@pytest.mark.parametrize('n_parents, n_offsprings', [(1, 1), (2, 2), (2, 1), (2, 3)])
def test_no_crossover_returns_copies(n_parents, n_offsprings):
    problem = get_problem("zdt1", n_var=5)
    pop = Evaluator().eval(problem, FloatRandomSampling()(problem, 12, random_state=np.random.default_rng(1)))
    X = pop.get("X").copy()

    parents = np.arange(12).reshape(-1, n_parents)
    crossover = NoCrossover(n_parents=n_parents, n_offsprings=n_offsprings)
    off = crossover(problem, pop, parents, random_state=np.random.default_rng(1))
    assert len(off) == len(parents) * n_offsprings

    # each offspring has the variables of one of its parents, but is not evaluated yet
    for k, x in enumerate(off.get("X")):
        assert any(np.array_equal(x, X[i]) for i in parents[k // n_offsprings])
    assert all(len(ind.evaluated) == 0 for ind in off)

    # changing the offsprings must not change the parents
    off.set("X", off.get("X") + 1.0)
    np.testing.assert_array_equal(pop.get("X"), X)


@pytest.mark.parametrize('n_parents', [1, 2])
def test_no_crossover_evaluates_all_generations(n_parents):
    problem = get_problem("zdt1")
    method = NSGA2(pop_size=20, crossover=NoCrossover(n_parents=n_parents))
    res = minimize(problem, method, ("n_gen", 20), seed=1)

    assert res.algorithm.evaluator.n_eval == 20 * 20
    F = problem.evaluate(res.pop.get("X"), return_values_of=["F"])
    np.testing.assert_allclose(res.pop.get("F"), F)
