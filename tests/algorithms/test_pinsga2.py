import numpy as np
import pytest

from pymoo.algorithms.moo.pinsga2 import PINSGA2, AutomatedDM
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.problems import get_problem


class SumDM(AutomatedDM):
    """Prefers the solution with the smaller sum of objectives."""

    n_calls = 0

    def makeDecision(self, F):
        self.n_calls += 1
        a, b = F.sum(axis=1)
        return "a" if a < b else "b" if b < a else "c"



def test_starts_without_feasible_solutions():
    n_feasible = []
    algorithm = PINSGA2(pop_size=20, automated_dm=SumDM())
    problem = get_problem("tnk")
    res = minimize(
        problem,
        algorithm,
        ("n_gen", 25),
        callback=lambda algorithm: n_feasible.append(algorithm.pop.get("feas").sum()),
        seed=0,
    )

    assert n_feasible[0] == 0 and n_feasible[-1] == 20
    assert res.algorithm.automated_dm.n_calls > 0
    assert np.all(problem.evaluate(res.X, return_values_of=["G"]) <= 0)


@pytest.mark.parametrize("tau", [1, 10])
def test_never_finds_a_feasible_solution(tau):
    class Infeasible(Problem):
        def __init__(self):
            super().__init__(n_var=3, n_obj=2, n_ieq_constr=1, xl=0.0, xu=1.0)

        def _evaluate(self, x, out, *args, **kwargs):
            out["F"] = x[:, :2]
            out["G"] = 1 + x.sum(axis=1)

    res = minimize(Infeasible(), PINSGA2(pop_size=20, tau=tau, automated_dm=SumDM()), ("n_gen", 12), seed=1)

    assert res.X is None
    assert res.algorithm.n_gen - 1 == 12
    assert res.algorithm.automated_dm.n_calls == 0
