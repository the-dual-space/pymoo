import numpy as np
import pytest

from pymoo.indicators.rmetric import RMetric
from pymoo.problems import get_problem


@pytest.mark.parametrize("delta", [0.05, 0.2, 0.4])
def test_rigd_of_the_pareto_front_is_zero_for_any_delta(delta):
    problem = get_problem("zdt1")
    pf = problem.pareto_front(n_pareto_points=101)
    ref_points = np.array([[0.25, 0.5]])

    rigd, _ = RMetric(problem, ref_points, delta=delta, pf=pf).do(pf)

    np.testing.assert_allclose(rigd, 0.0, atol=1e-8)
