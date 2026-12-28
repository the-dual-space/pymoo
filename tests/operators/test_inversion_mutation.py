import numpy as np
import pytest

from pymoo.core.population import Population
from pymoo.operators.mutation.inversion import InversionMutation


@pytest.mark.parametrize("prob", [0.25, 0.5, 0.75, 1.0])
def test_mutation_probability_is_applied_once(prob):
    n = 4000
    pop = Population.new("X", np.tile(np.arange(10), (n, 1)))

    X = InversionMutation(prob=prob).do(None, pop, random_state=np.random.default_rng(1)).get("X")

    changed = np.any(X != np.arange(10), axis=1).mean()
    np.testing.assert_allclose(changed, prob, atol=0.03)
    assert all(sorted(x) == list(range(10)) for x in X)
