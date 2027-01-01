"""Regression tests for DNSGA2 (specifically version='B' diversity mutation)."""

import numpy as np

from pymoo.algorithms.moo.dnsga2 import DNSGA2
from pymoo.core.mutation import Mutation
from pymoo.problems.multi.zdt import ZDT1


class _DynamicZDT1(ZDT1):
    def __init__(self):
        super().__init__(n_var=5)
        self.time = 0

    def _evaluate(self, x, out, *args, **kwargs):
        super()._evaluate(x, out, *args, **kwargs)
        out["F"] = out["F"] + self.time


class _MarkerMutation(Mutation):
    def __init__(self, fill_value=0.123456):
        super().__init__()
        self.fill_value = fill_value
        self.seen_random_states = []

    def _do(self, problem, X, random_state=None, **kwargs):
        self.seen_random_states.append(random_state)
        return np.full_like(X, self.fill_value, dtype=float)


def test_dnsga2_version_b_applies_mutation_and_forwards_random_state_on_change():
    """DNSGA2(version='B') must write mutated individuals back into pop[I] and pass self.random_state."""
    problem = _DynamicZDT1()
    marker = _MarkerMutation(0.123456)
    algo = DNSGA2(
        pop_size=10,
        version="B",
        perc_detect_change=1.0,
        perc_diversity=1.0,
        mutation=marker,
    )
    algo.setup(problem, termination=("n_gen", 3), seed=1)
    algo.next()

    seen_X = []
    n_mut_calls_before_mating = []
    orig_mating = algo.mating.do

    def _spy_mating(*args, **kwargs):
        n_mut_calls_before_mating.append(len(marker.seen_random_states))
        seen_X.append(args[1].get("X").copy())
        return orig_mating(*args, **kwargs)

    algo.mating.do = _spy_mating

    # Trigger an environmental change so version='B' diversity replacement executes.
    problem.time = 10.0
    algo.next()

    assert len(seen_X) == 1
    np.testing.assert_allclose(seen_X[0], 0.123456)
    assert n_mut_calls_before_mating == [1]
    assert marker.seen_random_states[0] is algo.random_state


def test_dnsga2_version_b_reproducible_with_seed():
    """DNSGA2(version='B') must produce identical results for two runs with the same seed."""
    results = []
    for _ in range(2):
        problem = _DynamicZDT1()
        algo = DNSGA2(
            pop_size=12,
            version="B",
            perc_detect_change=1.0,
            perc_diversity=0.5,
        )
        algo.setup(problem, termination=("n_gen", 3), seed=42)
        algo.next()
        problem.time = 10.0
        algo.next()
        results.append(algo.pop.get("X").copy())

    np.testing.assert_allclose(results[0], results[1])


def test_dnsga2_version_b_handles_empty_diversity_selection():
    """DNSGA2(version='B') must not crash when perc_diversity=0.0 selects zero individuals to mutate."""
    problem = _DynamicZDT1()
    algo = DNSGA2(
        pop_size=10,
        version="B",
        perc_detect_change=1.0,
        perc_diversity=0.0,
    )
    algo.setup(problem, termination=("n_gen", 3), seed=1)
    algo.next()
    problem.time = 10.0
    algo.next()

    assert len(algo.pop) == 10
    assert np.all(np.isfinite(algo.pop.get("F")))
