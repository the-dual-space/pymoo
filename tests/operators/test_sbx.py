"""Tests for the exchange semantics of the SBX crossover."""

import numpy as np
import pytest

from pymoo.operators.crossover.sbx import cross_sbx


@pytest.mark.parametrize("p1,p2", [(0.2, 0.8), (0.8, 0.2)])
@pytest.mark.parametrize("prob_bin", [0.0, 1.0])
def test_prob_bin_controls_exchange_for_both_parent_orders(p1, p2, prob_bin):
    n = 1000
    X = np.empty((2, n, 1))
    X[0], X[1] = p1, p2
    Q = cross_sbx(
        X,
        np.array([0.0]),
        np.array([1.0]),
        eta=np.full((n, 1), 30.0),
        prob_var=np.full((n, 1), 1.0),
        prob_bin=np.full((n, 1), prob_bin),
        random_state=np.random.default_rng(1),
    )
    c1 = Q[0, :, 0]
    share_near_parent1 = np.mean(np.abs(c1 - p1) < np.abs(c1 - p2))
    np.testing.assert_allclose(share_near_parent1, 1.0 - prob_bin)
