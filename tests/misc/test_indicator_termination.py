"""Regression tests for IndicatorTermination."""

import numpy as np
import pytest

from pymoo.core.population import Population
from pymoo.indicators.hv import Hypervolume
from pymoo.indicators.igd import IGD
from pymoo.termination.indicator import IndicatorTermination


class _DummyAlgorithm:
    def __init__(self, F):
        self.opt = Population.new(F=np.asarray(F, dtype=float))


@pytest.mark.parametrize("initial_igd", [0.5, 0.2, 0.0])
def test_indicator_termination_minimize_already_satisfied_on_first_update(initial_igd):
    """When minimize threshold is met on the first update, IndicatorTermination must terminate without error."""
    pf = np.array([[0.0, 1.0], [1.0, 0.0]])
    if initial_igd == 0.0:
        F = pf
    else:
        F = np.array([[0.0, 1.0 + initial_igd], [1.0 + initial_igd, 0.0]])

    indicator = IGD(pf)
    actual = indicator.do(F)
    np.testing.assert_allclose(actual, initial_igd, atol=1e-12)

    term = IndicatorTermination(indicator, threshold=0.5, goal="minimize")
    progress = term.update(_DummyAlgorithm(F))

    assert progress == 1.0
    assert term.has_terminated()

    # A subsequent update that is still better than threshold must also stay terminated (not fail assert progress >= 0).
    F_worse = np.array([[0.0, 1.3], [1.3, 0.0]])  # IGD = 0.3 < 0.5
    assert term.update(_DummyAlgorithm(F_worse)) == 1.0
    assert term.has_terminated()


@pytest.mark.parametrize("initial_hv", [0.5, 0.75, 1.0])
def test_indicator_termination_maximize_already_satisfied_on_first_update(initial_hv):
    """When maximize threshold is met on the first update, IndicatorTermination must terminate without error."""
    indicator = Hypervolume(ref_point=np.array([1.0, 1.0]))
    # Single point (1 - sqrt(initial_hv), 1 - sqrt(initial_hv)) has exact HV = initial_hv.
    coord = 1.0 - np.sqrt(initial_hv)
    F = np.array([[coord, coord]])

    term = IndicatorTermination(indicator, threshold=0.5, goal="maximize")
    progress = term.update(_DummyAlgorithm(F))

    assert progress == 1.0
    assert term.has_terminated()

    # A subsequent even-higher HV must remain terminated rather than producing negative progress (AssertionError).
    assert term.update(_DummyAlgorithm(np.array([[0.0, 0.0]]))) == 1.0
    assert term.has_terminated()


def test_indicator_termination_progress_reaches_one_when_crossing_threshold():
    """Normal progress starting away from threshold must stay in [0, 1] and terminate once threshold is met."""
    pf = np.array([[0.0, 1.0], [1.0, 0.0]])
    ind = IGD(pf)

    # Minimize: starts at IGD=1.0 (> 0.5), moves to 0.75, then reaches 0.5 and 0.0.
    term_min = IndicatorTermination(ind, threshold=0.5, goal="minimize")
    p1 = term_min.update(_DummyAlgorithm(np.array([[0.0, 2.0], [2.0, 0.0]])))
    assert 0.0 <= p1 < 1.0
    assert not term_min.has_terminated()

    p2 = term_min.update(_DummyAlgorithm(np.array([[0.0, 1.75], [1.75, 0.0]])))
    assert 0.0 <= p2 <= 1.0

    p3 = term_min.update(_DummyAlgorithm(np.array([[0.0, 1.5], [1.5, 0.0]])))
    assert p3 == 1.0
    assert term_min.has_terminated()

    p4 = term_min.update(_DummyAlgorithm(pf))
    assert p4 == 1.0
    assert term_min.has_terminated()

    # Maximize: starts at HV=0.16 (< 0.5), moves to 0.36, then reaches 0.5 and 1.0.
    term_max = IndicatorTermination(Hypervolume(ref_point=np.array([1.0, 1.0])), threshold=0.5, goal="maximize")
    q1 = term_max.update(_DummyAlgorithm(np.array([[0.6, 0.6]])))
    assert 0.0 <= q1 < 1.0
    assert not term_max.has_terminated()

    q2 = term_max.update(_DummyAlgorithm(np.array([[0.4, 0.4]])))
    assert q1 < q2 <= 1.0

    q3 = term_max.update(_DummyAlgorithm(np.array([[0.0, 0.0]])))
    assert q3 == 1.0
    assert term_max.has_terminated()
