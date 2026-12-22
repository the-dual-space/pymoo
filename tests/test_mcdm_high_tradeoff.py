import numpy as np

from pymoo.mcdm.high_tradeoff import HighTradeoffPoints


def test_high_tradeoff_points_uses_epsilon():
    # epsilon is the neighbour radius: a tiny radius (expanded only to the
    # minimum neighbour count) and a radius covering the whole front must
    # not give the same trade-off points on this front. Before the fix both
    # silently used the hardcoded default radius of 0.125.
    rng = np.random.default_rng(0)
    fronts = []
    for _ in range(6):
        x = np.linspace(0, 1, 30)
        fronts.append(np.column_stack([x, (1 - x) ** 2]) + rng.normal(0, 0.01, (30, 2)))
    F = fronts[-1]

    assert HighTradeoffPoints(epsilon=0.01).do(F).tolist() == [22]
    assert HighTradeoffPoints(epsilon=10.0).do(F).tolist() == [15]
