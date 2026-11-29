"""The bi-objective non-dominated sort must handle ties on the first objective.

The sweep assumes points are ordered by the first objective and, for equal values, by the second.
Ordering by the first objective alone leaves tied points in arbitrary order, so a dominated point
can land in the same front as the point that dominates it.
"""

import numpy as np

from pymoo.functions.standard.non_dominated_sorting import fast_non_dominated_sort

N_TRIALS = 200
MAX_POINTS = 12
N_F0_VALUES = 4


def fronts_as_sets(fronts):
    return [sorted(int(i) for i in front) for front in fronts]


def test_first_objective_ties_match_reference():
    rng = np.random.default_rng(1)
    for _ in range(N_TRIALS):
        n = int(rng.integers(2, MAX_POINTS))
        # many ties on F0, distinct F1 so that no two points are duplicates
        F = np.column_stack([rng.integers(0, N_F0_VALUES, n), rng.permutation(100)[:n]]).astype(float)

        expected = fronts_as_sets(fast_non_dominated_sort(F))
        actual = fronts_as_sets(fast_non_dominated_sort(F, native_biobj_sorting=True))

        assert actual == expected, F.tolist()
