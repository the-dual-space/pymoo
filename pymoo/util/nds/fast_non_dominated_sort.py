"""Fast non-dominated sorting algorithm."""

from typing import Any, List

import numpy as np

from pymoo.util.dominator import Dominator


def fast_non_dominated_sort(
    F: Any,
    dominator: Any = None,
    epsilon: Any = None,
    *,
    n_stop_if_ranked: int | None = None,
    n_fronts: int | None = None,
    **kwargs: Any,
) -> List[List[int]]:
    """Perform fast non-dominated sorting on objectives.

    Args:
        F: Objective values array.
        dominator: Dominator instance for calculating domination matrix.
        epsilon: Tolerance for the domination relation.
        n_stop_if_ranked: Stop after a complete front reaches this many ranked points.
        n_fronts: Maximum number of fronts to return.
        **kwargs: Additional arguments.

    Returns:
        List of fronts, each containing indices of non-dominated solutions.
    """
    if n_fronts is not None and n_fronts <= 0:
        return []

    if dominator is None:
        dominator = Dominator()

    if epsilon is None:
        M = dominator.calc_domination_matrix(F)
    else:
        M = dominator.calc_domination_matrix(F, epsilon=float(epsilon))

    n = M.shape[0]

    fronts: List[List[int]] = []

    if n == 0:
        return fronts

    n_ranked = 0
    ranked = np.zeros(n, dtype=int)

    is_dominating: List[List[int]] = [[] for _ in range(n)]

    # storage for the number of solutions dominated this one
    n_dominated = np.zeros(n)

    current_front = []

    for i in range(n):
        for j in range(i + 1, n):
            rel = M[i, j]
            if rel == 1:
                is_dominating[i].append(j)
                n_dominated[j] += 1
            elif rel == -1:
                is_dominating[j].append(i)
                n_dominated[i] += 1

        if n_dominated[i] == 0:
            current_front.append(i)
            ranked[i] = 1.0
            n_ranked += 1

    # append the first front to the current front
    fronts.append(current_front)

    # Check both limits between fronts so ties are never split.
    while n_ranked < n:
        if n_fronts is not None and len(fronts) >= n_fronts:
            break
        if n_stop_if_ranked is not None and n_ranked >= n_stop_if_ranked:
            break

        next_front = []

        # for each individual in the current front
        for i in current_front:
            # all solutions that are dominated by this individuals
            for j in is_dominating[i]:
                n_dominated[j] -= 1
                if n_dominated[j] == 0:
                    next_front.append(j)
                    ranked[j] = 1.0
                    n_ranked += 1

        fronts.append(next_front)
        current_front = next_front

    return fronts
