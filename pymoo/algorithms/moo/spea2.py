"""Strength Pareto Evolutionary Algorithm 2 (SPEA2)."""

import heapq

import numpy as np

from pymoo.algorithms.base.genetic import GeneticAlgorithm
from pymoo.algorithms.moo.nsga3 import HyperplaneNormalization
from pymoo.core.survival import Survival
from pymoo.docs import parse_doc_string
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.termination.default import DefaultMultiObjectiveTermination
from pymoo.util import default_random_state
from pymoo.util.display.multi import MultiObjectiveOutput
from pymoo.util.dominator import Dominator
from pymoo.util.misc import vectorized_cdist


def _truncation_candidate(dists, survivors):
    """Return the local index of the SPEA2 survivor to truncate.

    SPEA2 compares the sorted distance vectors lexicographically when the
    archive contains too many non-dominated solutions. This uses the nearest
    distance first and, in tie cases, the second nearest distance, then the
    third nearest distance, and so on.
    """
    D = dists[np.ix_(survivors, survivors)]
    return np.lexsort(np.sort(D, axis=1).T[::-1])[0]


def _truncate_survivors(dists, survivors, n_survive):
    """Iteratively truncate survivors to ``n_survive`` using exact SPEA2 ordering.

    Maintains each survivor's 1st and 2nd nearest alive neighbors incrementally
    with reverse watch lists and a min-heap, falling back to progressive
    lexicographic tie-breaking only when both nearest distances tie. This
    matches repeated ``np.lexsort(np.sort(D, axis=1).T[::-1])[0]`` bit-for-bit
    while reducing truncation from O(K * N^2 log N) to O(N^2 log N).
    """
    if n_survive <= 0:
        return np.empty(0, dtype=np.intp)

    n = len(survivors)
    if n <= n_survive:
        return np.asarray(survivors, dtype=np.intp)

    D = np.array(dists[np.ix_(survivors, survivors)], dtype=np.float64, copy=True)
    np.fill_diagonal(D, np.inf)

    if n == 1:
        return np.asarray(survivors[:1], dtype=np.intp)

    order = np.argsort(D, axis=1, kind="quicksort")
    sdists = np.take_along_axis(D, order, axis=1)

    nbr0 = order[:, 0].tolist()
    nbr1 = order[:, 1].tolist()
    d0 = sdists[:, 0].tolist()
    d1 = sdists[:, 1].tolist()

    last = n - 1
    ptr1 = [1] * n
    alive = [True] * n

    watchers: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        watchers[nbr0[i]].append(i)
        if nbr1[i] != i:
            watchers[nbr1[i]].append(i)

    heap = list(zip(d0, d1, range(n)))
    heapq.heapify(heap)

    n_alive = n
    heappop = heapq.heappop
    heappush = heapq.heappush

    while n_alive > n_survive:
        while True:
            h0, h1, u = heappop(heap)
            if alive[u] and d0[u] == h0 and d1[u] == h1:
                break

        tied = [u]
        while heap:
            nh0, nh1, nu = heap[0]
            if not (alive[nu] and d0[nu] == nh0 and d1[nu] == nh1):
                heappop(heap)
                continue
            if nh0 == h0 and nh1 == h1:
                heappop(heap)
                tied.append(nu)
            else:
                break

        if len(tied) == 1:
            rem = u
        else:
            tied.sort()
            cands = tied
            depth = 2
            max_depth = n_alive - 1
            while len(cands) > 1 and depth < max_depth:
                best_val = float("inf")
                vals = []
                for i in cands:
                    need = depth - 1
                    p_start = ptr1[i] + 1
                    if p_start >= last:
                        vals.append(float("inf"))
                        continue
                    row_ord = order[i]
                    p = p_start
                    while p < last:
                        if alive[int(row_ord[p])]:
                            need -= 1
                            if need == 0:
                                v = float(sdists[i, p])
                                vals.append(v)
                                if v < best_val:
                                    best_val = v
                                break
                        p += 1
                    else:
                        vals.append(float("inf"))
                cands = [i for i, v in zip(cands, vals) if v == best_val]
                depth += 1
            rem = cands[0]
            for i in tied:
                if i != rem:
                    heappush(heap, (d0[i], d1[i], i))

        alive[rem] = False
        n_alive -= 1

        ws = watchers[rem]
        if ws:
            watchers[rem] = []
            for i in ws:
                if not alive[i]:
                    continue
                if nbr0[i] == rem:
                    nbr0[i] = nbr1[i]
                    d0[i] = d1[i]
                    p = ptr1[i]
                    if p < last:
                        p += 1
                        row_ord = order[i]
                        while p < last and not alive[int(row_ord[p])]:
                            p += 1
                        ptr1[i] = p
                        new_u1 = int(row_ord[p])
                        nbr1[i] = new_u1
                        new_d1 = float(sdists[i, p])
                        d1[i] = new_d1
                        if new_u1 != i:
                            watchers[new_u1].append(i)
                        heappush(heap, (d0[i], new_d1, i))
                    else:
                        heappush(heap, (d0[i], d1[i], i))
                elif nbr1[i] == rem:
                    p = ptr1[i] + 1
                    row_ord = order[i]
                    while p < last and not alive[int(row_ord[p])]:
                        p += 1
                    ptr1[i] = p
                    new_u1 = int(row_ord[p])
                    nbr1[i] = new_u1
                    new_d1 = float(sdists[i, p])
                    d1[i] = new_d1
                    if new_u1 != i:
                        watchers[new_u1].append(i)
                    heappush(heap, (d0[i], new_d1, i))

    return np.asarray([survivors[i] for i in range(n) if alive[i]], dtype=np.intp)


# ---------------------------------------------------------------------------------------------------------
# Environmental Survival (in the original paper it is referred to as archiving)
# ---------------------------------------------------------------------------------------------------------


class SPEA2Survival(Survival):
    def __init__(self, normalize=False, filter_infeasible=True):
        super().__init__(filter_infeasible)

        # whether the survival should considered normalized distance or just raw
        self.normalize = normalize

        # an object keeping track of normalization points
        self.norm = None

    def _do(self, problem, pop, *args, n_survive=None, **kwargs):

        if len(pop) == 0:
            return pop

        # get the objective space values and objects
        F = pop.get("F").astype(float, copy=False)

        # the domination matrix to see the relation for each solution to another
        M = Dominator().calc_domination_matrix(F)

        # the number of solutions each individual dominates
        S = (M == 1).sum(axis=1)

        # the raw fitness of each solution - strength of its dominators
        R = np.dot(M == -1, S)

        # determine what k-th nearest neighbor to consider
        k = int(np.sqrt(len(pop)))
        if k >= len(pop):
            k = len(pop) - 1

        # if normalization is enabled keep track of ideal and nadir
        if self.normalize:
            # initialize the first time and then always update the boundary points
            if self.norm is None:
                self.norm = HyperplaneNormalization(F.shape[1])
            self.norm.update(F)

            ideal, nadir = self.norm.ideal_point, self.norm.nadir_point
            denom = nadir - ideal
            denom = np.where(denom == 0.0, 1e-32, denom)

            _F = (F - ideal) / denom
            dists = vectorized_cdist(_F, _F, fill_diag_with_inf=True)

        # if no normalize is required simply use the F values from the population
        else:
            dists = vectorized_cdist(F, F, fill_diag_with_inf=True)

        # the distances sorted for each individual
        sdists = np.sort(dists, axis=1)

        # inverse distance as part of the fitness
        D = 1 / (sdists[:, k] + 2)

        # the actual fitness value used to determine who survives
        SPEA_F = R + D

        # get all the non-dominated solutions
        is_survivor = np.all(M >= 0, axis=1)
        survivors = np.flatnonzero(is_survivor)

        # if we normalize give boundary points most importance - give the boundary points in the nds set the lowest fit.
        if self.normalize and survivors.size > 0:
            I = vectorized_cdist(self.norm.extreme_points, F[survivors]).argmin(axis=1)  # noqa: E741
            SPEA_F[survivors[I]] = -1.0

        # set all the attributes to the population
        pop.set(SPEA_F=SPEA_F, SPEA_R=R, SPEA_D=D)

        # identify the remaining individuals to choose from
        rem = np.flatnonzero(~is_survivor)

        # if not enough solutions, will up by F
        if len(survivors) < n_survive:
            # sort them by the fitness values (lower is better) and append them
            rem_by_F = rem[SPEA_F[rem].argsort(kind="stable")]
            survivors = np.concatenate([survivors, rem_by_F[: n_survive - len(survivors)]])

        # if too many, delete based on distances
        elif len(survivors) > n_survive:
            survivors = _truncate_survivors(dists, survivors, n_survive)

        return pop[survivors]


# ---------------------------------------------------------------------------------------------------------
# Binary Tournament Selection
# ---------------------------------------------------------------------------------------------------------


@default_random_state
def spea_binary_tournament(pop, P, algorithm, random_state=None, **kwargs):
    n_tournaments, n_parents = P.shape

    if n_parents != 2:
        raise ValueError("Only implemented for binary tournament!")

    if n_tournaments == 0:
        return np.empty((0, 1), dtype=int)

    a = P[:, 0]
    b = P[:, 1]

    problem = getattr(algorithm, "problem", None) if algorithm is not None else None
    if problem is not None:
        has_constr = problem.has_constraints()
    else:
        has_constr = len(pop) > 0 and pop[0].has("CV")

    if has_constr:
        cv = pop.get("CV").ravel()
        a_cv = cv[a]
        b_cv = cv[b]
        infeas = (a_cv > 0.0) | (b_cv > 0.0)
        a_val = np.where(infeas, a_cv, 0.0)
        b_val = np.where(infeas, b_cv, 0.0)
        feas = ~infeas
        if np.any(feas):
            spea_f = pop.get("SPEA_F")
            a_val[feas] = spea_f[a[feas]]
            b_val[feas] = spea_f[b[feas]]
    else:
        spea_f = pop.get("SPEA_F")
        a_val = spea_f[a]
        b_val = spea_f[b]

    S = np.where(a_val < b_val, a, b)
    ties = np.flatnonzero(a_val == b_val)
    if ties.size > 0:
        if isinstance(random_state, np.random.Generator):
            pick_b = random_state.integers(0, 2, size=ties.size)
            S[ties] = np.where(pick_b == 0, a[ties], b[ties])
        else:
            for idx in ties:
                S[idx] = random_state.choice([a[idx], b[idx]])

    return S[:, None].astype(int, copy=False)


# ---------------------------------------------------------------------------------------------------------
# Algorithm
# ---------------------------------------------------------------------------------------------------------


class SPEA2(GeneticAlgorithm):
    def __init__(
        self,
        pop_size=100,
        sampling=FloatRandomSampling(),
        selection=TournamentSelection(spea_binary_tournament),
        crossover=SBX(),
        mutation=PM(),
        survival=SPEA2Survival(normalize=True),
        eliminate_duplicates=True,
        n_offsprings=None,
        output=MultiObjectiveOutput(),
        **kwargs,
    ):
        """SPEA2 - Strength Pareto EA 2.

        Args:
            pop_size: {pop_size}
            sampling: {sampling}
            selection: {selection}
            crossover: {crossover}
            mutation: {mutation}
            survival: {survival}
            eliminate_duplicates: {eliminate_duplicates}
            n_offsprings: {n_offsprings}
            output: {output}
            **kwargs: Additional keyword arguments passed to the parent class.

        """
        super().__init__(
            pop_size=pop_size,
            sampling=sampling,
            selection=selection,
            crossover=crossover,
            mutation=mutation,
            survival=survival,
            eliminate_duplicates=eliminate_duplicates,
            n_offsprings=n_offsprings,
            output=output,
            advance_after_initial_infill=True,
            **kwargs,
        )
        self.termination = DefaultMultiObjectiveTermination()


parse_doc_string(SPEA2.__init__)
