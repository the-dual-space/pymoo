"""NSGA-III algorithm for many-objective optimization."""

import warnings

import numpy as np
from numpy.linalg import LinAlgError

from pymoo.algorithms.base.genetic import GeneticAlgorithm
from pymoo.core.survival import Survival
from pymoo.docs import parse_doc_string
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.util import default_random_state
from pymoo.util.display.multi import MultiObjectiveOutput
from pymoo.util.misc import has_feasible
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


def _normalize_ref_dirs(niches):
    """Return unit-normalized reference directions of shape (n_niches, n_dim)."""
    niches = np.asarray(niches, dtype=np.float64)
    norms = np.linalg.norm(niches, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.ascontiguousarray(niches / norms, dtype=np.float64)


# =========================================================================================================
# Implementation
# =========================================================================================================


@default_random_state
def comp_by_cv_then_random(pop, P, random_state=None, **kwargs):
    n = P.shape[0]
    if n == 0:
        return np.empty((0, 1), dtype=int)

    a = P[:, 0]
    b = P[:, 1]

    cv = np.asarray(pop.get("CV"), dtype=np.float64)
    if cv.ndim > 1:
        cv = cv[:, 0]

    cv_a = cv[a]
    cv_b = cv[b]

    a_wins = cv_a < cv_b
    b_wins = cv_b < cv_a

    S = np.where(a_wins, a, b)
    ties = ~(a_wins | b_wins)
    n_ties = int(np.count_nonzero(ties))
    if n_ties > 0:
        S[ties] = np.where(random_state.random(n_ties) < 0.5, a[ties], b[ties])

    return S[:, None].astype(int, copy=False)


class NSGA3(GeneticAlgorithm):
    def __init__(
        self,
        ref_dirs,
        pop_size=None,
        sampling=FloatRandomSampling(),
        selection=TournamentSelection(func_comp=comp_by_cv_then_random),
        crossover=SBX(eta=30, prob=1.0),
        mutation=PM(eta=20),
        eliminate_duplicates=True,
        n_offsprings=None,
        output=MultiObjectiveOutput(),
        **kwargs,
    ):
        """Initialize the NSGA-III algorithm.

        Args:
            ref_dirs: {ref_dirs}
            pop_size: By default the population size is set to None which means that it will be
                equal to the number of reference directions. However, if desired this can be
                overwritten by providing a positive number.
            sampling: {sampling}
            selection: {selection}
            crossover: {crossover}
            mutation: {mutation}
            eliminate_duplicates: {eliminate_duplicates}
            n_offsprings: {n_offsprings}
            output: {output}
            **kwargs: Additional keyword arguments passed to the parent class.
        """
        self.ref_dirs = ref_dirs

        # in case of R-NSGA-3 they will be None - otherwise this will be executed
        if self.ref_dirs is not None:
            if pop_size is None:
                pop_size = len(self.ref_dirs)

            if pop_size < len(self.ref_dirs):
                print(
                    f"WARNING: pop_size={pop_size} is less than the number of reference directions ref_dirs={len(self.ref_dirs)}.\n"
                    "This might cause unwanted behavior of the algorithm. \n"
                    "Please make sure pop_size is equal or larger than the number of reference directions. "
                )

        if "survival" in kwargs:
            survival = kwargs["survival"]
            del kwargs["survival"]
        else:
            survival = ReferenceDirectionSurvival(ref_dirs)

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

    def _setup(self, problem, **kwargs):

        if self.ref_dirs is not None:
            if self.ref_dirs.shape[1] != problem.n_obj:
                raise Exception(
                    "Dimensionality of reference points must be equal to the number of objectives: %s != %s"
                    % (self.ref_dirs.shape[1], problem.n_obj)
                )

    def _set_optimum(self, **kwargs):
        if not has_feasible(self.pop):
            self.opt = self.pop[[np.argmin(self.pop.get("CV"))]]
        else:
            if len(self.survival.opt):
                self.opt = self.survival.opt


# =========================================================================================================
# Survival
# =========================================================================================================


class ReferenceDirectionSurvival(Survival):
    def __init__(self, ref_dirs):
        super().__init__(filter_infeasible=True)
        self.ref_dirs = ref_dirs
        self.opt = None
        self.norm = HyperplaneNormalization(ref_dirs.shape[1])
        self._cached_ref_dirs = None
        self._unit_ref_dirs_T = None
        self._unit_ref_dirs = None

    def _get_unit_ref_dirs(self):
        if self._cached_ref_dirs is not self.ref_dirs:
            unit = _normalize_ref_dirs(self.ref_dirs)
            self._unit_ref_dirs = unit
            self._unit_ref_dirs_T = np.ascontiguousarray(unit.T)
            self._cached_ref_dirs = self.ref_dirs
        return self._unit_ref_dirs, self._unit_ref_dirs_T

    def _do(self, problem, pop, n_survive, D=None, random_state=None, **kwargs):

        # attributes to be set after the survival
        F = pop.get("F")

        # calculate the fronts of the population
        fronts, rank = NonDominatedSorting().do(F, return_rank=True, n_stop_if_ranked=n_survive)
        non_dominated, last_front = fronts[0], fronts[-1]

        # update the hyperplane based boundary estimation
        hyp_norm = self.norm
        hyp_norm.update(F, nds=non_dominated)
        ideal, nadir = hyp_norm.ideal_point, hyp_norm.nadir_point

        #  consider only the population until we come to the splitting front
        I = np.concatenate(fronts)
        pop, rank, F = pop[I], rank[I], F[I]

        # update the front indices for the current population
        offset = 0
        for front in fronts:
            n_front = len(front)
            front[:] = np.arange(offset, offset + n_front)
            offset += n_front
        last_front = fronts[-1]

        # associate individuals to niches without materializing full (N, R) distance matrix
        unit_ref_dirs, unit_ref_dirs_T = self._get_unit_ref_dirs()
        niche_of_individuals, dist_to_niche, best_ind = _associate_to_niches_compact(
            F, self.ref_dirs, ideal, nadir, unit_ref_dirs=unit_ref_dirs, unit_ref_dirs_T=unit_ref_dirs_T
        )

        # attributes of a population
        pop.set("rank", rank, "niche", niche_of_individuals, "dist_to_niche", dist_to_niche)

        # set the optimum, first front and closest to all reference directions
        occupied = np.zeros(len(self.ref_dirs), dtype=bool)
        occupied[niche_of_individuals] = True
        closest = np.unique(best_ind[occupied])
        front0 = fronts[0]
        in_closest = np.zeros(len(pop), dtype=bool)
        in_closest[closest] = True
        opt_indices = front0[in_closest[front0]]
        self.opt = pop[opt_indices] if len(opt_indices) > 0 else pop[front0]

        # if we need to select individuals to survive
        if len(pop) > n_survive:
            # if there is only one front
            if len(fronts) == 1:
                n_remaining = n_survive
                until_last_front = np.array([], dtype=int)
                niche_count = np.zeros(len(self.ref_dirs), dtype=int)

            # if some individuals already survived
            else:
                until_last_front = np.concatenate(fronts[:-1])
                niche_count = calc_niche_count(len(self.ref_dirs), niche_of_individuals[until_last_front])
                n_remaining = n_survive - len(until_last_front)

            S = niching(
                pop[last_front],
                n_remaining,
                niche_count,
                niche_of_individuals[last_front],
                dist_to_niche[last_front],
                random_state=random_state,
            )

            survivors = np.concatenate((until_last_front, last_front[S]))
            pop = pop[survivors]

        return pop


@default_random_state
def niching(
    pop,
    n_remaining,
    niche_count,
    niche_of_individuals,
    dist_to_niche,
    random_state=None,
):
    n_pop = len(pop)
    if n_remaining <= 0 or n_pop == 0:
        return []
    n_remaining = min(n_remaining, n_pop)

    niche_arr = np.asarray(niche_of_individuals, dtype=np.intp)
    dist_arr = np.asarray(dist_to_niche, dtype=np.float64)
    has_nan_dist = bool(np.isnan(dist_arr).any())

    # Group candidate indices by niche once in O(N log N)
    order = np.argsort(niche_arr)
    sorted_niches = niche_arr[order]
    change = np.empty(n_pop + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    if n_pop > 1:
        change[1:-1] = sorted_niches[1:] != sorted_niches[:-1]
    starts = np.flatnonzero(change[:-1])
    active_niches = sorted_niches[starts]
    counts = np.diff(np.flatnonzero(change))
    n_active = len(active_niches)

    nc = niche_count.tolist()
    order_list = order.tolist()
    active_list = active_niches.tolist()
    starts_list = starts.tolist()
    counts_list = counts.tolist()
    dist_list = dist_arr.tolist()

    # Precompute minimum-distance candidate per active niche for niches with initial count 0
    best_by_niche = {}
    tied_by_niche = {}
    if not has_nan_dist:
        sorted_dists = dist_arr[order]
        min_dists = np.minimum.reduceat(sorted_dists, starts)
        is_min = sorted_dists == np.repeat(min_dists, counts)
        min_pos_sorted = np.flatnonzero(is_min)
        if len(min_pos_sorted) == n_active:
            best_arr = order[min_pos_sorted].tolist()
            for g in range(n_active):
                best_by_niche[active_list[g]] = best_arr[g]
        else:
            tie_counts = np.add.reduceat(is_min.astype(np.intp), starts)
            group_ids_sorted = np.repeat(np.arange(n_active, dtype=np.intp), counts)
            first_min_pos = np.empty(n_active, dtype=np.intp)
            first_min_pos[group_ids_sorted[min_pos_sorted]] = min_pos_sorted
            best_arr = order[first_min_pos].tolist()
            tied_groups = set(np.flatnonzero(tie_counts > 1).tolist())
            for g in range(n_active):
                r = active_list[g]
                best_by_niche[r] = best_arr[g]
                if g in tied_groups:
                    d_min = dist_list[best_arr[g]]
                    s = starts_list[g]
                    tied_by_niche[r] = [ind for ind in order_list[s : s + counts_list[g]] if dist_list[ind] == d_min]

    members_by_niche = {}
    buckets = {}
    for g in range(n_active):
        r = active_list[g]
        s = starts_list[g]
        members_by_niche[r] = order_list[s : s + counts_list[g]]
        c = nc[r]
        b = buckets.get(c)
        if b is None:
            buckets[c] = [r]
        else:
            b.append(r)

    rng_uniform = random_state.random
    rng_int = random_state.integers
    survivors = []

    while len(survivors) < n_remaining:
        min_c = min(buckets)
        bucket = buckets[min_c]
        b_len = len(bucket)
        need = n_remaining - len(survivors)
        k = min(b_len, need)

        # Partial Fisher-Yates draws k niches uniformly without replacement in O(k)
        if k < b_len:
            offsets = (rng_uniform(k) * np.arange(b_len, b_len - k, -1)).astype(np.intp).tolist()
            chosen_r = []
            for i, off in enumerate(offsets):
                if off >= b_len - i:
                    off = b_len - i - 1
                j = i + off
                r = bucket[j]
                bucket[j] = bucket[i]
                chosen_r.append(r)
            del bucket[:k]
        else:
            chosen_r = list(bucket)
            bucket.clear()

        if min_c == 0:
            new_bucket = buckets.get(1)
            for r in chosen_r:
                m = members_by_niche[r]
                if has_nan_dist:
                    best_pos = 0
                    best_d = dist_list[m[0]]
                    n_ties = 1
                    for pos in range(1, len(m)):
                        d = dist_list[m[pos]]
                        if d < best_d:
                            best_d = d
                            best_pos = pos
                            n_ties = 1
                        elif d == best_d:
                            n_ties += 1
                    chosen_pos = best_pos
                    if n_ties > 1:
                        pick = int(rng_int(n_ties))
                        seen = 0
                        for pos in range(len(m)):
                            if dist_list[m[pos]] == best_d:
                                if seen == pick:
                                    chosen_pos = pos
                                    break
                                seen += 1
                    ind = m[chosen_pos]
                    m[chosen_pos] = m[-1]
                    m.pop()
                elif r in tied_by_niche:
                    cands = [ind for ind in tied_by_niche[r] if ind in m]
                    if len(cands) == 1:
                        ind = cands[0]
                    else:
                        ind = cands[int(rng_int(len(cands)))]
                    m.remove(ind)
                else:
                    ind = best_by_niche[r]
                    if len(m) == 1:
                        m.clear()
                    else:
                        m.remove(ind)

                survivors.append(ind)
                nc[r] = 1
                if m:
                    if new_bucket is None:
                        new_bucket = [r]
                        buckets[1] = new_bucket
                    else:
                        new_bucket.append(r)
        else:
            lengths = np.fromiter((len(members_by_niche[r]) for r in chosen_r), dtype=np.intp, count=k)
            positions = (rng_uniform(k) * lengths).astype(np.intp).tolist()
            new_bucket = buckets.get(min_c + 1)
            for r, pos in zip(chosen_r, positions):
                m = members_by_niche[r]
                m_len = len(m)
                if pos >= m_len:
                    pos = m_len - 1
                ind = m[pos]
                m[pos] = m[-1]
                m.pop()
                survivors.append(ind)
                nc[r] = min_c + 1
                if m:
                    if new_bucket is None:
                        new_bucket = [r]
                        buckets[min_c + 1] = new_bucket
                    else:
                        new_bucket.append(r)

        if not bucket:
            del buckets[min_c]

    niche_count[:] = nc
    return survivors


def _normalize_objectives(F, ideal_point, nadir_point, utopian_epsilon=0.0):
    utopian_point = ideal_point - utopian_epsilon
    denom = nadir_point - utopian_point
    denom = np.where(denom == 0, 1e-12, denom)
    return np.ascontiguousarray((F - utopian_point) / denom, dtype=np.float64)


def _exact_dist_to_assigned_niche(N, niche_of_individuals, unit_niches):
    U_assigned = unit_niches[niche_of_individuals]
    proj = np.einsum("ij,ij->i", N, U_assigned)
    residual = N - proj[:, None] * U_assigned
    return np.sqrt(np.einsum("ij,ij->i", residual, residual))


def _associate_to_niches_compact(
    F, niches, ideal_point, nadir_point, utopian_epsilon=0.0, unit_ref_dirs=None, unit_ref_dirs_T=None
):
    N = _normalize_objectives(F, ideal_point, nadir_point, utopian_epsilon)
    n_points = N.shape[0]
    n_niches = niches.shape[0]

    if unit_ref_dirs is None or unit_ref_dirs_T is None:
        unit_ref_dirs = _normalize_ref_dirs(niches)
        unit_ref_dirs_T = np.ascontiguousarray(unit_ref_dirs.T)

    if n_points == 0 or n_niches == 0:
        return np.empty(n_points, dtype=int), np.empty(n_points, dtype=np.float64), np.empty(0, dtype=np.intp)

    p_norm2 = np.einsum("ij,ij->i", N, N)
    niche = np.empty(n_points, dtype=np.intp)
    best_val = np.full(n_niches, -np.inf, dtype=np.float64)
    best_ind = np.zeros(n_niches, dtype=np.intp)
    cols = np.arange(n_niches)

    # Keep per-tile (tile_size * n_niches) resident in L2 cache and below BLAS thread spin-up
    tile_size = max(1, min(n_points, 65536 // max(n_niches, 1), 64))
    for i0 in range(0, n_points, tile_size):
        i1 = min(i0 + tile_size, n_points)
        proj = N[i0:i1] @ unit_ref_dirs_T
        score = proj * proj
        score -= p_norm2[i0:i1, None]

        niche[i0:i1] = np.argmax(score, axis=1)

        tile_idx = np.argmax(score, axis=0)
        tile_max = score[tile_idx, cols]
        better = tile_max > best_val
        best_val[better] = tile_max[better]
        best_ind[better] = i0 + tile_idx[better]

    dist_to_niche = _exact_dist_to_assigned_niche(N, niche, unit_ref_dirs)
    return niche, dist_to_niche, best_ind


def associate_to_niches(F, niches, ideal_point, nadir_point, utopian_epsilon=0.0):
    N = _normalize_objectives(F, ideal_point, nadir_point, utopian_epsilon)
    n_points = N.shape[0]
    n_niches = niches.shape[0]
    unit_niches = _normalize_ref_dirs(niches)
    unit_niches_T = np.ascontiguousarray(unit_niches.T)

    p_norm2 = np.einsum("ij,ij->i", N, N)
    dist_sq = np.empty((n_points, n_niches), dtype=np.float64)
    tile_size = max(1, min(n_points, 65536 // max(n_niches, 1), 64))

    for i0 in range(0, n_points, tile_size):
        i1 = min(i0 + tile_size, n_points)
        proj = N[i0:i1] @ unit_niches_T
        np.multiply(proj, proj, out=proj)
        out = dist_sq[i0:i1]
        np.subtract(p_norm2[i0:i1, None], proj, out=out)
        np.maximum(out, 0.0, out=out)
        np.sqrt(out, out=out)

    niche_of_individuals = np.argmin(dist_sq, axis=1)
    dist_to_niche = _exact_dist_to_assigned_niche(N, niche_of_individuals, unit_niches)

    return niche_of_individuals, dist_to_niche, dist_sq


def calc_niche_count(n_niches, niche_of_individuals):
    if len(niche_of_individuals) == 0:
        return np.zeros(n_niches, dtype=int)
    counts = np.bincount(niche_of_individuals, minlength=n_niches)
    if len(counts) > n_niches:
        counts = counts[:n_niches]
    return counts.astype(int, copy=False)


# =========================================================================================================
# Normalization
# =========================================================================================================


class HyperplaneNormalization:
    def __init__(self, n_dim) -> None:
        super().__init__()
        self.ideal_point = np.full(n_dim, np.inf)
        self.worst_point = np.full(n_dim, -np.inf)
        self.nadir_point = None
        self.extreme_points = None
        weights = np.full((n_dim, n_dim), 1e6, dtype=np.float64)
        np.fill_diagonal(weights, 1.0)
        self._weights = weights

    def update(self, F, nds=None):
        # find or usually update the new ideal point - from feasible solutions
        np.minimum(self.ideal_point, F.min(axis=0), out=self.ideal_point)
        np.maximum(self.worst_point, F.max(axis=0), out=self.worst_point)

        # this decides whether only non-dominated points or all points are used to determine the extreme points
        F_nds = F if nds is None else F[nds, :]

        # find the extreme points for normalization
        self.extreme_points = get_extreme_points_c(F_nds, self.ideal_point, extreme_points=self.extreme_points)

        # find the intercepts for normalization and do backup if gaussian elimination fails
        worst_of_population = F.max(axis=0)
        worst_of_front = F_nds.max(axis=0)

        self.nadir_point = get_nadir_point(
            self.extreme_points,
            self.ideal_point,
            self.worst_point,
            worst_of_front,
            worst_of_population,
        )


def get_extreme_points_c(F, ideal_point, extreme_points=None):
    n_dim = F.shape[1]
    # calculate the asf which is used for the extreme point decomposition
    weights = np.full((n_dim, n_dim), 1e6, dtype=np.float64)
    np.fill_diagonal(weights, 1.0)

    # add the old extreme points to never lose them for normalization
    _F = F
    if extreme_points is not None:
        _F = np.concatenate([extreme_points, _F], axis=0)

    # use __F because we substitute small values to be 0
    __F = _F - ideal_point
    __F[__F < 1e-3] = 0

    # update the extreme points for the normalization having the lowest asf value each
    I = np.empty(n_dim, dtype=np.intp)
    for m in range(n_dim):
        I[m] = np.argmin(np.max(__F * weights[m], axis=1))

    extreme_points = _F[I, :]

    return extreme_points


def get_nadir_point(extreme_points, ideal_point, worst_point, worst_of_front, worst_of_population):
    try:
        # find the intercepts using gaussian elimination
        M = extreme_points - ideal_point
        b = np.ones(extreme_points.shape[1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plane = np.linalg.solve(M, b)
            with np.errstate(divide="ignore", invalid="ignore"):
                intercepts = 1 / plane

        nadir_point = ideal_point + intercepts

        # check if the hyperplane makes sense
        if not np.allclose(np.dot(M, plane), b) or np.any(intercepts <= 1e-6):
            raise LinAlgError()

        # if the nadir point should be larger than any value discovered so far set it to that value
        # NOTE: different to the proposed version in the paper
        b = nadir_point > worst_point
        nadir_point[b] = worst_point[b]

    except LinAlgError:
        # fall back to worst of front otherwise
        nadir_point = worst_of_front

    # if the range is too small set it to worst of population
    b = nadir_point - ideal_point <= 1e-6
    nadir_point[b] = worst_of_population[b]

    return nadir_point


parse_doc_string(NSGA3.__init__)
