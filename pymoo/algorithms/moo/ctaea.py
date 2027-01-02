"""C-TAEA: constrained two-archive evolutionary algorithm for multi-objective optimization."""

import heapq
import math

import numpy as np
from scipy.spatial.distance import cdist

from pymoo.algorithms.base.genetic import GeneticAlgorithm
from pymoo.core.population import Population
from pymoo.decomposition.asf import ASF
from pymoo.docs import parse_doc_string
from pymoo.functions import load_function
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.util import default_random_state
from pymoo.util.display.multi import MultiObjectiveOutput
from pymoo.util.misc import has_feasible, random_permutations
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


# =========================================================================================================
# Implementation
# Following original code by K. Li https://cola-laboratory.github.io/codes/CTAEA.zip
# =========================================================================================================


@default_random_state
def comp_by_cv_dom_then_random(pop, P, random_state=None, **kwargs):
    n_tournaments = P.shape[0]
    if n_tournaments == 0:
        return np.empty((0, 1), dtype=int)

    a = P[:, 0]
    b = P[:, 1]

    cv = pop.get("CV").ravel()
    a_feas = cv[a] <= 0.0
    b_feas = cv[b] <= 0.0

    S = np.empty(n_tournaments, dtype=np.intp)
    a_only = a_feas & ~b_feas
    b_only = ~a_feas & b_feas
    S[a_only] = a[a_only]
    S[b_only] = b[b_only]

    both_feas = a_feas & b_feas
    ties_mask = ~a_feas & ~b_feas

    if np.any(both_feas):
        bf_idx = np.flatnonzero(both_feas)
        F = pop.get("F")
        Fa = F[a[bf_idx]]
        Fb = F[b[bf_idx]]
        a_dom = np.all(Fa <= Fb, axis=1) & np.any(Fa < Fb, axis=1)
        b_dom = np.all(Fb <= Fa, axis=1) & np.any(Fb < Fa, axis=1)
        S[bf_idx[a_dom]] = a[bf_idx[a_dom]]
        S[bf_idx[b_dom]] = b[bf_idx[b_dom]]
        ties_mask[bf_idx[~(a_dom | b_dom)]] = True

    ties = np.flatnonzero(ties_mask)
    if ties.size > 0:
        if isinstance(random_state, np.random.Generator):
            pick_b = random_state.integers(0, 2, size=ties.size)
            S[ties] = np.where(pick_b == 0, a[ties], b[ties])
        else:
            for idx in ties:
                S[idx] = random_state.choice([a[idx], b[idx]])

    return S[:, None].astype(int, copy=False)


class RestrictedMating(TournamentSelection):
    """Restricted mating approach to balance convergence and diversity archives."""

    @default_random_state
    def _do(self, problem, Hm, n_select, n_parents, random_state=None, **kwargs):
        n_pop = len(Hm) // 2

        _, rank = NonDominatedSorting().do(Hm.get("F"), return_rank=True)

        Pc = (rank[:n_pop] == 0).sum() / len(Hm)
        Pd = (rank[n_pop:] == 0).sum() / len(Hm)

        # number of random individuals needed
        n_random = n_select * n_parents * self.pressure
        n_perms = math.ceil(n_random / n_pop)
        # get random permutations and reshape them
        P = random_permutations(n_perms, n_pop, random_state=random_state)[:n_random]
        P = np.reshape(P, (n_select * n_parents, self.pressure))
        if Pc <= Pd:
            # Choose from DA
            P[::n_parents, :] += n_pop
        pf = random_state.random(n_select)
        P[1::n_parents, :][pf >= Pc] += n_pop

        # compare using tournament function
        S = self.func_comp(Hm, P, random_state=random_state, **kwargs)

        return np.reshape(S, (n_select, n_parents))


class CADASurvival:
    def __init__(self, ref_dirs):
        self.ref_dirs = ref_dirs
        self.opt = None
        self.ideal_point = np.full(ref_dirs.shape[1], np.inf)
        self._decomposition = ASF()
        self._calc_perpendicular_distance = load_function("calc_perpendicular_distance")

    @default_random_state
    def do(self, _, pop, da, n_survive=None, random_state=None, **kwargs):
        # Store random_state for use in methods
        self.random_state = random_state
        # Offspring are last of merged population
        off = pop[-n_survive:]
        # Update ideal point
        self.ideal_point = np.min(np.vstack((self.ideal_point, off.get("F"))), axis=0)
        # Update CA
        pop = self._updateCA(pop, n_survive, random_state=random_state)
        # Update DA
        Hd = Population.merge(da, off)
        da = self._updateDA(pop, Hd, n_survive)
        return pop, da

    def _associate_niche(self, pop):
        """Associate each individual with its nearest reference direction."""
        F = pop.get("F")
        dist_matrix = self._calc_perpendicular_distance(F - self.ideal_point, self.ref_dirs)
        niche_of_individuals = np.argmin(dist_matrix, axis=1)
        pop.set("niche", niche_of_individuals)
        return niche_of_individuals

    def _associate(self, pop):
        """Associate each individual with a F vector and calculate decomposed fitness."""
        F = pop.get("F")
        dist_matrix = self._calc_perpendicular_distance(F - self.ideal_point, self.ref_dirs)
        niche_of_individuals = np.argmin(dist_matrix, axis=1)
        FV = self._decomposition.do(
            F,
            weights=self.ref_dirs[niche_of_individuals, :],
            ideal_point=self.ideal_point,
            weight_0=1e-4,
        )
        pop.set("niche", niche_of_individuals)
        pop.set("FV", FV)
        return niche_of_individuals, FV

    @default_random_state
    def _updateCA(self, pop, n_survive, random_state=None):
        """Update the Convergence archive (CA)."""
        CV = pop.get("CV").flatten()

        Sc = pop[CV == 0]  # ConstraintsAsObjective population
        if len(Sc) == n_survive:  # Exactly n_survive feasible individuals
            F = Sc.get("F")
            fronts, rank = NonDominatedSorting().do(F, return_rank=True)
            Sc.set("rank", rank)
            self.opt = Sc[fronts[0]]
            return Sc
        elif len(Sc) < n_survive:  # Not enough feasible individuals
            remainder = n_survive - len(Sc)
            # Solve sub-problem CV, tche
            SI = pop[CV > 0]
            f1 = SI.get("CV")
            _, f2 = self._associate(SI)
            sub_F = np.column_stack([f1, f2])
            fronts = NonDominatedSorting().do(sub_F, n_stop_if_ranked=remainder)
            I = []  # noqa: E741
            for front in fronts:
                if len(I) + len(front) <= remainder:
                    I.extend(front)
                else:
                    n_missing = remainder - len(I)
                    last_front_CV = np.argsort(f1.flatten()[front], kind="stable")
                    I.extend(front[last_front_CV[:n_missing]])
            SI = SI[I]
            S = Population.merge(Sc, SI)
            F = S.get("F")
            fronts, rank = NonDominatedSorting().do(F, return_rank=True)
            S.set("rank", rank)
            self.opt = S[fronts[0]]
            return S
        else:  # Too many feasible individuals
            F = Sc.get("F")
            # Filter by non-dominated sorting
            fronts, rank = NonDominatedSorting().do(F, return_rank=True, n_stop_if_ranked=n_survive)
            I = np.concatenate(fronts)  # noqa: E741
            S, rank, F = Sc[I], rank[I], F[I]
            if len(S) > n_survive:
                # Remove individual in most crowded niche and with worst fitness
                niche_of_individuals, FV = self._associate(S)
                n_ind = S.shape[0]
                if n_survive <= 0:
                    S, rank = S[:0], rank[:0]
                else:
                    survivors = np.ones(n_ind, dtype=bool)
                    _, inv = np.unique(niche_of_individuals, return_inverse=True)
                    inv_l = inv.tolist()
                    n_niches = int(inv.max()) + 1
                    niche_members: list[list[int]] = [[] for _ in range(n_niches)]
                    for idx, n_pos in enumerate(inv_l):
                        niche_members[n_pos].append(idx)

                    # Precompute pairwise distances and per-individual nearest-neighbor distances once
                    D = cdist(F, F)
                    np.fill_diagonal(D, np.inf)
                    min_d = D.min(axis=1)
                    min_d_l = min_d.tolist()
                    FV_l = FV.tolist()

                    def _eval_niche(c_niche: int) -> tuple[int, float, list[int] | None]:
                        crowdest = niche_members[c_niche]
                        m = len(crowdest)
                        if m == 1:
                            nw = crowdest[0]
                            return nw, FV_l[nw], None
                        if m == 2:
                            a_m, b_m = crowdest[0], crowdest[1]
                            fa, fb = FV_l[a_m], FV_l[b_m]
                            if fb > fa:
                                nw, fv_nw, om = b_m, fb, a_m
                            else:
                                nw, fv_nw, om = a_m, fa, b_m
                            diff = float(D[nw, om]) - min_d_l[nw]
                            if diff < 0 or (diff == 0 and (fa > nw or fb > nw)):
                                return nw, max(fa, fb), [0, 1]
                            return nw, fv_nw, None
                        if m == 3:
                            a_m, b_m, c_m = crowdest[0], crowdest[1], crowdest[2]
                            fa, fb, fc = FV_l[a_m], FV_l[b_m], FV_l[c_m]
                            if fa >= fb:
                                if fa >= fc:
                                    nw, fv_nw = a_m, fa
                                else:
                                    nw, fv_nw = c_m, fc
                            elif fb >= fc:
                                nw, fv_nw = b_m, fb
                            else:
                                nw, fv_nw = c_m, fc
                            md = min_d_l[nw]
                            v01 = float(D[a_m, b_m]) - md
                            v02 = float(D[a_m, c_m]) - md
                            v12 = float(D[b_m, c_m]) - md
                            if v01 <= v02 and v01 <= v12:
                                r_i, c_i, min_v, p0, p1 = 0, 1, v01, a_m, b_m
                            elif v02 <= v12:
                                r_i, c_i, min_v, p0, p1 = 0, 2, v02, a_m, c_m
                            else:
                                r_i, c_i, min_v, p1, p0 = 1, 2, v12, b_m, c_m
                            if min_v < 0 or (min_v == 0 and (FV_l[p0] > nw or FV_l[p1] > nw)):
                                return nw, max(FV_l[p0], FV_l[p1]), [r_i, c_i]
                            return nw, fv_nw, None

                        crowdest_arr = np.asarray(crowdest, dtype=np.intp)
                        nw = crowdest[int(FV[crowdest_arr].argmax())]
                        md = min_d_l[nw]
                        dist_in_niche = D[np.ix_(crowdest_arr, crowdest_arr)]
                        delta_d = dist_in_niche - md
                        min_d_i = np.unravel_index(int(np.argmin(delta_d, axis=None)), dist_in_niche.shape)
                        if (delta_d[min_d_i] < 0) or (
                            delta_d[min_d_i] == 0 and (FV[crowdest_arr[list(min_d_i)]] > nw).any()
                        ):
                            i0, i1 = crowdest[int(min_d_i[0])], crowdest[int(min_d_i[1])]
                            return nw, max(FV_l[i0], FV_l[i1]), [int(min_d_i[0]), int(min_d_i[1])]
                        return nw, FV_l[nw], None

                    # Cache pure niche evaluations (no RNG calls yet); invoke shuffle only for active crowdest niches
                    niche_cache: list[tuple[int, float, list[int] | None]] = [(0, 0.0, None)] * n_niches
                    active_count = [len(m) for m in niche_members]
                    niche_version = [0] * n_niches
                    heap: list[tuple[int, float, int, int]] = []
                    for c_niche in range(n_niches):
                        nw, fv_w, shuf_idx = _eval_niche(c_niche)
                        niche_cache[c_niche] = (nw, fv_w, shuf_idx)
                        heap.append((-active_count[c_niche], -fv_w, c_niche, 0))
                    heapq.heapify(heap)

                    n_alive = n_ind
                    heappop = heapq.heappop
                    heappush = heapq.heappush

                    while n_alive > n_survive:
                        target_cnt = -heap[0][0]
                        popped_candidates: list[tuple[float, int, int, float, list[int] | None, int]] = []
                        while heap and -heap[0][0] == target_cnt:
                            neg_cnt, neg_fv, c_niche, ver = heappop(heap)
                            if ver != niche_version[c_niche] or active_count[c_niche] != -neg_cnt:
                                continue
                            nw, fv_w, shuf_idx = niche_cache[c_niche]
                            popped_candidates.append((-neg_fv, c_niche, nw, fv_w, shuf_idx, ver))

                        # Apply shuffle in ascending niche order for candidates that need it
                        if len(popped_candidates) > 1 or popped_candidates[0][4] is not None:
                            popped_candidates.sort(key=lambda item: item[1])
                            worst_idx = -1
                            worst_niche = -1
                            worst_fit = -np.inf
                            for _, c_niche, nw, fv_w, shuf_idx, _ in popped_candidates:
                                if shuf_idx is not None:
                                    crowdest = niche_members[c_niche]
                                    shuf_order = list(shuf_idx)
                                    random_state.shuffle(shuf_order)
                                    cl0 = crowdest[shuf_order[0]]
                                    cl1 = crowdest[shuf_order[1]]
                                    nw = cl0 if FV_l[cl0] >= FV_l[cl1] else cl1
                                    fv_w = FV_l[nw]
                                if fv_w > worst_fit:
                                    worst_fit = fv_w
                                    worst_idx = nw
                                    worst_niche = c_niche
                        else:
                            _, worst_niche, worst_idx, _, _, _ = popped_candidates[0]

                        survivors[worst_idx] = False
                        n_alive -= 1
                        niche_members[worst_niche].remove(worst_idx)
                        active_count[worst_niche] -= 1
                        niche_version[worst_niche] += 1

                        # Contiguous row read: only alive points whose nearest neighbor was worst_idx change min_d
                        affected = np.flatnonzero(survivors & (D[worst_idx] == min_d))
                        dirty_niches: set[int] = set()
                        if niche_members[worst_niche]:
                            dirty_niches.add(worst_niche)
                        if affected.size > 0:
                            new_mins = D[affected][:, survivors].min(axis=1)
                            min_d[affected] = new_mins
                            for u, v in zip(affected.tolist(), new_mins.tolist()):
                                min_d_l[u] = v
                                u_niche = inv_l[u]
                                dirty_niches.add(u_niche)

                        for c_dirty in dirty_niches:
                            members = niche_members[c_dirty]
                            if members:
                                if c_dirty != worst_niche:
                                    niche_version[c_dirty] += 1
                                nw_d, fv_d, shuf_d = _eval_niche(c_dirty)
                                niche_cache[c_dirty] = (nw_d, fv_d, shuf_d)
                                heappush(heap, (-len(members), -fv_d, c_dirty, niche_version[c_dirty]))

                        # Re-push untouched non-winning popped candidates
                        for _, c_niche, _, fv_w, _, ver in popped_candidates:
                            if c_niche not in dirty_niches and c_niche != worst_niche:
                                heappush(heap, (-active_count[c_niche], -fv_w, c_niche, ver))

                    S, rank = S[survivors], rank[survivors]
            S.set("rank", rank)
            self.opt = S[rank == 0]
            return S

    def _updateDA(self, pop, Hd, n_survive):
        """Update the Diversity archive (DA)."""
        niche_Hd, FV = self._associate(Hd)
        niche_CA = self._associate_niche(pop)

        n_niches = min(n_survive, len(self.ref_dirs))
        ca_counts = np.bincount(niche_CA, minlength=n_niches)
        da_buckets: list[list[int]] = [[] for _ in range(n_niches)]
        for idx, n_id in enumerate(niche_Hd.tolist()):
            if 0 <= n_id < n_niches:
                da_buckets[n_id].append(idx)

        F_Hd = Hd.get("F")
        nds = NonDominatedSorting()

        itr = 1
        S: list[int] = []
        while len(S) < n_survive:
            progressed = False
            for i in np.flatnonzero(ca_counts[:n_niches] < itr).tolist():
                if len(S) == n_survive:
                    break
                bucket = da_buckets[i]
                need = itr - int(ca_counts[i])
                for _ in range(need):
                    if not bucket or len(S) == n_survive:
                        break
                    progressed = True
                    F_sub = F_Hd[bucket]
                    nd = nds.do(F_sub, only_non_dominated_front=True, n_stop_if_ranked=0)
                    best_pos = int(nd[int(np.argmin(FV[np.asarray(bucket, dtype=np.intp)[nd]]))])
                    S.append(bucket.pop(best_pos))
            if not progressed:
                break
            itr += 1
        return Hd[S]


class CTAEA(GeneticAlgorithm):
    def __init__(
        self,
        ref_dirs,
        sampling=FloatRandomSampling(),
        selection=RestrictedMating(func_comp=comp_by_cv_dom_then_random),
        crossover=SBX(n_offsprings=1, eta=30, prob=1.0),
        mutation=PM(prob_var=None, eta=20),
        eliminate_duplicates=True,
        output=MultiObjectiveOutput(),
        **kwargs,
    ):
        """C-TAEA algorithm.

        Args:
            ref_dirs: {ref_dirs}
            sampling: {sampling}
            selection: {selection}
            crossover: {crossover}
            mutation: {mutation}
            eliminate_duplicates: {eliminate_duplicates}
            output: The display output used to report optimization progress.
            **kwargs: Additional keyword arguments forwarded to the base algorithm.
        """
        self.ref_dirs = ref_dirs
        pop_size = len(ref_dirs)

        if "survival" in kwargs:
            survival = kwargs["survival"]
            del kwargs["survival"]
        else:
            survival = CADASurvival(ref_dirs)

        # Initialize diversity archives
        self.da = None

        super().__init__(
            pop_size=pop_size,
            sampling=sampling,
            selection=selection,
            crossover=crossover,
            mutation=mutation,
            survival=survival,
            eliminate_duplicates=eliminate_duplicates,
            n_offsprings=pop_size,
            output=output,
            **kwargs,
        )

    def _setup(self, problem, **kwargs):

        if self.ref_dirs is not None and self.ref_dirs.shape[1] != problem.n_obj:
            raise Exception(
                "Dimensionality of reference points must be equal to the number of objectives: %s != %s"
                % (self.ref_dirs.shape[1], problem.n_obj)
            )

    def _initialize_infill(self):
        return self.initialization.do(self.problem, self.pop_size, algorithm=self, random_state=self.random_state)

    def _initialize_advance(self, infills=None, **kwargs):
        super()._initialize_advance(infills, **kwargs)
        self.pop, self.da = self.survival.do(
            self.problem,
            self.pop,
            Population(),
            n_survive=len(self.pop),
            algorithm=self,
            random_state=self.random_state,
        )

    def _infill(self):
        Hm = Population.merge(self.pop, self.da)
        return self.mating.do(
            self.problem,
            Hm,
            n_offsprings=self.n_offsprings,
            algorithm=self,
            random_state=self.random_state,
        )

    def _advance(self, infills=None, **kwargs):
        assert infills is not None, "This algorithms uses the AskAndTell interface thus infills must to be provided."
        pop = Population.merge(self.pop, infills)
        self.pop, self.da = self.survival.do(
            self.problem,
            pop,
            self.da,
            self.pop_size,
            algorithm=self,
            random_state=self.random_state,
        )

    def _set_optimum(self, **kwargs):
        if not has_feasible(self.pop):
            self.opt = self.pop[[np.argmin(self.pop.get("CV"))]]
        else:
            self.opt = self.survival.opt


parse_doc_string(CTAEA.__init__)
