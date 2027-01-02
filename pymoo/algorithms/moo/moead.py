"""MOEA/D decomposition-based multi-objective algorithm and its parallel variant."""

import numpy as np
from scipy.spatial.distance import cdist

from pymoo.algorithms.base.genetic import GeneticAlgorithm
from pymoo.core.algorithm import LoopwiseAlgorithm
from pymoo.core.duplicate import NoDuplicateElimination
from pymoo.core.individual import Individual
from pymoo.core.mating import Mating
from pymoo.core.population import Population
from pymoo.core.repair import NoRepair
from pymoo.core.selection import Selection
from pymoo.core.variable import Real, get
from pymoo.decomposition.pbi import PBI
from pymoo.decomposition.tchebicheff import Tchebicheff
from pymoo.decomposition.weighted_sum import WeightedSum
from pymoo.docs import parse_doc_string
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.util.display.multi import MultiObjectiveOutput
from pymoo.util.reference_direction import default_ref_dirs


class NeighborhoodSelection(Selection):
    def __init__(self, prob=1.0) -> None:
        super().__init__()
        self.prob = Real(prob, bounds=(0.0, 1.0))

    def _do(
        self,
        problem,
        pop,
        n_select,
        n_parents,
        neighbors=None,
        random_state=None,
        **kwargs,
    ):
        assert n_select == len(neighbors)
        P = np.empty((n_select, n_parents), dtype=np.intp)
        if n_select == 0:
            return P

        prob = get(self.prob, size=n_select)
        pop_len = len(pop)
        neighbors_arr = np.asarray(neighbors, dtype=np.intp)

        if n_parents == 2:
            rng_u = random_state.random
            use_nbr = rng_u(n_select) < prob
            nbr_idx = np.flatnonzero(use_nbr)
            if len(nbr_idx) > 0:
                nbr_arr = neighbors_arr[nbr_idx]
                t_len = nbr_arr.shape[1]
                if t_len < 2:
                    raise ValueError("Neighborhood size must be at least n_parents.")
                i = (rng_u(len(nbr_idx)) * t_len).astype(np.intp)
                j = (rng_u(len(nbr_idx)) * (t_len - 1)).astype(np.intp)
                j += j >= i
                rows = np.arange(len(nbr_idx))
                P[nbr_idx, 0] = nbr_arr[rows, i]
                P[nbr_idx, 1] = nbr_arr[rows, j]

            glob_idx = np.flatnonzero(~use_nbr)
            n_glob = len(glob_idx)
            if n_glob > 0:
                if pop_len < 2:
                    raise ValueError("Population size must be at least n_parents.")
                i = (rng_u(n_glob) * pop_len).astype(np.intp)
                j = (rng_u(n_glob) * (pop_len - 1)).astype(np.intp)
                j += j >= i
                P[glob_idx, 0] = i
                P[glob_idx, 1] = j

            return P

        rng_u = random_state.random
        for k in range(n_select):
            if rng_u() < prob[k]:
                nbr = neighbors[k]
                t_len = len(nbr)
                if t_len < n_parents:
                    raise ValueError("Neighborhood size must be at least n_parents.")
                P[k] = random_state.choice(nbr, n_parents, replace=False)
            else:
                if pop_len < n_parents:
                    raise ValueError("Population size must be at least n_parents.")
                P[k] = random_state.choice(pop_len, n_parents, replace=False)

        return P


def _select_two_distinct(pool_len, rng_u):
    i = int(rng_u() * pool_len)
    j = int(rng_u() * (pool_len - 1))
    if j >= i:
        j += 1
    return i, j


def _sbx_single_pair(x0, x1, xl, xu, fixed_mask, eta, prob_var, prob_bin, rng):
    """Exact SBX crossover on a single pair of parent vectors (returns one randomly chosen child)."""
    cross = rng.random(x0.shape[0]) < prob_var
    idx = np.flatnonzero(cross)
    if len(idx) == 0:
        return x0.copy()

    p1 = x0[idx]
    p2 = x1[idx]
    valid = (np.abs(p2 - p1) > 1.0e-14) & (~fixed_mask[idx])
    if not valid.all():
        idx = idx[valid]
        if len(idx) == 0:
            return x0.copy()
        p1 = x0[idx]
        p2 = x1[idx]

    exchange = rng.random() < prob_bin
    base = x1 if exchange else x0
    other = x0 if exchange else x1
    out = base.copy()
    if len(idx) < x0.shape[0]:
        out[~cross] = other[~cross]

    y1 = np.minimum(p1, p2)
    y2 = np.maximum(p1, p2)
    delta = y2 - y1
    inv_delta = 1.0 / delta
    eta_p1 = eta + 1.0
    inv_eta_p1 = 1.0 / eta_p1
    mid = 0.5 * (y1 + y2)

    rand = rng.random(len(idx))

    beta = 1.0 + 2.0 * (y1 - xl[idx]) * inv_delta
    alpha = 2.0 - np.power(beta, -eta_p1)
    m = rand <= (1.0 / alpha)
    ra = rand * alpha
    betaq = np.empty_like(rand)
    if m.any():
        betaq[m] = np.power(ra[m], inv_eta_p1)
    nm = ~m
    if nm.any():
        betaq[nm] = np.power(1.0 / (2.0 - ra[nm]), inv_eta_p1)
    c1 = mid - 0.5 * betaq * delta

    beta = 1.0 + 2.0 * (xu[idx] - y2) * inv_delta
    alpha = 2.0 - np.power(beta, -eta_p1)
    m = rand <= (1.0 / alpha)
    ra = rand * alpha
    if m.any():
        betaq[m] = np.power(ra[m], inv_eta_p1)
    nm = ~m
    if nm.any():
        betaq[nm] = np.power(1.0 / (2.0 - ra[nm]), inv_eta_p1)
    c2 = mid + 0.5 * betaq * delta

    child = np.where(y1 == p1, c2, c1) if exchange else np.where(y1 == p1, c1, c2)
    np.clip(child, xl[idx], xu[idx], out=child)
    out[idx] = child
    return out


def _pm_single(x, xl, xu, span, fixed_mask, eta, prob_var, rng):
    """Exact polynomial mutation on a single vector."""
    mut = rng.random(x.shape[0]) < prob_var
    if fixed_mask is not None:
        mut &= ~fixed_mask
    idx = np.flatnonzero(mut)
    n_mut = len(idx)
    if n_mut == 0:
        return x

    xv = x[idx]
    _xl = xl[idx]
    _xu = xu[idx]
    _span = span[idx]

    eta_p1 = eta + 1.0
    mut_pow = 1.0 / eta_p1
    rand = rng.random(n_mut)
    mask = rand <= 0.5

    deltaq = np.empty(n_mut, dtype=np.float64)
    if mask.all():
        delta1 = (xv - _xl) / _span
        val = 2.0 * rand + (1.0 - 2.0 * rand) * np.power(1.0 - delta1, eta_p1)
        deltaq = np.power(val, mut_pow) - 1.0
    elif not mask.any():
        delta2 = (_xu - xv) / _span
        val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * np.power(1.0 - delta2, eta_p1)
        deltaq = 1.0 - np.power(val, mut_pow)
    else:
        delta1 = (xv - _xl) / _span
        delta2 = (_xu - xv) / _span
        r1 = rand[mask]
        val1 = 2.0 * r1 + (1.0 - 2.0 * r1) * np.power(1.0 - delta1[mask], eta_p1)
        deltaq[mask] = np.power(val1, mut_pow) - 1.0
        r2 = rand[~mask]
        val2 = 2.0 * (1.0 - r2) + 2.0 * (r2 - 0.5) * np.power(1.0 - delta2[~mask], eta_p1)
        deltaq[~mask] = 1.0 - np.power(val2, mut_pow)

    y = np.clip(xv + deltaq * _span, _xl, _xu)

    out = x.copy()
    out[idx] = y
    return out


# =========================================================================================================
# Implementation
# =========================================================================================================


class MOEAD(LoopwiseAlgorithm, GeneticAlgorithm):
    def __init__(
        self,
        ref_dirs=None,
        n_neighbors=20,
        decomposition=None,
        prob_neighbor_mating=0.9,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=1.0, eta=20),
        mutation=PM(prob_var=None, eta=20),
        output=MultiObjectiveOutput(),
        **kwargs,
    ):

        # reference directions used for MOEAD
        self.ref_dirs = ref_dirs

        # the decomposition metric used
        self.decomposition = decomposition

        # the number of neighbors considered during mating
        self.n_neighbors = n_neighbors

        self.neighbors = None
        self._unit_ref_dirs = None
        self._F = None
        self._X = None

        self.selection = NeighborhoodSelection(prob=prob_neighbor_mating)

        super().__init__(
            pop_size=len(ref_dirs) if ref_dirs is not None else 0,
            sampling=sampling,
            crossover=crossover,
            mutation=mutation,
            eliminate_duplicates=NoDuplicateElimination(),
            output=output,
            advance_after_initialization=False,
            **kwargs,
        )

    def _setup(self, problem, **kwargs):
        assert not problem.has_constraints(), "This implementation of MOEAD does not support any constraints."
        if self.n_neighbors < 1:
            raise ValueError(f"n_neighbors must be positive, got {self.n_neighbors}.")

        # if no reference directions have been provided get them and override the population size and other settings
        if self.ref_dirs is None:
            self.ref_dirs = default_ref_dirs(problem.n_obj)
        else:
            self.ref_dirs = np.asarray(self.ref_dirs, dtype=np.float64)
        self.pop_size = len(self.ref_dirs)
        if self.n_offsprings is None or self.n_offsprings == 0:
            self.n_offsprings = self.pop_size

        if self.n_neighbors < self.mating.crossover.n_parents:
            raise ValueError(
                f"n_neighbors ({self.n_neighbors}) must be at least crossover.n_parents ({self.mating.crossover.n_parents})."
            )

        # neighbours includes the entry by itself intentionally for the survival method
        k_nbr = min(self.n_neighbors, len(self.ref_dirs))
        self.neighbors = np.argsort(cdist(self.ref_dirs, self.ref_dirs), axis=1, kind="stable")[:, :k_nbr]

        # precompute unit-normalized reference directions once for PBI decomposition
        norms = np.linalg.norm(self.ref_dirs, axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            self._unit_ref_dirs = np.ascontiguousarray(self.ref_dirs / norms, dtype=np.float64)

        # if the decomposition is not set yet, set the default
        if self.decomposition is None:
            self.decomposition = default_decomp(problem)

        self._F = None
        self._X = None

    def _sync_pop_arrays(self):
        if self._F is None or len(self._F) != len(self.pop):
            self._F = np.array(self.pop.get("F"), dtype=np.float64, copy=True)
            self._X = np.array(self.pop.get("X"), dtype=np.float64, copy=True)
        return self._F, self._X

    def _initialize_advance(self, infills=None, **kwargs):
        super()._initialize_advance(infills, **kwargs)
        self._F = np.array(self.pop.get("F"), dtype=np.float64, copy=True)
        self._X = np.array(self.pop.get("X"), dtype=np.float64, copy=True)
        self.ideal = np.min(self._F, axis=0)

    def _can_use_fast_step(self):
        if self.problem.vtype is not float:
            return False
        sel = self.selection
        mating = self.mating
        if type(sel) is not NeighborhoodSelection or not isinstance(sel.prob.value, (int, float, np.number)):
            return False
        if type(mating) is not Mating:
            return False
        if type(mating.eliminate_duplicates) is not NoDuplicateElimination or type(mating.repair) is not NoRepair:
            return False
        cx = mating.crossover
        mut = mating.mutation
        if type(cx) is not SBX or cx.n_offsprings != 2 or cx.prob.value != 1.0:
            return False
        if not (
            isinstance(cx.eta.value, (int, float, np.number))
            and isinstance(cx.prob_var.value, (int, float, np.number))
            and isinstance(cx.prob_bin.value, (int, float, np.number))
        ):
            return False
        if type(mut) is not PM or not isinstance(mut.prob.value, (int, float, np.number)) or mut.at_least_once:
            return False
        return isinstance(mut.eta.value, (int, float, np.number))

    def _next(self):
        pop = self.pop
        n_pop = len(pop)
        rng = self.random_state

        if self._can_use_fast_step():
            problem = self.problem
            sel_prob = float(self.selection.prob.value)
            cx = self.mating.crossover
            mut = self.mating.mutation
            n_parents = cx.n_parents
            cx_eta = float(cx.eta.value)
            cx_prob_var = float(cx.prob_var.value)
            cx_prob_bin = float(cx.prob_bin.value) if rng.random() <= float(cx.prob_exch.value) else 0.0
            mut_eta = float(mut.eta.value)
            mut_prob = float(mut.prob.value)
            mut_prob_var = float(mut.get_prob_var(problem, size=1)[0])

            has_bounds = problem.has_bounds()
            xl = problem.xl
            xu = problem.xu
            fixed_mask = xl == xu if has_bounds else None
            span = (xu - xl) if has_bounds else None

            F_arr, X_arr = self._sync_pop_arrays()
            neighbors = self.neighbors
            rng_u = rng.random
            decomp = self.decomposition
            decomp_type = type(decomp)
            is_pbi = decomp_type is PBI
            is_tcheb = decomp_type is Tchebicheff
            is_wsum = decomp_type is WeightedSum

            t_len = neighbors.shape[1]
            n_obj = F_arr.shape[1]
            buf_F = np.empty((t_len + 1, n_obj), dtype=np.float64)

            for k in rng.permutation(n_pop):
                N = neighbors[k]
                if n_parents == 2:
                    if sel_prob >= 1.0 or rng_u() < sel_prob:
                        a, b = _select_two_distinct(t_len, rng_u)
                        p0, p1 = N[a], N[b]
                    else:
                        p0, p1 = _select_two_distinct(n_pop, rng_u)
                else:
                    if sel_prob >= 1.0 or rng_u() < sel_prob:
                        chosen = rng.choice(N, n_parents, replace=False)
                    else:
                        chosen = rng.choice(n_pop, n_parents, replace=False)
                    p0, p1 = chosen[0], chosen[1]

                if has_bounds:
                    x = _sbx_single_pair(
                        X_arr[p0], X_arr[p1], xl, xu, fixed_mask, cx_eta, cx_prob_var, cx_prob_bin, rng
                    )
                    if mut_prob >= 1.0 or rng_u() <= mut_prob:
                        x = _pm_single(x, xl, xu, span, fixed_mask, mut_eta, mut_prob_var, rng)
                else:
                    x = X_arr[p0].copy()

                off = yield Individual(X=x)
                off_F = off.F

                # Update ideal point in-place without vstack allocation
                np.minimum(self.ideal, off_F, out=self.ideal)

                # Fused decomposition replacement on contiguous F_arr
                if is_pbi:
                    utopian = self.ideal - decomp.eps
                    U_N = self._unit_ref_dirs[N]
                    buf_F[:t_len] = F_arr[N]
                    buf_F[t_len] = off_F
                    np.subtract(buf_F, utopian, out=buf_F)
                    d1_pop = (buf_F[:t_len] * U_N).sum(axis=1)
                    d1_off = U_N @ buf_F[t_len]
                    np.subtract(buf_F[:t_len], d1_pop[:, None] * U_N, out=buf_F[:t_len])
                    res_off = buf_F[t_len] - d1_off[:, None] * U_N
                    buf_F[:t_len] *= buf_F[:t_len]
                    FV = d1_pop + decomp.theta * np.sqrt(buf_F[:t_len].sum(axis=1))
                    off_FV = d1_off + decomp.theta * np.sqrt((res_off * res_off).sum(axis=1))
                    replaced = N[off_FV < FV]
                elif is_tcheb:
                    utopian = self.ideal - decomp.eps
                    W_N = self.ref_dirs[N]
                    buf_F[:t_len] = F_arr[N]
                    buf_F[t_len] = off_F
                    np.subtract(buf_F, utopian, out=buf_F)
                    np.abs(buf_F, out=buf_F)
                    buf_F[:t_len] *= W_N
                    FV = buf_F[:t_len].max(axis=1)
                    off_FV = (buf_F[t_len] * W_N).max(axis=1)
                    replaced = N[off_FV < FV]
                elif is_wsum:
                    W_N = self.ref_dirs[N]
                    FV = (F_arr[N] * W_N).sum(axis=1)
                    off_FV = W_N @ off_F
                    replaced = N[off_FV < FV]
                else:
                    W_N = self.ref_dirs[N]
                    FV = decomp.do(F_arr[N], weights=W_N, ideal_point=self.ideal)
                    off_FV = decomp.do(off_F[None, :], weights=W_N, ideal_point=self.ideal)
                    replaced = N[off_FV < FV]

                if len(replaced) > 0:
                    pop[replaced] = off
                    F_arr[replaced] = off_F
                    X_arr[replaced] = off.X
            return

        # General fallback path for custom selection, crossover, mutation, repair, or adaptive control
        pop_F, pop_X = self._sync_pop_arrays()
        for k in rng.permutation(n_pop):
            # get the parents using the neighborhood selection
            P = self.selection.do(
                self.problem,
                pop,
                1,
                self.mating.crossover.n_parents,
                neighbors=[self.neighbors[k]],
                random_state=rng,
            )

            # perform a mating using the default operators - if more than one offspring just pick the first
            off_pool = self.mating.do(
                self.problem,
                pop,
                1,
                parents=P,
                n_max_iterations=1,
                random_state=rng,
            )
            off = off_pool[int(rng.integers(len(off_pool)))] if len(off_pool) > 1 else off_pool[0]

            # evaluate the offspring
            off = yield off

            # update the ideal point in-place
            np.minimum(self.ideal, off.F, out=self.ideal)

            # now actually do the replacement of the individual if better
            self._replace(k, off, F_arr=pop_F, X_arr=pop_X)

    def _replace(self, k, off, F_arr=None, X_arr=None):
        pop = self.pop
        N = self.neighbors[k]
        decomp = self.decomposition
        decomp_type = type(decomp)
        W_N = self.ref_dirs[N, :]
        off_F = off.F

        if F_arr is None:
            F_arr, X_arr = self._sync_pop_arrays()

        if decomp_type is PBI and self._unit_ref_dirs is not None:
            utopian = self.ideal - decomp.eps
            diff_pop = F_arr[N] - utopian
            U_N = self._unit_ref_dirs[N]
            d1_pop = (diff_pop * U_N).sum(axis=1)
            res_pop = diff_pop - d1_pop[:, None] * U_N
            FV = d1_pop + decomp.theta * np.sqrt((res_pop * res_pop).sum(axis=1))

            diff_off = off_F - utopian
            d1_off = U_N @ diff_off
            res_off = diff_off - d1_off[:, None] * U_N
            off_FV = d1_off + decomp.theta * np.sqrt((res_off * res_off).sum(axis=1))
        elif decomp_type is Tchebicheff:
            utopian = self.ideal - decomp.eps
            FV = (np.abs(F_arr[N] - utopian) * W_N).max(axis=1)
            off_FV = (np.abs(off_F - utopian) * W_N).max(axis=1)
        elif decomp_type is WeightedSum:
            FV = (F_arr[N] * W_N).sum(axis=1)
            off_FV = W_N @ off_F
        else:
            FV = decomp.do(F_arr[N], weights=W_N, ideal_point=self.ideal)
            off_FV = decomp.do(off_F[None, :], weights=W_N, ideal_point=self.ideal)

        # get the absolute index in F where offspring is better than the current F (decomposed space)
        replaced = N[off_FV < FV]
        if len(replaced) > 0:
            pop[replaced] = off
            if F_arr is self._F:
                F_arr[replaced] = off_F
            if X_arr is not None and X_arr is self._X:
                X_arr[replaced] = off.X


class ParallelMOEAD(MOEAD):
    def __init__(self, ref_dirs=None, **kwargs):
        super().__init__(ref_dirs, **kwargs)
        self.indices = None

    def _infill(self):
        cross_parents = self.mating.crossover.n_parents

        # do the mating in a random order
        indices = self.random_state.permutation(len(self.pop))[: self.n_offsprings]

        # get the parents using the neighborhood selection
        P = self.selection.do(
            self.problem,
            self.pop,
            self.n_offsprings,
            cross_parents,
            neighbors=self.neighbors[indices],
            random_state=self.random_state,
        )

        # no duplicate elimination - produces exactly len(P) * n_offsprings_per_mating offsprings
        off = self.mating.do(
            self.problem,
            self.pop,
            len(P),
            n_max_iterations=1,
            parents=P,
            random_state=self.random_state,
        )

        # select a random offspring from each mating
        pools = np.reshape(off, (self.n_offsprings, -1))
        if pools.shape[1] == 1:
            off = Population.create(*pools[:, 0].tolist())
        elif pools.shape[1] == 2:
            pick = self.random_state.integers(0, 2, size=self.n_offsprings)
            off = Population.create(*pools[np.arange(self.n_offsprings), pick].tolist())
        else:
            off = Population.create(*[pool[int(self.random_state.integers(len(pool)))] for pool in pools])

        # store the indices because of the neighborhood matching in advance
        self.indices = indices

        return off

    def _advance(self, infills=None, **kwargs):
        assert len(self.indices) == len(infills), "Number of infills must be equal to the one created beforehand."

        F_arr, X_arr = self._sync_pop_arrays()

        # update the ideal point before starting to replace
        np.minimum(self.ideal, infills.get("F").min(axis=0), out=self.ideal)

        # now do the replacements as in the loop-wise version
        for k, off in enumerate(infills):
            self._replace(self.indices[k], off, F_arr=F_arr, X_arr=X_arr)


def default_decomp(problem):
    if problem.n_obj <= 2:
        return Tchebicheff()
    else:
        return PBI()


parse_doc_string(MOEAD.__init__)
