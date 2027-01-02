"""Reference Vector Guided Evolutionary Algorithm (RVEA)."""

import numpy as np

from pymoo.algorithms.base.genetic import GeneticAlgorithm
from pymoo.core.population import Population
from pymoo.core.survival import Survival
from pymoo.docs import parse_doc_string
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.selection.rnd import RandomSelection
from pymoo.termination.max_eval import MaximumFunctionCallTermination
from pymoo.termination.max_gen import MaximumGenerationTermination
from pymoo.util.display.multi import MultiObjectiveOutput
from pymoo.util.misc import has_feasible, vectorized_cdist


class RVEA(GeneticAlgorithm):
    def __init__(
        self,
        ref_dirs,
        alpha=2.0,
        adapt_freq=0.1,
        pop_size=None,
        sampling=FloatRandomSampling(),
        selection=RandomSelection(),
        crossover=SBX(eta=30, prob=1.0),
        mutation=PM(eta=20),
        eliminate_duplicates=True,
        n_offsprings=None,
        output=MultiObjectiveOutput(),
        **kwargs,
    ):
        """Initialize RVEA algorithm.

        Args:
            ref_dirs: {ref_dirs}
            alpha: Exponent for generation-based penalty scaling.
            adapt_freq: Defines the ratio of generation when the reference directions are updated.
            pop_size: By default the population size is set to None which means that it will be equal to the number of reference
                line. However, if desired this can be overwritten by providing a positive number.
            sampling: {sampling}
            selection: {selection}
            crossover: {crossover}
            mutation: {mutation}
            eliminate_duplicates: {eliminate_duplicates}
            n_offsprings: {n_offsprings}
            output: {output}
            **kwargs: Additional arguments passed to parent class.
        """
        # set reference directions and pop_size
        self.ref_dirs = ref_dirs
        if self.ref_dirs is not None:
            if pop_size is None:
                pop_size = len(self.ref_dirs)

        # the fraction of n_max_gen when the the reference directions are adapted
        self.adapt_freq = adapt_freq

        # you can override the survival if necessary
        survival = kwargs.pop("survival", None)
        if survival is None:
            survival = APDSurvival(ref_dirs, alpha=alpha)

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
            **kwargs,
        )

    def _setup(self, problem, **kwargs):

        # if maximum functions termination convert it to generations
        if isinstance(self.termination, MaximumFunctionCallTermination):
            n_gen = max(1, int(np.ceil((self.termination.n_max_evals - self.pop_size) / self.n_offsprings)))
            self.termination = MaximumGenerationTermination(n_gen)

        # check whether the n_gen termination is used - otherwise this algorithm can be not run
        if not isinstance(self.termination, MaximumGenerationTermination):
            raise Exception("Please use the n_gen or n_eval as a termination criterion to run RVEA!")

    def _advance(self, **kwargs):
        super()._advance(**kwargs)

        # get the current generation and maximum of generations
        n_gen, n_max_gen = self.n_gen, self.termination.n_max_gen

        # each i-th generation (defined by adapt_freq and n_max_gen) the reference directions are updated
        if self.adapt_freq is not None and self.adapt_freq > 0 and n_max_gen > 0:
            adapt_interval = int(np.ceil(n_max_gen * self.adapt_freq))
            if adapt_interval > 0 and n_gen % adapt_interval == 0:
                self.survival.adapt()

    def _set_optimum(self, **kwargs):
        if len(self.pop) == 0:
            self.opt = self.pop
        elif not has_feasible(self.pop):
            self.opt = self.pop[[np.argmin(self.pop.get("CV"))]]
        else:
            self.opt = self.pop


# ---------------------------------------------------------------------------------------------------------
# Survival Selection
# ---------------------------------------------------------------------------------------------------------


def calc_gamma(V):
    V = np.asarray(V, dtype=float)
    n = V.shape[0]
    if n == 0:
        return np.empty(0, dtype=float)
    if n == 1:
        return np.array([np.pi / 2.0], dtype=float)
    G = V @ V.T
    G.partition(-2, axis=1)
    gamma = np.arccos(np.clip(G[:, -2], -1.0, 1.0))
    return np.maximum(gamma, 1e-64)


def calc_V(ref_dirs):
    ref_dirs = np.asarray(ref_dirs, dtype=float)
    if ref_dirs.shape[0] == 0:
        return ref_dirs.copy()
    norms = np.linalg.norm(ref_dirs, axis=1)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return ref_dirs / safe_norms[:, None]


class APDSurvival(Survival):
    def __init__(self, ref_dirs, alpha=2.0) -> None:
        super().__init__(filter_infeasible=True)
        ref_dirs = np.asarray(ref_dirs, dtype=float)
        n_dim = ref_dirs.shape[1]

        self.alpha = alpha
        self.niches = None
        self.V, self.gamma = None, None
        self.ideal, self.nadir = np.full(n_dim, np.inf), None

        self.ref_dirs = ref_dirs
        self.extreme_ref_dirs = np.flatnonzero(np.any(vectorized_cdist(self.ref_dirs, np.eye(n_dim)) == 0, axis=1))

        self.V = calc_V(self.ref_dirs)
        self.gamma = calc_gamma(self.V)

    def adapt(self):
        if self.nadir is not None:
            scale = np.maximum(self.nadir - self.ideal, 1e-12)
            self.V = calc_V(calc_V(self.ref_dirs) * scale)
            self.gamma = calc_gamma(self.V)

    def _do(
        self,
        problem,
        pop,
        n_survive,
        algorithm=None,
        n_gen=None,
        n_max_gen=None,
        **kwargs,
    ):
        n_dirs = len(self.V)
        if pop is None or len(pop.shape) == 0 or len(pop) == 0 or n_dirs == 0 or n_survive <= 0:
            self.niches = [[] for _ in range(n_dirs)]
            self.nadir = None
            return Population.new() if (pop is None or len(pop.shape) == 0) else pop[:0]

        if n_gen is None:
            n_gen = algorithm.n_gen - 1
        if n_max_gen is None:
            n_max_gen = algorithm.termination.n_max_gen

        # get the objective space values
        F = pop.get("F")

        # store the ideal and nadir point estimation for adapt - (and ideal for transformation)
        self.ideal = np.minimum(F.min(axis=0), self.ideal)

        # translate the population to make the ideal point the origin
        F_trans = F - self.ideal

        # the distance to the ideal point
        dist_to_ideal = np.linalg.norm(F_trans, axis=1)
        dist_to_ideal[dist_to_ideal < 1e-64] = 1e-64

        # normalize by distance to ideal
        F_prime = F_trans / dist_to_ideal[:, None]

        # compute cosine similarities to reference directions and clip in place
        cos_sim = F_prime @ self.V.T
        np.clip(cos_sim, -1.0, 1.0, out=cos_sim)

        # assign each solution to the reference direction with minimum acute angle (maximum cosine)
        niches = cos_sim.argmax(axis=1)

        # compute acute angles only for each solution's assigned niche: O(N) instead of O(N * K)
        theta = np.arccos(cos_sim[np.arange(len(pop)), niches])

        # vectorized angle-penalized distance (APD) computation
        n_obj = problem.n_obj if problem is not None else F.shape[1]
        M = n_obj if n_obj > 2.0 else 1.0
        if n_max_gen > 0 and n_gen >= 0:
            penalty_coeff = M * ((n_gen / n_max_gen) ** self.alpha)
            apd = dist_to_ideal * (1.0 + penalty_coeff * (theta / self.gamma[niches]))
        else:
            apd = dist_to_ideal.copy()

        # stable sort by (niche, apd) so the first entry per niche achieves minimum APD
        order = np.lexsort((apd, niches))
        sorted_niches = niches[order]
        n_pop = len(pop)
        is_first = np.empty(n_pop, dtype=bool)
        is_first[0] = True
        if n_pop > 1:
            is_first[1:] = sorted_niches[1:] != sorted_niches[:-1]
        survivors = order[is_first]

        # preserve legacy self.niches mapping (per-niche index lists in original population order)
        counts = np.bincount(niches, minlength=n_dirs)
        order_by_niche = np.argsort(niches, kind="stable").tolist()
        niches_to_ind: list[list[int]] = []
        prev = 0
        for end in np.cumsum(counts).tolist():
            niches_to_ind.append(order_by_niche[prev:end])
            prev = end

        # batch-set attributes once per generation instead of 2*K sliced Population.set calls
        opt = np.zeros(n_pop, dtype=bool)
        opt[survivors] = True
        pop.set("theta", theta, "apd", apd, "niche", niches, "opt", opt)

        ret = pop[survivors]
        self.niches = niches_to_ind
        self.nadir = F[survivors].max(axis=0)

        return ret


parse_doc_string(RVEA.__init__)
