"""Multi-objective particle swarm optimization with crowding distance (MOPSO-CD)."""

import numpy as np

from pymoo.core.algorithm import Algorithm
from pymoo.core.population import Population
from pymoo.core.sampling import Sampling
from pymoo.docs import parse_doc_string
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.survival.rank_and_crowding.metrics import get_crowding_function
from pymoo.termination.default import DefaultMultiObjectiveTermination
from pymoo.util import default_random_state
from pymoo.util.archive import MultiObjectiveArchive
from pymoo.util.display.multi import MultiObjectiveOutput
from pymoo.util.display.output import Output
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


class MOPSO_CD(Algorithm):
    """Multi-Objective Particle Swarm Optimization with Crowding Distance (MOPSO-CD) algorithm.

    This implementation extends MOPSO with a crowding distance mechanism for leader selection
    and archive management to ensure a well-distributed Pareto front, suitable for problems
    like MO-HalfCheetah in multi-objective reinforcement learning.

    Args:
        pop_size: The population size (number of particles)
        w: Inertia weight
        c1: Cognitive parameter (personal best influence)
        c2: Social parameter (global best influence)
        max_velocity_rate: Maximum velocity rate relative to the variable range
        archive_size: Maximum size of the external archive
        sampling: Sampling strategy for initialization
        output: Output display
    """

    def __init__(
        self,
        pop_size: int = 100,
        w: float = 0.6,  # Increased for better exploration
        c1: float = 2.0,
        c2: float = 2.0,
        max_velocity_rate: float = 0.5,  # Increased for better exploration
        archive_size: int = 200,  # Increased for better diversity
        sampling: Sampling = FloatRandomSampling(),
        output: Output = MultiObjectiveOutput(),
        **kwargs,
    ):
        super().__init__(output=output, **kwargs)

        self.pop_size = pop_size
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.max_velocity_rate = max_velocity_rate
        self.archive_size = archive_size
        self.sampling = sampling

        # Initialize termination if not provided
        self.termination = DefaultMultiObjectiveTermination()

        # Initialize components
        self.nds = NonDominatedSorting()
        self.cd = get_crowding_function("cd")
        self.archive = None
        self.velocities = None
        self.pbest = None
        self.pbest_f = None
        self.random_state = default_random_state(kwargs.get("seed"))

    def _setup(self, problem, **kwargs):
        """Setup the algorithm for the given problem."""
        super()._setup(problem, **kwargs)

        # Initialize the external archive
        self.archive = MultiObjectiveArchive(max_size=self.archive_size)

        # Compute maximum velocity based on problem bounds
        xl, xu = problem.bounds()
        self.v_max = self.max_velocity_rate * (xu - xl)

    def _initialize_infill(self):
        """Initialize the population and velocities."""
        # Initialize population using sampling
        pop = self.sampling.do(self.problem, self.pop_size, random_state=self.random_state)

        # Initialize velocities randomly
        self.velocities = self.random_state.uniform(-self.v_max, self.v_max, size=(self.pop_size, self.problem.n_var))

        # Initialize personal best (initially same as current positions)
        self.pbest = pop.copy()

        return pop

    def _initialize_advance(self, infills=None, **kwargs):
        """Initialize after evaluation."""
        self.pop = infills

        # Update archive with initial population
        self.archive = self._update_archive(infills)

        # Initialize personal best fitness
        self.pbest = infills.copy()
        self.pbest_f = infills.get("F").copy()

    def _infill(self):
        """Generate new solutions using PSO operators."""
        if self.pop_size == 0:
            return Population.empty()

        n_var = self.problem.n_var
        pop_X = self.pop.get("X")
        pbest_X = self.pbest.get("X")

        # Pre-select leader positions for all particles in one vectorized pass
        leader_indices = self._select_diverse_leader_indices()
        if leader_indices is None:
            leader_X = pop_X
        else:
            source_pop = self.archive if len(self.archive) > 0 else self.pop
            leader_X = source_pop.get("X")[leader_indices]

        # Draw interleaved (r1_i, r2_i) pairs in one contiguous call to preserve exact RNG order
        rand_pair = self.random_state.random((self.pop_size, 2, n_var))
        r1 = rand_pair[:, 0, :]
        r2 = rand_pair[:, 1, :]

        # Vectorized velocity update and clamping
        velocities = self.w * self.velocities + self.c1 * r1 * (pbest_X - pop_X) + self.c2 * r2 * (leader_X - pop_X)
        np.clip(velocities, -self.v_max, self.v_max, out=velocities)
        self.velocities = velocities

        # Vectorized position update and bound clamping
        X_new = pop_X + velocities
        xl, xu = self.problem.bounds()
        if xl is not None:
            np.maximum(X_new, xl, out=X_new)
        if xu is not None:
            np.minimum(X_new, xu, out=X_new)

        return Population.new("X", X_new)

    def _advance(self, infills=None, **kwargs):
        """Advance the algorithm state."""
        if infills is None:
            return

        # Update archive with crowding distance-based pruning
        combined_pop = Population.merge(self.pop, infills)
        self.archive = self._update_archive(combined_pop)

        # Update personal best
        self._update_pbest(infills)

        # Update current population
        self.pop = infills

    def _update_archive(self, pop):
        """Update the external archive with non-dominated solutions using crowding distance."""
        if len(pop) == 0:
            return self.archive

        # Combine current archive with new solutions
        if len(self.archive) > 0:
            combined = Population.merge(self.archive, pop)
        else:
            combined = pop

        # Find non-dominated solutions
        F = combined.get("F")
        I = self.nds.do(F, only_non_dominated_front=True)  # noqa: E741
        non_dominated = combined[I]

        # Apply archive size limit using crowding distance
        if len(non_dominated) > self.archive_size:
            if self.archive_size <= 0:
                non_dominated = Population.empty()
            else:
                # Use tournament selection to maintain diversity while keeping quality
                crowding = self.cd.do(non_dominated.get("F"))
                n_rem = len(non_dominated)
                remaining = np.arange(n_rem, dtype=np.intp)
                selected_indices = np.empty(self.archive_size, dtype=np.intp)
                crowding_list = crowding.tolist()
                rs = self.random_state

                for k in range(self.archive_size):
                    if n_rem == 1:
                        best_pos = 0
                    elif n_rem == 2:
                        t0 = int(rs.integers(0, 2))
                        t1 = 1 - t0
                        best_pos = t1 if crowding_list[remaining[t1]] > crowding_list[remaining[t0]] else t0
                    else:
                        # O(1) uniform 3-way tournament without replacement via swap-remove
                        t0 = int(rs.integers(0, n_rem))
                        t1 = int(rs.integers(0, n_rem - 1))
                        if t1 >= t0:
                            t1 += 1
                        t2 = int(rs.integers(0, n_rem - 2))
                        lo, hi = (t0, t1) if t0 < t1 else (t1, t0)
                        if t2 >= lo:
                            t2 += 1
                        if t2 >= hi:
                            t2 += 1

                        best_pos = t0
                        best_c = crowding_list[remaining[t0]]
                        c1 = crowding_list[remaining[t1]]
                        if c1 > best_c:
                            best_c = c1
                            best_pos = t1
                        c2 = crowding_list[remaining[t2]]
                        if c2 > best_c:
                            best_pos = t2

                    selected_indices[k] = remaining[best_pos]
                    n_rem -= 1
                    remaining[best_pos] = remaining[n_rem]

                non_dominated = non_dominated[selected_indices]

        # Create new archive
        return MultiObjectiveArchive(individuals=non_dominated, max_size=self.archive_size)

    def _select_diverse_leader_indices(self):
        """Select archive (or population) indices for all particle leaders in one pass."""
        n_arch = len(self.archive)
        if n_arch == 0:
            n_pop = len(self.pop)
            if n_pop == 0:
                return None
            return self.random_state.integers(0, n_pop, size=self.pop_size)

        if n_arch == 1:
            return np.zeros(self.pop_size, dtype=np.intp)

        pairs = self.random_state.integers(0, n_arch, size=(self.pop_size, 2))
        idx1 = pairs[:, 0]
        idx2 = pairs[:, 1]
        try:
            F = self.archive.get("F")
            crowding = self.cd.do(F)
            return np.where(crowding[idx1] > crowding[idx2], idx1, idx2)
        except Exception:
            return self.random_state.integers(0, n_arch, size=self.pop_size)

    def _select_diverse_leaders(self):
        """Select diverse leaders for all particles."""
        n_arch = len(self.archive)
        if n_arch == 0:
            if len(self.pop) == 0:
                return [None] * self.pop_size
            indices = self.random_state.integers(0, len(self.pop), size=self.pop_size)
            return [self.pop[int(i)] for i in indices]

        if n_arch == 1:
            return [self.archive[0]] * self.pop_size

        indices = self._select_diverse_leader_indices()
        return [self.archive[int(i)] for i in indices]

    def _update_pbest(self, new_pop):
        """Update personal best positions.

        The new position replaces the personal best if it dominates it, and with
        probability 0.5 if neither dominates the other (Raquel & Naval, 2005). The
        crowding distance cannot break this tie: over just the two points it is
        infinite for both.
        """
        if len(new_pop) == 0:
            return

        new_F = new_pop.get("F")
        pbest_dom = np.all(self.pbest_f <= new_F, axis=1) & np.any(self.pbest_f < new_F, axis=1)
        new_dom = np.all(new_F <= self.pbest_f, axis=1) & np.any(new_F < self.pbest_f, axis=1)

        replace = new_dom.copy()
        ties = np.flatnonzero(~pbest_dom & ~new_dom)
        if ties.size > 0:
            replace[ties] = self.random_state.random(ties.size) < 0.5

        idx = np.flatnonzero(replace)
        if idx.size > 0:
            self.pbest[idx] = new_pop[idx].copy()
            self.pbest_f[idx] = new_F[idx]

    def _dominates(self, f1, f2):
        """Check if f1 dominates f2."""
        return np.all(f1 <= f2) and np.any(f1 < f2)

    def _set_optimum(self, **kwargs):
        """Set the optimum solutions from the archive."""
        if len(self.archive) > 0:
            self.opt = self.archive.copy()
        else:
            self.opt = Population.empty()


# Parse docstring for documentation
parse_doc_string(MOPSO_CD.__init__)
