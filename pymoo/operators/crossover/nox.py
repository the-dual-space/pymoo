"""No-crossover (pass-through) operator."""

import numpy as np

from pymoo.core.crossover import Crossover
from pymoo.core.population import Population
from pymoo.util import default_random_state


class NoCrossover(Crossover):
    def __init__(self, *, n_parents=1, n_offsprings=None, prob=0.0, **kwargs):
        if n_offsprings is None:
            n_offsprings = n_parents
        super().__init__(n_parents, n_offsprings, prob, **kwargs)

    @default_random_state
    def do(self, problem, pop, parents=None, *args, random_state=None, **kwargs):
        # if an array with mating indices is provided -> transform the input first
        if parents is not None:
            pop = [pop[mating] for mating in parents]

        offsprings = []
        for mating in pop:
            if self.n_offsprings < self.n_parents:
                # Select without replacement
                offsprings.extend(random_state.choice(mating, size=self.n_offsprings, replace=False))
            elif self.n_offsprings == self.n_parents:
                # Return all parents as-is
                offsprings.extend(mating)
            else:
                # Keep each parent at least once, then fill randomly
                offsprings.extend(mating)
                extra = self.n_offsprings - self.n_parents
                offsprings.extend(random_state.choice(mating, size=extra, replace=True))

        # create new individuals, otherwise the mutation would change the parents and nothing would be evaluated
        return Population.new("X", np.array([ind.get("X") for ind in offsprings]))
