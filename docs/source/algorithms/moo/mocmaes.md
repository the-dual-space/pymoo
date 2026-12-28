---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.1
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

```{raw-cell}
:raw_mimetype: text/restructuredtext

.. _nb_mocmaes:
```

.. meta::
   :description: An implementation of MO-CMA-ES, the multi-objective covariance matrix adaptation evolution strategy, for continuous multi-objective optimization with hypervolume-based selection.

+++

.. meta::
   :keywords: MO-CMA-ES, Multi-objective CMA-ES, Covariance Matrix Adaptation, Evolution Strategy, Hypervolume, Multi-objective Optimization, Python

+++

# MO-CMA-ES: Multi-Objective CMA-ES

+++

The multi-objective covariance matrix adaptation evolution strategy (MO-CMA-ES) <cite data-cite="Igel2007"></cite> maintains a population of `pop_size` elitist (1+1)-CMA-ES individuals. Each individual has its own step size, covariance matrix and success rate. The next generation is selected from the combined parents and offspring by non-dominated sorting, with the hypervolume contribution as the secondary criterion.

The covariance matrix adaptation makes every individual invariant to rotation and scale of the search space, and the hypervolume-based selection spreads the individuals along the Pareto front. The search runs in a `[0, 1]` normalized decision space, so the initial step size `sigma` does not depend on the scale of the problem.

+++

### Example

```{code-cell} ipython3
from pymoo.algorithms.moo.mocmaes import MOCMAES
from pymoo.problems import get_problem
from pymoo.optimize import minimize
from pymoo.visualization.scatter import Scatter

problem = get_problem("zdt1")

algorithm = MOCMAES(pop_size=40)

res = minimize(problem,
               algorithm,
               ("n_gen", 200),
               seed=1,
               verbose=False)

plot = Scatter()
plot.add(problem.pareto_front(), plot_type="line", color="black", alpha=0.7)
plot.add(res.F, facecolor="none", edgecolor="red")
plot.show()
```

### API

```{raw-cell}
:raw_mimetype: text/restructuredtext

.. autoclass:: pymoo.algorithms.moo.mocmaes.MOCMAES
    :noindex:
    :no-undoc-members:
```

+++

### References

MO-CMA-ES was proposed in <cite data-cite="Igel2007"></cite>.
