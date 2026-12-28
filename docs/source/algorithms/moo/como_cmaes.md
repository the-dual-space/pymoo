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

.. _nb_como_cmaes:
```

.. meta::
   :description: An implementation of COMO-CMA-ES, the multi-objective CMA-ES built on the Sofomore framework and the uncrowded hypervolume improvement, for bi-objective optimization.

+++

.. meta::
   :keywords: COMO-CMA-ES, Sofomore, Uncrowded Hypervolume Improvement, CMA-ES, Bi-objective Optimization, Anytime Performance, Python

+++

# COMO-CMA-ES

+++

COMO-CMA-ES <cite data-cite="Toure2019"></cite> instantiates the Sofomore framework with a set of CMA-ES kernels that jointly maximize the uncrowded hypervolume improvement (UHVI). It gives strong anytime performance on bi-objective problems. The pymoo class is a thin wrapper around the authors' [comocma](https://github.com/CMA-ES/comocma) package, so it needs `pip install comocma`.

Some things to know before using it:

- It supports **unconstrained bi-objective** problems only. Other problems raise a `ValueError`.
- The `reference_point` is **required** and fixed for the whole run. Pass a point just beyond the nadir, for example `[1.1, 1.1]` on ZDT1-3. A point far beyond the nadir lets kernels stall on the boundary of a bounded objective, and a point that does not dominate the front cuts off the part of it that lies beyond the point.
- Every kernel is a full CMA-ES, so on hard (ill-conditioned or multi-modal) landscapes it converges more slowly than population methods at small budgets. Use a generous evaluation budget there.
- The search runs in a `[0, 1]` normalized decision space.

+++

### Example

```{code-cell} ipython3
from pymoo.algorithms.moo.como_cmaes import COMOCMAES
from pymoo.problems import get_problem
from pymoo.optimize import minimize
from pymoo.visualization.scatter import Scatter

problem = get_problem("zdt1")

algorithm = COMOCMAES(reference_point=[1.1, 1.1], pop_size=16)

res = minimize(problem,
               algorithm,
               ("n_gen", 300),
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

.. autoclass:: pymoo.algorithms.moo.como_cmaes.COMOCMAES
    :noindex:
    :no-undoc-members:
```

+++

### References

COMO-CMA-ES was proposed in <cite data-cite="Toure2019"></cite>.
