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

.. _nb_choosing:
```

.. meta::
   :description: Which pymoo algorithm and performance indicator to use, by number of objectives and constraints, with a copy-paste cheat sheet.

+++

.. meta::
   :keywords: pymoo, which algorithm, algorithm selection, NSGA-II, NSGA-III, MOEA/D, indicators, cheat sheet

+++

# Choosing an Algorithm

+++

Start with the table. Every class is imported as `from pymoo.algorithms.<soo|moo>.<module> import <Class>`; the full list with modules is in the [list of algorithms](list.ipynb).

| Your problem | Use | Notes |
|---|---|---|
| 1 objective, continuous, no constraints | `GA`, `DE`, `PSO`, `CMAES` | `CMAES` has no constraint handling. |
| 1 objective, constraints | `GA`, `DE`, `SRES`, `ISRES` | `SRES` and `ISRES` are built for constrained problems. |
| 2 or 3 objectives | `NSGA2` | The default choice. `SPEA2` and `SMSEMOA` are alternatives. |
| 4 or more objectives ("many") | `NSGA3`, `UNSGA3` | Need reference directions. `AGEMOEA2` needs none. |
| 4 or more objectives, no constraints | `MOEAD`, `RVEA`, `AGEMOEA` | `MOEAD` and `RVEA` need reference directions. |
| Many objectives with constraints | `CTAEA`, `NSGA3` | |
| Multi-objective with constraints | `NSGA2`, `SPEA2`, `SMSEMOA` | |
| You have a reference point or preferences | `RNSGA2`, `RNSGA3` | Focus the search near the reference points. |
| A decision maker guides the search | `PINSGA2` | Interactive or automated preferences. |
| Dynamic problem that changes over time | `DNSGA2`, `KGB` | |
| Bi-objective, CMA-ES based | `MOCMAES`, `COMOCMAES` | Unconstrained. `COMOCMAES` needs an explicit `reference_point` and `pip install comocma`. |
| Discrete or permutation variables | `GA`, `NSGA2`, `BRKGA` | Pass your own sampling, crossover and mutation, see the customization pages. |

Reference directions for `NSGA3`, `MOEAD` and `RVEA` come from `from pymoo.util.ref_dirs import get_reference_directions`; use `get_reference_directions("das-dennis", n_obj, n_partitions=12)` as a start. The number of directions grows quickly with the number of objectives, so use fewer partitions for 6 or more objectives.

## Choosing an Indicator

| You want to | Use | Needs |
|---|---|---|
| Compare algorithms and the true front is unknown | `HV` (hypervolume, `pymoo.indicators.hv`) | A reference point worse than all solutions. |
| Compare algorithms and the true front is known | `IGDPlus` (`pymoo.indicators.igd_plus`) | `problem.pareto_front()`. Prefer it over `IGD`. |
| Convergence only | `GD`, `GDPlus` | The true front. |
| Spread of the solutions | `SpacingIndicator` (`pymoo.indicators.spacing`) | |
| Quality close to preferences | `RMetric` (`pymoo.indicators.rmetric`) | Reference points. |

Lower is better for `GD`, `GDPlus`, `IGD` and `IGDPlus`; higher is better for `HV`. Details are in the [performance indicator](../misc/indicators.ipynb) page.

## Cheat Sheet

+++

Single call to run an algorithm, read the result and score it:

```{code-cell} ipython3
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.optimize import minimize
from pymoo.problems import get_problem

problem = get_problem("zdt1")

res = minimize(problem, NSGA2(pop_size=40), ("n_gen", 50), seed=1, verbose=False)

print("solutions:", res.F.shape, "decision variables:", res.X.shape)
print("IGD+:", IGDPlus(problem.pareto_front())(res.F))
```

Many objectives with reference directions:

```{code-cell} ipython3
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.util.ref_dirs import get_reference_directions

problem = get_problem("dtlz2", n_obj=4)
ref_dirs = get_reference_directions("das-dennis", 4, n_partitions=6)

res = minimize(problem, NSGA3(ref_dirs=ref_dirs), ("n_gen", 100), seed=1, verbose=False)

print("solutions:", res.F.shape)
```

+++
