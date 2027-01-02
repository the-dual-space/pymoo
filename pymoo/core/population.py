"""Population class for managing multiple individuals."""

from operator import attrgetter
from typing import Callable, Any, Optional

import numpy as np

from pymoo.core.individual import Individual

_INDIVIDUAL_DIRECT_FIELDS = {
    "X": "_X",
    "F": "_F",
    "G": "_G",
    "H": "_H",
    "dF": "_dF",
    "dG": "_dG",
    "dH": "_dH",
    "ddF": "_ddF",
    "ddG": "_ddG",
    "ddH": "_ddH",
}

_INDIVIDUAL_DIRECT_SET_FIELDS = {
    **_INDIVIDUAL_DIRECT_FIELDS,
    "CV": "_CV",
}

_STD_INDIVIDUAL_CLS = Individual


class Population(np.ndarray):
    def __new__(cls, individuals: Individual | list[Individual] | None = None):
        individuals = individuals if individuals is not None else []
        if isinstance(individuals, Individual):
            individuals = [individuals]
        return np.array(individuals).view(cls)

    def has(self, key: str) -> bool:
        inds = self.tolist()
        if not inds:
            return True
        if all(type(ind) is _STD_INDIVIDUAL_CLS for ind in inds):
            if hasattr(_STD_INDIVIDUAL_CLS, key):
                return True
            return all(key in ind.__dict__["data"] for ind in inds)
        return all(ind.has(key) for ind in inds)

    def collect(self, func: Callable, to_numpy: bool = True) -> list[Any] | np.ndarray:
        val = [func(ind) for ind in self.tolist()]
        if to_numpy:
            return np.array(val)
        return val

    def apply(self, func: Callable) -> None:
        self.collect(func, to_numpy=False)

    def set(self, *args, **kwargs) -> Optional["Population"]:

        # if population is empty just return
        if self.size == 0:
            return None

        # done for the old interface with the interleaving variable definition
        kwargs = interleaving_args(*args, kwargs=kwargs)
        n = len(self)
        inds = self.tolist()
        all_std = all(type(ind) is _STD_INDIVIDUAL_CLS for ind in inds)

        # for each entry in the dictionary set it to each individual
        for key, values in kwargs.items():
            is_iterable = hasattr(values, "__len__") and not isinstance(values, str)

            if is_iterable and len(values) != n:
                raise Exception("Population Set Attribute Error: Number of values and population size do not match!")

            attr = _INDIVIDUAL_DIRECT_SET_FIELDS.get(key) if all_std else None
            is_data_key = all_std and attr is None and not hasattr(_STD_INDIVIDUAL_CLS, key)

            if is_iterable:
                # 2D+ numeric ndarrays always yield non-owning row views -> copy directly (#455)
                is_nd_view_rows = isinstance(values, np.ndarray) and values.ndim >= 2 and values.dtype != object
                if is_nd_view_rows:
                    if attr is not None:
                        for ind, val in zip(inds, values):
                            ind.__dict__[attr] = val.copy()
                    elif is_data_key:
                        for ind, val in zip(inds, values):
                            ind.__dict__["data"][key] = val.copy()
                    else:
                        for ind, val in zip(inds, values):
                            ind.set(key, val.copy())
                elif attr is not None:
                    for ind, val in zip(inds, values):
                        if isinstance(val, np.ndarray) and not val.flags["OWNDATA"]:
                            val = val.copy()
                        ind.__dict__[attr] = val
                elif is_data_key:
                    for ind, val in zip(inds, values):
                        if isinstance(val, np.ndarray) and not val.flags["OWNDATA"]:
                            val = val.copy()
                        ind.__dict__["data"][key] = val
                else:
                    for ind, val in zip(inds, values):
                        if isinstance(val, np.ndarray) and not val.flags["OWNDATA"]:
                            val = val.copy()
                        ind.set(key, val)
            else:
                val = values.copy() if isinstance(values, np.ndarray) and not values.flags["OWNDATA"] else values
                if attr is not None:
                    for ind in inds:
                        ind.__dict__[attr] = val
                elif is_data_key:
                    for ind in inds:
                        ind.__dict__["data"][key] = val
                else:
                    for ind in inds:
                        ind.set(key, val)

        return self

    def get(self, *args, to_numpy: bool = True, **kwargs) -> Any | tuple[Any, ...]:
        n_args = len(args)
        if n_args == 0:
            return ()

        inds = self.tolist()
        n = len(inds)
        if n == 0:
            if to_numpy:
                res: list[Any] = [np.array([]) for _ in args]
            else:
                res = [[] for _ in args]
            return res[0] if n_args == 1 else tuple(res)

        if not kwargs and all(type(ind) is _STD_INDIVIDUAL_CLS for ind in inds):
            if n_args == 1:
                k = args[0]
                attr = _INDIVIDUAL_DIRECT_FIELDS.get(k)
                if attr is not None:
                    vals: list[Any] = list(map(attrgetter(attr), inds))
                elif k == "CV":
                    vals = []
                    append = vals.append
                    for ind in inds:
                        d = ind.__dict__
                        v = d["_CV"]
                        if v is not None and d["config"]["cache"]:
                            append(v)
                        else:
                            append(ind.CV)
                elif k == "FEAS" or hasattr(_STD_INDIVIDUAL_CLS, k):
                    vals = [getattr(ind, k) for ind in inds]
                else:
                    vals = [ind.__dict__["data"].get(k) for ind in inds]
                return np.array(vals) if to_numpy else vals

            # Pre-resolve each key's access strategy once across the population
            plan: list[tuple[int, str]] = []
            for k in args:
                attr = _INDIVIDUAL_DIRECT_FIELDS.get(k)
                if attr is not None:
                    plan.append((0, attr))
                elif k == "CV":
                    plan.append((3, "CV"))
                elif k == "FEAS" or hasattr(_STD_INDIVIDUAL_CLS, k):
                    plan.append((2, k))
                else:
                    plan.append((1, k))

            if n_args == 2:
                (m0, k0), (m1, k1) = plan
                if m0 == 0 and m1 == 0:
                    r0: list[Any] = list(map(attrgetter(k0), inds))
                    r1: list[Any] = list(map(attrgetter(k1), inds))
                elif m0 == 1 and m1 == 1:
                    r0 = [ind.__dict__["data"].get(k0) for ind in inds]
                    r1 = [ind.__dict__["data"].get(k1) for ind in inds]
                elif m0 == 0 and m1 == 1:
                    r0, r1 = [], []
                    a0, a1 = r0.append, r1.append
                    for ind in inds:
                        d = ind.__dict__
                        a0(d[k0])
                        a1(d["data"].get(k1))
                elif m0 == 0 and m1 == 3:
                    r0, r1 = [], []
                    a0, a1 = r0.append, r1.append
                    for ind in inds:
                        d = ind.__dict__
                        a0(d[k0])
                        v = d["_CV"]
                        a1(v if (v is not None and d["config"]["cache"]) else ind.CV)
                else:
                    r0, r1 = [], []
                    a0, a1 = r0.append, r1.append
                    for ind in inds:
                        d = ind.__dict__
                        if m0 == 0:
                            a0(d[k0])
                        elif m0 == 1:
                            a0(d["data"].get(k0))
                        elif m0 == 3:
                            v = d["_CV"]
                            a0(v if (v is not None and d["config"]["cache"]) else ind.CV)
                        else:
                            a0(getattr(ind, k0))
                        if m1 == 0:
                            a1(d[k1])
                        elif m1 == 1:
                            a1(d["data"].get(k1))
                        elif m1 == 3:
                            v = d["_CV"]
                            a1(v if (v is not None and d["config"]["cache"]) else ind.CV)
                        else:
                            a1(getattr(ind, k1))
                if to_numpy:
                    return np.array(r0), np.array(r1)
                return r0, r1

            lists: list[list[Any]] = [[] for _ in range(n_args)]
            for ind in inds:
                d = ind.__dict__
                for idx, (mode, key) in enumerate(plan):
                    if mode == 0:
                        lists[idx].append(d[key])
                    elif mode == 1:
                        lists[idx].append(d["data"].get(key))
                    elif mode == 3:
                        v = d["_CV"]
                        lists[idx].append(v if (v is not None and d["config"]["cache"]) else ind.CV)
                    else:
                        lists[idx].append(getattr(ind, key))

            if to_numpy:
                return tuple(np.array(lst) for lst in lists)
            return tuple(lists)

        val_dict: dict[Any, list[Any]] = {}
        for c in args:
            val_dict[c] = []

        for ind in inds:
            for c in args:
                val_dict[c].append(ind.get(c, **kwargs))

        res = [val_dict[c] for c in args]

        if to_numpy:
            res = [np.array(e) for e in res]

        if n_args == 1:
            return res[0]
        else:
            return tuple(res)

    @classmethod
    def merge(cls, a, b, *args) -> "Population":

        # do the regular merge between first and second element
        m = merge(a, b)

        # process the list of others and merge as well
        others = list(args)
        while len(others) > 0:
            m = merge(m, others.pop(0))

        return m

    @classmethod
    def create(cls, *args) -> "Population":
        return Population.__new__(cls, args)

    @classmethod
    def empty(cls, size: int = 0) -> "Population":
        individuals = [Individual() for _ in range(size)]
        return Population.__new__(cls, individuals)

    @classmethod
    def new(cls, *args, **kwargs) -> "Population":
        kwargs = interleaving_args(*args, kwargs=kwargs)

        if len(kwargs) > 0:
            sizes = {len(v) for _, v in kwargs.items()}
            if len(sizes) == 1:
                size = next(iter(sizes))
            else:
                raise Exception(
                    f"Population.new needs to be called with same-sized inputs, but the sizes are {sorted(sizes)}"
                )
        else:
            size = 0

        pop = Population.empty(size)
        pop.set(**kwargs)

        return pop


def pop_from_array_or_individual(
    array: Population | np.ndarray | Individual, pop: Population | None = None
) -> Population:
    # the population type can be different - (different type of individuals)
    if pop is None:
        pop = Population.empty()

    # provide a whole population object - (individuals might be already evaluated)
    if isinstance(array, Population):
        pop = array
    elif isinstance(array, np.ndarray):
        pop = pop.new("X", np.atleast_2d(array))
    elif isinstance(array, Individual):
        pop = Population.empty(1)
        pop[0] = array
    else:
        return None  # type: ignore

    return pop


def merge(
    a: Population | np.ndarray | Individual | None,
    b: Population | np.ndarray | Individual | None,
) -> Population:
    if a is None:
        assert b is not None, "Merge requires at least on non-empty Individual"
        return pop_from_array_or_individual(b)
    elif b is None:
        assert a is not None, "Merge requires at least on non-empty Individual"
        return pop_from_array_or_individual(a)

    a, b = pop_from_array_or_individual(a), pop_from_array_or_individual(b)

    if len(a) == 0:
        return b
    elif len(b) == 0:
        return a
    else:
        obj = np.concatenate([a, b]).view(Population)
        return obj


def interleaving_args(*args, kwargs=None):
    if len(args) % 2 != 0:
        raise Exception(f"Even number of arguments are required but {len(args)} arguments were provided.")

    if kwargs is None:
        kwargs = {}

    for i in range(int(len(args) / 2)):
        key, values = args[i * 2], args[i * 2 + 1]
        kwargs[key] = values
    return kwargs


def calc_cv(pop: Population, config: dict[Any, Any] | None = None) -> np.ndarray:

    if config is None:
        config = Individual.default_config()

    G, H = pop.get("G", "H")

    from pymoo.core.individual import calc_cv as func

    CV = np.array([func(g, h, config) for g, h in zip(G, H)])

    return CV
