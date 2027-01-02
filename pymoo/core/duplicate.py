"""Duplicate elimination strategies for populations."""

import numpy as np
from scipy.spatial.distance import cdist as _scipy_cdist  # type: ignore[import-untyped]

from pymoo.util.misc import cdist


def default_attr(pop):
    return pop.get("X")


class DuplicateElimination:
    def __init__(self, func=None) -> None:
        super().__init__()
        self.func = func

        if self.func is None:
            self.func = default_attr

    def do(self, pop, *args, return_indices=False, to_itself=True):
        original = pop

        if len(pop) == 0:
            return (pop, [], []) if return_indices else pop

        if to_itself:
            pop = pop[~self._do(pop, None, np.full(len(pop), False))]

        for arg in args:
            if len(arg) > 0:
                if len(pop) == 0:
                    break
                elif len(arg) == 0:
                    continue
                else:
                    pop = pop[~self._do(pop, arg, np.full(len(pop), False))]

        if return_indices:
            no_duplicate, is_duplicate = [], []
            H = set(pop)

            for i, ind in enumerate(original):
                if ind in H:
                    no_duplicate.append(i)
                else:
                    is_duplicate.append(i)

            return pop, no_duplicate, is_duplicate
        else:
            return pop

    def _do(self, pop, other, is_duplicate):
        return is_duplicate


def _find_duplicates_self(X: np.ndarray, eps: float) -> np.ndarray:
    n, d = X.shape
    is_dup = np.zeros(n, dtype=bool)
    if n <= 1:
        return is_dup
    if d == 0:
        is_dup[1:] = True
        return is_dup

    # Sort along the dimension with the largest range. Since |a_k - b_k| <= ||a - b||_2,
    # any two points within Euclidean distance eps must also be within eps along this axis.
    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    col = int(np.argmax(maxs - mins))

    order = np.argsort(X[:, col], kind="quicksort")
    s_col = X[order, col]

    close = np.diff(s_col) <= eps
    if not close.any():
        return is_dup

    padded = np.empty(len(close) + 2, dtype=bool)
    padded[0] = False
    padded[1:-1] = close
    padded[-1] = False
    edges = np.flatnonzero(padded[1:] != padded[:-1])

    for k in range(0, len(edges), 2):
        c_start = int(edges[k])
        c_end = int(edges[k + 1]) + 1
        c_len = c_end - c_start

        if c_len == 2:
            a = order[c_start]
            b = order[c_start + 1]
            diff = X[a] - X[b]
            if float(np.sqrt(np.dot(diff, diff))) <= eps:
                if a < b:
                    is_dup[b] = True
                else:
                    is_dup[a] = True
            continue

        # Order cluster members by original index so earlier rows precede later ones.
        orig_idx = order[c_start:c_end]
        sub_order = np.argsort(orig_idx)
        orig_idx = orig_idx[sub_order]
        Xc = X[orig_idx]

        # Fold bitwise-identical rows: any exact duplicate of row r has distance 0 to r,
        # so by triangle inequality it is duplicate iff r is duplicate (or r is its earlier twin).
        if c_len > 8:
            Xc_cont = np.ascontiguousarray(Xc)
            row_view = Xc_cont.view(np.dtype((np.void, Xc_cont.dtype.itemsize * d))).reshape(-1)
            _, first_idx, inv = np.unique(row_view, return_index=True, return_inverse=True)
            inv = inv.reshape(-1)
            if len(first_idx) < c_len:
                is_dup_member = first_idx[inv] != np.arange(c_len)
                is_dup[orig_idx[is_dup_member]] = True
                reps_local = np.sort(first_idx)
                orig_idx = orig_idx[reps_local]
                Xc = Xc_cont[reps_local]
                c_len = len(orig_idx)
                if c_len <= 1:
                    continue

        if c_len <= 512:
            D = _scipy_cdist(Xc, Xc, metric="euclidean")
            D[np.triu_indices(c_len)] = np.inf
            hit = np.any(D <= eps, axis=1)
            if hit.any():
                is_dup[orig_idx[hit]] = True
        else:
            # Bounding-box diameter shortcut: if cluster diameter <= eps, every point is
            # within eps of Xc[0] (the earliest index in the cluster).
            span = Xc.max(axis=0) - Xc.min(axis=0)
            if float(np.sqrt(np.dot(span, span))) <= eps:
                is_dup[orig_idx[1:]] = True
                continue

            # Triangle-inequality cover-ball pruning for large unique clusters.
            # Each cover entry (p, r) guarantees that any later point c with d(c, p) <= r
            # has some earlier witness b < c with d(c, b) <= eps.
            cover_X = [Xc[0]]
            cover_r = [eps]
            cover_arr = Xc[:1]
            cover_rad = np.array([eps], dtype=float)
            bs = 256
            for i0 in range(1, c_len, bs):
                i1 = min(i0 + bs, c_len)
                B = Xc[i0:i1]
                D_cov = _scipy_cdist(B, cover_arr, metric="euclidean")
                covered = np.any(D_cov <= cover_rad[None, :], axis=1)
                if covered.all():
                    is_dup[orig_idx[i0:i1]] = True
                    continue
                if covered.any():
                    is_dup[orig_idx[i0:i1][covered]] = True
                for loc in np.flatnonzero(~covered):
                    p = i0 + int(loc)
                    dc = _scipy_cdist(Xc[p : p + 1], cover_arr, metric="euclidean")[0]
                    if np.any(dc <= cover_rad):
                        is_dup[orig_idx[p]] = True
                        continue
                    d_all = _scipy_cdist(Xc[p : p + 1], Xc[:p], metric="euclidean")[0]
                    d_min = float(d_all.min())
                    if d_min <= eps:
                        is_dup[orig_idx[p]] = True
                        rem_r = eps - d_min
                        if rem_r > 0.0:
                            cover_X.append(Xc[p])
                            cover_r.append(float(np.nextafter(rem_r, -np.inf)))
                    else:
                        cover_X.append(Xc[p])
                        cover_r.append(eps)
                cover_arr = np.asarray(cover_X)
                cover_rad = np.asarray(cover_r, dtype=float)

    return is_dup


def _find_duplicates_other(X: np.ndarray, _X: np.ndarray, eps: float) -> np.ndarray:
    n, d = X.shape
    m = _X.shape[0]
    is_dup = np.zeros(n, dtype=bool)
    if n == 0 or m == 0:
        return is_dup
    if d == 0:
        is_dup[:] = True
        return is_dup

    mins = np.minimum(X.min(axis=0), _X.min(axis=0))
    maxs = np.maximum(X.max(axis=0), _X.max(axis=0))
    col = int(np.argmax(maxs - mins))

    r_order = np.argsort(_X[:, col], kind="quicksort")
    r_col = _X[r_order, col]
    x_col = X[:, col]

    if eps == 0.0:
        lo = np.searchsorted(r_col, x_col, side="left")
        hi = np.searchsorted(r_col, x_col, side="right")
    else:
        lo = np.searchsorted(r_col, x_col - eps, side="left")
        hi = np.searchsorted(r_col, x_col + eps, side="right")

    counts = hi - lo
    active = np.flatnonzero(counts > 0)
    n_act = len(active)
    if n_act == 0:
        return is_dup

    act_counts = counts[active]
    total_pairs = int(act_counts.sum())

    # Small dense overlap fast path: direct C-level cdist avoids flat index materialization overhead.
    if total_pairs > 8 * n_act and n_act * m <= 65_536:
        D = _scipy_cdist(X[active], _X, metric="euclidean")
        hit = np.any(D <= eps, axis=1)
        if hit.any():
            is_dup[active[hit]] = True
        return is_dup

    # Vectorized candidate pair expansion (exact direct differences, zero cancellation).
    if total_pairs <= max(500_000, 64 * n_act):
        if n_act == 1:
            i = int(active[0])
            cands = r_order[lo[i] : hi[i]]
            diff = _X[cands] - X[i]
            dists = np.sqrt(np.einsum("ij,ij->i", diff, diff))
            is_dup[i] = bool(np.any(dists <= eps))
            return is_dup

        pair_rows = np.repeat(active, act_counts)
        cum = np.cumsum(act_counts)
        starts = cum - act_counts
        offsets = np.arange(total_pairs) - np.repeat(starts, act_counts)
        pair_cols = r_order[np.repeat(lo[active], act_counts) + offsets]

        chunk = 16384
        for p0 in range(0, total_pairs, chunk):
            p1 = min(p0 + chunk, total_pairs)
            pr = pair_rows[p0:p1]
            pc = pair_cols[p0:p1]
            diff = X[pr] - _X[pc]
            dists = np.sqrt(np.einsum("ij,ij->i", diff, diff))
            hit = dists <= eps
            if hit.any():
                is_dup[pr[hit]] = True
        return is_dup

    # Large dense overlap fallback: fold bitwise-identical rows in _X, then tiled exact cdist.
    _X_cont = np.ascontiguousarray(_X)
    rv = _X_cont.view(np.dtype((np.void, _X_cont.dtype.itemsize * d))).reshape(-1)
    _, first_idx = np.unique(rv, return_index=True)
    Xr = _X_cont[first_idx] if len(first_idx) < m else _X

    bs = 256
    Xa = X[active]
    for i0 in range(0, n_act, bs):
        i1 = min(i0 + bs, n_act)
        D = _scipy_cdist(Xa[i0:i1], Xr, metric="euclidean")
        hit = np.any(D <= eps, axis=1)
        if hit.any():
            is_dup[active[i0:i1][hit]] = True
    return is_dup


class DefaultDuplicateElimination(DuplicateElimination):
    def __init__(self, epsilon=1e-16, **kwargs) -> None:
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def calc_dist(self, pop, other=None):
        X = self.func(pop)

        if other is None:
            D = cdist(X, X)
            D[np.triu_indices(len(X))] = np.inf
        else:
            _X = self.func(other)
            D = cdist(X, _X)

        return D

    def _do(self, pop, other, is_duplicate):
        eps = float(self.epsilon)

        # Preserve exact compatibility if a subclass overrides calc_dist or uses +inf tolerance.
        if type(self).calc_dist is not DefaultDuplicateElimination.calc_dist or np.isposinf(eps):
            D = self.calc_dist(pop, other)
            D[np.isnan(D)] = np.inf
            is_duplicate[np.any(D <= eps, axis=1)] = True
            return is_duplicate

        if eps < 0.0 or len(pop) == 0:
            return is_duplicate

        X = np.asarray(self.func(pop), dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        n = X.shape[0]
        if n == 0:
            return is_duplicate

        if other is None:
            if n <= 1:
                return is_duplicate
            fin = np.isfinite(X).all(axis=1)
            if fin.all():
                dup = _find_duplicates_self(X, eps)
            else:
                idx = np.flatnonzero(fin)
                dup = np.zeros(n, dtype=bool)
                if len(idx) > 1:
                    dup[idx] = _find_duplicates_self(X[idx], eps)
            is_duplicate[dup] = True
            return is_duplicate

        _X = np.asarray(self.func(other), dtype=float)
        if _X.ndim == 1:
            _X = _X[:, None]
        if _X.shape[0] == 0:
            return is_duplicate

        fin_l = np.isfinite(X).all(axis=1)
        fin_r = np.isfinite(_X).all(axis=1)
        if fin_l.all() and fin_r.all():
            dup = _find_duplicates_other(X, _X, eps)
        else:
            il = np.flatnonzero(fin_l)
            ir = np.flatnonzero(fin_r)
            dup = np.zeros(n, dtype=bool)
            if len(il) > 0 and len(ir) > 0:
                dup[il] = _find_duplicates_other(X[il], _X[ir], eps)
        is_duplicate[dup] = True
        return is_duplicate


def to_float(val):
    if isinstance(val, bool) or isinstance(val, np.bool_):
        return 0.0 if val else 1.0
    else:
        return val


class ElementwiseDuplicateElimination(DefaultDuplicateElimination):
    def __init__(self, cmp_func=None, **kwargs) -> None:
        super().__init__(**kwargs)

        if cmp_func is None:
            cmp_func = self.is_equal

        self.cmp_func = cmp_func

    def is_equal(self, a, b):
        pass

    def _do(self, pop, other, is_duplicate):

        if other is None:
            for i in range(len(pop)):
                for j in range(i + 1, len(pop)):
                    val = to_float(self.cmp_func(pop[i], pop[j]))
                    if val < self.epsilon:
                        is_duplicate[i] = True
                        break
        else:
            for i in range(len(pop)):
                for j in range(len(other)):
                    val = to_float(self.cmp_func(pop[i], other[j]))
                    if val < self.epsilon:
                        is_duplicate[i] = True
                        break

        return is_duplicate


def to_hash(x):
    try:
        h = hash(x)
    except:  # noqa: E722
        try:
            h = hash(str(x))
        except:  # noqa: E722
            raise Exception("Hash could not be calculated. Please use another duplicate elimination.")

    return h


class HashDuplicateElimination(DuplicateElimination):
    """Find duplicates by their hash, without comparing pairs of solutions.

    By default, the individual itself is hashed. `Individual` does not define `__hash__`, so no two individuals are
    duplicates unless a subclass defines it, for example from a problem-specific ID.

    Args:
        func: Returns a hashable key for an individual. Individuals with an equal key are duplicates.
    """

    def __init__(self, func=to_hash) -> None:
        super().__init__()
        self.func = func

    def _do(self, pop, other, is_duplicate):
        H = set()

        if other is not None:
            for o in other:
                H.add(self.func(o))

        for i, ind in enumerate(pop):
            h = self.func(ind)

            if h in H:
                is_duplicate[i] = True
            else:
                H.add(h)

        return is_duplicate


class NoDuplicateElimination(DuplicateElimination):
    def do(self, pop, *args, **kwargs):
        return pop
