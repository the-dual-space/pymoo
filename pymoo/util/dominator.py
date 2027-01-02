"""Utilities for determining dominance relations between individuals."""

from typing import Any

import numpy as np


def get_relation(ind_a: Any, ind_b: Any) -> int:
    """Get dominance relation between two individuals.

    Args:
        ind_a: First individual.
        ind_b: Second individual.

    Returns:
        1 if ind_a dominates ind_b, -1 if ind_b dominates ind_a, 0 if indifferent.
    """
    return Dominator.get_relation(ind_a.F, ind_b.F, ind_a.CV[0], ind_b.CV[0])


class Dominator:
    """Utility class for computing dominance relations."""

    @staticmethod
    def get_relation(a: Any, b: Any, cva: Any = None, cvb: Any = None) -> int:
        """Determine dominance relation between two objective vectors.

        Args:
            a: Objective vector of first solution.
            b: Objective vector of second solution.
            cva: Constraint violation of first solution.
            cvb: Constraint violation of second solution.

        Returns:
            1 if a dominates b, -1 if b dominates a, 0 if indifferent.
        """
        if cva is not None and cvb is not None:
            if cva < cvb:
                return 1
            elif cvb < cva:
                return -1

        val = 0
        for i in range(len(a)):
            if a[i] < b[i]:
                if val == -1:
                    return 0
                val = 1
            elif b[i] < a[i]:
                if val == 1:
                    return 0
                val = -1
        return val

    @staticmethod
    def calc_domination_matrix_loop(F: Any, G: Any) -> Any:
        """Calculate domination matrix using constraint-first dominance relations.

        Args:
            F: Population objectives array.
            G: Population constraint violations array.

        Returns:
            Domination matrix where M[i,j] = 1 if i dominates j,
            -1 if j dominates i, 0 otherwise.
        """
        F_arr = np.asarray(F)
        n = F_arr.shape[0]
        if n == 0:
            return np.zeros((0, 0), dtype=float)

        if G is None or (hasattr(G, "size") and G.size == 0):
            return Dominator.calc_domination_matrix(F_arr).astype(float, copy=False)

        G_arr = np.asarray(G)
        if G_arr.size == 0:
            return Dominator.calc_domination_matrix(F_arr).astype(float, copy=False)

        CV = np.sum(G_arr * (G_arr > 0).astype(float), axis=1)

        # Preserve exact upper-triangle loop semantics when any CV is NaN.
        if np.isnan(CV).any():
            M_obj = Dominator.calc_domination_matrix(F_arr).astype(float, copy=False)
            cv_fin = np.nan_to_num(CV, nan=-1.0)
            cv_i = cv_fin[:, None]
            cv_j = cv_fin[None, :]
            has_nan = np.isnan(CV)[:, None] | np.isnan(CV)[None, :]
            rel = np.where(has_nan, M_obj, np.where(cv_i < cv_j, 1.0, np.where(cv_i > cv_j, -1.0, M_obj)))
            return np.triu(rel) - np.triu(rel, k=1).T

        M = np.zeros((n, n), dtype=float)
        order = np.argsort(CV, kind="quicksort")
        cv_s = CV[order]
        change = np.flatnonzero(cv_s[1:] != cv_s[:-1]) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [n]))

        if len(starts) == 1:
            return Dominator.calc_domination_matrix(F_arr).astype(float, copy=False)

        for s, e in zip(starts, ends):
            if e - s > 1:
                idx = order[s:e]
                M[np.ix_(idx, idx)] = Dominator.calc_domination_matrix(F_arr[idx])

        for i in range(len(starts) - 1):
            rows = order[starts[i] : ends[i]]
            cols = order[starts[i + 1] :]
            M[np.ix_(rows, cols)] = 1.0
            M[np.ix_(cols, rows)] = -1.0

        return M

    @staticmethod
    def calc_domination_matrix(F: Any, _F: Any = None, epsilon: float = 0.0) -> Any:
        """Calculate domination matrix using memory-efficient vectorized method.

        Args:
            F: Population objectives array.
            _F: Reference front (if None, uses F).
            epsilon: Tolerance for domination relation.

        Returns:
            Domination matrix where M[i,j] = 1 if i dominates j,
            -1 if j dominates i, 0 otherwise.
        """
        F_arr = np.asarray(F)
        symmetric = _F is None
        R_arr = F_arr if symmetric else np.asarray(_F)

        n = F_arr.shape[0]
        m = R_arr.shape[0]
        if n == 0 or m == 0:
            return np.zeros((n, m), dtype=np.int64)

        k = F_arr.shape[1]
        if k == 0:
            return np.zeros((n, m), dtype=np.int64)

        eps = float(epsilon)

        # Single-objective fast path
        if k == 1:
            f0 = F_arr[:, 0]
            r0 = R_arr[:, 0]
            sm = (f0 + eps)[:, None] < r0[None, :]
            lg = f0[:, None] > (r0 + eps)[None, :]
            return sm.astype(np.int64) - lg.astype(np.int64)

        # Exact IEEE-754 NaN semantics without repeat/tile materialization
        if np.isnan(F_arr).any() or (not symmetric and np.isnan(R_arr).any()):
            M = np.zeros((n, m), dtype=np.int64)
            bs = 64
            for i0 in range(0, n, bs):
                i1 = min(i0 + bs, n)
                L_blk = F_arr[i0:i1, None, :]
                sm = np.any(L_blk + eps < R_arr[None, :, :], axis=2)
                lg = np.any(L_blk > R_arr[None, :, :] + eps, axis=2)
                sub = (sm & ~lg).view(np.int8)
                sub -= (lg & ~sm).view(np.int8)
                if sub.any():
                    M[i0:i1] = sub
            return M

        # Pre-extract contiguous per-objective columns for unit-stride SIMD comparisons
        F_cols = [np.ascontiguousarray(F_arr[:, d]) for d in range(k)]
        R_cols = F_cols if symmetric else [np.ascontiguousarray(R_arr[:, d]) for d in range(k)]
        has_eps = eps != 0.0
        F_eps = [c + eps for c in F_cols] if has_eps else F_cols
        R_eps = [c + eps for c in R_cols] if has_eps else R_cols

        block_size = 64

        if not symmetric:
            M = np.zeros((n, m), dtype=np.int64)
            for i0 in range(0, n, block_size):
                i1 = min(i0 + block_size, n)
                sm = F_eps[0][i0:i1, None] < R_cols[0][None, :]
                lg = F_cols[0][i0:i1, None] > R_eps[0][None, :]
                for d in range(1, k):
                    sm |= F_eps[d][i0:i1, None] < R_cols[d][None, :]
                    lg |= F_cols[d][i0:i1, None] > R_eps[d][None, :]
                sub = (sm & ~lg).view(np.int8)
                sub -= (lg & ~sm).view(np.int8)
                nnz = int(np.count_nonzero(sub))
                if nnz == 0:
                    continue
                if nnz * 6 < sub.size:
                    rs, cs = np.nonzero(sub)
                    M[i0 + rs, cs] = sub[rs, cs]
                else:
                    M[i0:i1] = sub
            return M

        # Symmetric case (_F is None): exploit antisymmetry M[j, i] = -M[i, j] and COW zero pages
        M = np.zeros((n, n), dtype=np.int64)
        has_dense = False

        for i0 in range(0, n, block_size):
            i1 = min(i0 + block_size, n)

            # Diagonal block [i0:i1, i0:i1]
            sm = F_eps[0][i0:i1, None] < F_cols[0][None, i0:i1]
            lg = F_cols[0][i0:i1, None] > R_eps[0][None, i0:i1]
            for d in range(1, k):
                sm |= F_eps[d][i0:i1, None] < F_cols[d][None, i0:i1]
                lg |= F_cols[d][i0:i1, None] > R_eps[d][None, i0:i1]
            sub = (sm & ~lg).view(np.int8)
            sub -= (lg & ~sm).view(np.int8)
            nnz = int(np.count_nonzero(sub))
            if nnz > 0:
                if nnz * 6 < sub.size:
                    rs, cs = np.nonzero(sub)
                    M[i0 + rs, i0 + cs] = sub[rs, cs]
                else:
                    M[i0:i1, i0:i1] = sub

            # Strictly upper block [i0:i1, i1:n]
            if i1 < n:
                sm = F_eps[0][i0:i1, None] < F_cols[0][None, i1:]
                lg = F_cols[0][i0:i1, None] > R_eps[0][None, i1:]
                for d in range(1, k):
                    sm |= F_eps[d][i0:i1, None] < F_cols[d][None, i1:]
                    lg |= F_cols[d][i0:i1, None] > R_eps[d][None, i1:]
                sub = (sm & ~lg).view(np.int8)
                sub -= (lg & ~sm).view(np.int8)
                nnz = int(np.count_nonzero(sub))
                if nnz > 0:
                    if nnz * 6 < sub.size:
                        rs, cs = np.nonzero(sub)
                        vals = sub[rs, cs]
                        gi = i0 + rs
                        gj = i1 + cs
                        M[gi, gj] = vals
                        M[gj, gi] = -vals
                    else:
                        M[i0:i1, i1:] = sub
                        has_dense = True

        # Mirror strictly upper blocks to lower triangle in L2-friendly tiles
        if has_dense:
            for i0 in range(0, n, block_size):
                i1 = min(i0 + block_size, n)
                for j0 in range(i0 + block_size, n, block_size):
                    j1 = min(j0 + block_size, n)
                    M[j0:j1, i0:i1] = -M[i0:i1, j0:j1].T

        return M
