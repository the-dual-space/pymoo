"""Riesz energy-based reference direction generation."""

import numpy as np

from pymoo.gradient.grad_autograd import log, sqrt, triu_indices
from pymoo.util.ref_dirs.construction import ConstructionBasedReferenceDirectionFactory
from pymoo.util.ref_dirs.misc import (
    project_onto_sum_equals_zero_plane,
    project_onto_unit_simplex_recursive,
)
from pymoo.util.ref_dirs.optimizer import Adam
from pymoo.util.ref_dirs.reduction import ReductionBasedReferenceDirectionFactory
from pymoo.util.reference_direction import (
    ReferenceDirectionFactory,
    scale_reference_directions,
)


class RieszEnergyReferenceDirectionFactory(ReferenceDirectionFactory):
    def __init__(
        self,
        n_dim,
        n_points,
        ref_points=None,
        return_as_tuple=False,
        n_max_iter=1000,
        n_until_optimizer_reset=30,
        sampling="reduction",
        norm_gradients=True,
        verify_gradient=False,
        freeze_edges=False,
        precision=1e-5,
        restarts=True,
        X=None,
        d=None,
        callback=None,
        **kwargs,
    ):

        super().__init__(n_dim, **kwargs)

        self.n_points = n_points
        self.n_max_iter = n_max_iter
        self.n_max_not_improved = n_until_optimizer_reset
        self.return_as_tuple = return_as_tuple
        self.sampling = sampling
        self.X = X
        self.ref_points = ref_points
        self.precision = precision
        self.verify_gradient = verify_gradient
        self.norm_gradients = norm_gradients
        self.freeze_edges = freeze_edges
        self.d = d
        self.callback = callback
        self.restarts = restarts

        # experiments have shown that dimensions squared is good value to choose here
        if self.d is None:
            self.d = n_dim * 2

    def _step(self, optimizer, X, freeze=None):
        free = np.logical_not(freeze) if freeze is not None else slice(None)

        obj, grad = calc_potential_energy_with_grad(X, self.d, return_mutual_dist=False)
        # obj, grad = value_and_grad(calc_potential_energy)(X, self.d)

        if self.verify_gradient:
            from autograd import value_and_grad

            _obj, _grad = value_and_grad(calc_potential_energy)(X, self.d)
            if np.abs(grad - _grad).mean() > 1e-5:
                print("GRADIENT IMPLEMENTATION IS INCORRECT!")

        # set the gradients for frozen points to zero - make them not to move
        if freeze is not None:
            grad[freeze] = 0

        # project the gradient to have a sum of zero - guarantees to stay on the simplex
        proj_grad = project_onto_sum_equals_zero_plane(grad)

        # normalize the gradients by the largest gradient norm
        if self.norm_gradients:
            norm = np.linalg.norm(proj_grad, axis=1)
            proj_grad = proj_grad / max(norm.max(), 1e-24)

        # apply a step of gradient descent by subtracting the projected gradient with a learning rate
        X = optimizer.next(X, proj_grad)

        # project the out of bounds points back onto the unit simplex
        X[free] = _project_onto_unit_simplex(X[free])

        # because of floating point issues make sure it is on the unit simplex
        X /= X.sum(axis=1)[:, None]

        return X, obj

    def _solve(self, X, F=None, freeze_edges=True):
        n_points = len(X)
        ret, obj = X, np.inf
        n_not_improved = 0

        # get the edge mask
        if freeze_edges:
            freeze = np.any(X < 1e-16, axis=1)
        else:
            freeze = np.full(len(X), False)

        # if additional points to be frozen are provided - add them to the X and mark them as frozen
        if F is not None:
            X = np.vstack([X, F])
            freeze = np.concatenate([freeze, np.full(len(F), True)])

        # if all points are frozen - simply return the requested points
        if np.all(freeze):
            return X[:n_points]

        # initialize the optimizer for the run
        self.optimizer = Adam(alpha=0.005)

        if self.callback is not None:
            self.callback(self, X)

        # for each iteration of gradient descent
        for i in range(self.n_max_iter):
            # execute one optimization step
            _X, _obj = self._step(self.optimizer, X, freeze=freeze)

            # if it is the current best solution -> store it
            if _obj < obj:
                ret, obj, n_not_improved = _X, _obj, 0
            else:
                n_not_improved += 1

            # evaluate how much the points have moved
            delta = float(np.abs(_X[:n_points] - X[:n_points]).mean())

            if self.verbose:
                print(i, "objective", _obj, "delta", delta)

            # if there was only a little delta during the last iteration -> terminate
            if delta < self.precision or np.isnan(_obj):
                break

            # reset the optimizer if the objective value has not improved x iterations
            if self.restarts and n_not_improved > self.n_max_not_improved:
                self.optimizer = Adam(alpha=self.optimizer.alpha / 2)
                _X = ret
                n_not_improved = 0

            # otherwise use the new points for the next iteration
            X = _X

            if self.callback is not None:
                self.callback(self, X)

        return ret[:n_points]

    def _do(self, random_state=None):
        X = self.X

        # if no initial points are provided by the user
        if X is None:
            if self.sampling == "reduction":
                X = ReductionBasedReferenceDirectionFactory(self.n_dim, self.n_points, kmeans=True, lexsort=False).do(
                    random_state=random_state
                )

            elif self.sampling == "construction":
                X = ConstructionBasedReferenceDirectionFactory(self.n_dim, self.n_points).do(random_state=random_state)
            else:
                raise Exception("Unknown sampling method. Either reduction or construction.")

        X = self._solve(X, freeze_edges=self.freeze_edges)

        if self.ref_points is not None:
            X, R = self.calc_ref_points(X, self.ref_points)

            if self.return_as_tuple:
                return X, R
            else:
                return np.vstack([X, R])

        return X

    def calc_ref_points(self, X, ref_points):
        n_points = len(X)

        # the center needed for translations
        centroid = np.full((1, self.n_dim), 1 / self.n_dim)

        R = []

        # for each reference point provided by the user
        for entry in ref_points:
            ref_point, n_points_of_ref = entry.get("coordinates"), entry.get("n_points")
            scale, volume = entry.get("scale"), entry.get("volume")

            if scale is None:
                if volume is None:
                    raise Exception("Either define scale or volume!")
                else:
                    scale = volume ** (self.n_dim - 1)

            # retrieve all points to consider
            _X = np.vstack([X] + R)

            # translate X to make the simplex to fill the unit
            v = centroid - ref_point
            X_t = _X + v
            X_t = scale_reference_directions(X_t, 1 / scale)

            # find the indices of points which are used as edges
            I = np.where(np.any(X_t < 1e-5, axis=1))[0]  # noqa: E741

            # create new points in the simplex where reference directions are supposed to be optimized
            _n_points = n_points_of_ref + (n_points - len(I))
            _R = ReductionBasedReferenceDirectionFactory(
                self.n_dim, n_points=_n_points, kmeans=True, lexsort=False
            ).do()

            # detect the edges and just optimize them and shrink later
            outer = np.any(_R == 0, axis=1)
            inner = ~outer

            # rescale the reference directions to be not too close to existing points
            _R = scale_reference_directions(_R, 0.9)

            # optimize just the edges
            _R[outer] = self._solve(_R[outer], F=np.vstack([X_t[I], _R[inner]]), freeze_edges=False)

            # no set the reference point and freeze it
            # closest_to_centroid = cdist(centroid, _R).argmin()
            # outer[closest_to_centroid] = True
            # inner[closest_to_centroid] = False
            # _R[closest_to_centroid] = centroid

            # now when translated the reference point becomes the centroid - fix that point to be included
            _R[inner] = self._solve(_R[inner], F=np.vstack([X_t[I], _R[outer]]), freeze_edges=False)

            # rescale and translate them back
            _R_t = scale_reference_directions(_R, scale)
            _R_t = _R_t - v

            # if any point is out of bounds - volume was too large
            if not np.all(_R_t >= 0):
                # get the corner points if not transformed
                V = np.eye(self.n_dim) - centroid

                # get the corner points of the ref dir simplex
                P = ref_point + scale * V
                E = centroid + scale * V

                # project because at least is out of points
                P_proj = project_onto_unit_simplex_recursive(np.copy(P))

                for i in range(len(P)):
                    if not np.all(P[i] == P_proj[i]):
                        _R_t = scale_reference_directions(_R, scale)
                        _R_t = _R_t - (E[i] - P_proj[i])

                        if np.all(_R_t >= 0):
                            break

            n_points += n_points_of_ref
            R.append(_R_t)

            # filter out points from to be removed from the original array
            X = X[[i for i in I if i < len(X)]]

        R = np.vstack(R)

        return X, R


# ---------------------------------------------------------------------------------------------------------
# Energy Functions
# ---------------------------------------------------------------------------------------------------------

_ENERGY_TILE_SIZE = 64


def _int_pow(base, exp):
    """Exact binary exponentiation for positive integer exponents (avoids transcendental pow)."""
    res = None
    b = base.copy()
    e = exp
    while e > 0:
        if e & 1:
            if res is None:
                res = b.copy()
            else:
                res *= b
        e >>= 1
        if e > 0:
            b *= b
    return res


def squared_dist(A, B):
    return ((A[:, None] - B[None, :]) ** 2).sum(axis=2)


def _project_onto_unit_simplex(X):
    """Vectorized exact recursive projection onto the unit simplex (in-place)."""
    oob = np.flatnonzero(np.any(X < 0.0, axis=1))
    if len(oob) == 0:
        return X

    out = X[oob].copy()
    active_idx = np.arange(len(oob), dtype=np.intp)
    sub = out
    while len(active_idx) > 0:
        sub[sub < 0.0] = 0.0
        active = sub > 0.0
        counts = active.sum(axis=1)
        safe_counts = np.where(counts > 0, counts, 1)
        shift = np.where(counts > 0, (sub.sum(axis=1) - 1.0) / safe_counts, 0.0)
        sub = np.where(active, sub - shift[:, None], 0.0)
        out[active_idx] = sub
        still_neg = np.any(sub < 0.0, axis=1)
        if not np.any(still_neg):
            break
        active_idx = active_idx[still_neg]
        sub = sub[still_neg]

    X[oob] = out
    return X


def calc_potential_energy(A, d):
    n = len(A)
    if n <= 1:
        return -np.inf
    i, j = triu_indices(n, 1)
    D = sqrt(squared_dist(A, A)[i, j])
    eps = 10.0 ** (-320.0 / (d + 2.0))
    # Preserve autograd differentiability (no in-place mutation on ArrayBox)
    import autograd.numpy as anp

    D = anp.where(D < eps, eps, D)
    energy = anp.log(anp.mean(1.0 / (D**d)))
    return energy


def calc_potential_energy_with_grad(x, d, return_mutual_dist=False):
    x = np.ascontiguousarray(x, dtype=np.float64)
    n, m = x.shape
    n_pairs = n * (n - 1) // 2
    if n <= 1:
        ret = [-np.inf, np.zeros_like(x)]
        if return_mutual_dist:
            ret.append(np.empty(0, dtype=np.float64))
        return tuple(ret)

    # Smallest distance floor to prevent float64 overflow during gradient calculation
    eps = 10.0 ** (-320.0 / (d + 2.0))
    eps2 = eps * eps

    is_int = isinstance(d, (int, np.integer)) or (isinstance(d, (float, np.floating)) and d.is_integer())
    d_int = int(d) if is_int else None
    use_even = is_int and d_int > 0 and (d_int % 2 == 0)
    half_d = d_int // 2 if use_even else 0
    half_d_float = 0.5 * d

    energy = 0.0
    grad = np.zeros((n, m), dtype=np.float64)
    mutual_dist = np.empty(n_pairs, dtype=np.float64) if return_mutual_dist else None
    pair_offset = 0
    tri_cache = {}
    tile = _ENERGY_TILE_SIZE

    for i0 in range(0, n, tile):
        i1 = min(i0 + tile, n)
        bi = i1 - i0
        xi = x[i0:i1]
        gi = grad[i0:i1]

        # Diagonal block (upper triangle symmetrized for force accumulation)
        diff = xi[:, None, :] - xi[None, :, :]
        r2 = np.einsum("ijk,ijk->ij", diff, diff)
        tri = tri_cache.get(bi)
        if tri is None:
            tri = np.tril_indices(bi)
            tri_cache[bi] = tri
        np.maximum(r2, eps2, out=r2)
        r2[tri] = np.inf

        if return_mutual_dist:
            r_blk = np.sqrt(r2[triu_indices(bi, 1)])
            cnt = len(r_blk)
            mutual_dist[pair_offset : pair_offset + cnt] = r_blk
            pair_offset += cnt

        inv_r2 = 1.0 / r2
        w = _int_pow(inv_r2, half_d) if use_even else np.power(inv_r2, half_d_float)
        energy += float(w.sum())

        # w = r^{-(d+2)}; guard overflow when coincident pairs clamp at eps (0 / eps^(d+2) == 0)
        with np.errstate(over="ignore"):
            w *= inv_r2
        if not np.all(np.isfinite(w)):
            with np.errstate(over="ignore", invalid="ignore"):
                w_safe = np.where(np.isfinite(w), w, 1.0 / (np.sqrt(r2) ** (d + 2)))
                zero_pair = np.all(diff == 0.0, axis=2)
                if np.any(zero_pair):
                    w_safe[zero_pair] = 0.0
                w = w_safe
        w += w.T
        gi += np.einsum("ij,ijk->ik", w, diff)

        # Off-diagonal upper blocks j0 > i0
        for j0 in range(i1, n, tile):
            j1 = min(j0 + tile, n)
            xj = x[j0:j1]
            gj = grad[j0:j1]

            diff = xi[:, None, :] - xj[None, :, :]
            r2 = np.einsum("ijk,ijk->ij", diff, diff)
            np.maximum(r2, eps2, out=r2)

            if return_mutual_dist:
                cnt = bi * (j1 - j0)
                mutual_dist[pair_offset : pair_offset + cnt] = np.sqrt(r2).ravel()
                pair_offset += cnt

            inv_r2 = 1.0 / r2
            w = _int_pow(inv_r2, half_d) if use_even else np.power(inv_r2, half_d_float)
            energy += float(w.sum())

            w *= inv_r2
            if not np.all(np.isfinite(w)):
                with np.errstate(over="ignore", invalid="ignore"):
                    w = np.where(np.isfinite(w), w, diff / (np.sqrt(r2) ** (d + 2))[..., None])
            gi += np.einsum("ij,ijk->ik", w, diff)
            gj -= np.einsum("ij,ijk->jk", w, diff)

    log_energy = -np.log(n_pairs) + np.log(energy)
    grad *= -d / energy

    ret = [log_energy, grad]
    if return_mutual_dist:
        ret.append(mutual_dist)

    return tuple(ret)
