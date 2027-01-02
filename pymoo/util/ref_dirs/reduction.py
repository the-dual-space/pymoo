"""Reduction-based reference direction factory using k-means clustering."""

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist as scipy_cdist

from pymoo.util.reference_direction import (
    ReferenceDirectionFactory,
    sample_on_unit_simplex,
    select_points_with_maximum_distance,
    get_partition_closest_to_points,
    UniformReferenceDirectionFactory,
)


def _project_onto_unit_simplex_rows(X: NDArray) -> NDArray:
    """Vectorized recursive projection of rows onto the unit simplex (x >= 0, sum(x) = 1)."""
    out = X.copy()
    n_dim = out.shape[1]
    active = np.flatnonzero(np.any(out < 0.0, axis=1))
    while len(active) > 0:
        sub = out[active]
        sub[sub < 0.0] = 0.0
        subspace = sub > 0.0
        counts = subspace.sum(axis=1)
        zero_rows = counts == 0
        denom = np.where(counts > 0, counts, 1).astype(np.float64)
        shift = (sub.sum(axis=1) - 1.0) / denom
        projected = np.where(subspace, sub - shift[:, None], 0.0)
        if np.any(zero_rows):
            projected[zero_rows] = 1.0 / n_dim
        out[active] = projected
        active = active[np.any(projected < 0.0, axis=1)]
    X[:] = out
    return X


def kmeans(
    X: NDArray,
    centroids: NDArray,
    n_max_iter: int,
    a_tol: float,
    n_ignore: int,
) -> NDArray:
    """Perform k-means clustering on the unit simplex.

    Args:
        X: Data points to cluster.
        centroids: Initial centroids, modified in-place.
        n_max_iter: Maximum number of iterations.
        a_tol: Convergence tolerance.
        n_ignore: Number of initial centroids to keep fixed.

    Returns:
        The final centroids.
    """
    n_max_iter = int(n_max_iter)
    if n_max_iter <= 0 or len(X) == 0 or len(centroids) == 0:
        return centroids

    X_arr = np.asarray(X, dtype=np.float64)
    n_dim = X_arr.shape[1]
    n_centroids = len(centroids)
    use_sq = bool(X_arr.size == 0 or np.max(np.abs(X_arr)) <= 1e150)
    metric = "sqeuclidean" if use_sq else "euclidean"

    for _ in range(n_max_iter):
        # copy the old centroids
        last_centroids = np.copy(centroids)

        # assign all points to one of the centroids
        points_to_centroid = scipy_cdist(X_arr, centroids, metric=metric).argmin(axis=1)

        counts = np.bincount(points_to_centroid, minlength=n_centroids)
        non_empty = counts > 0
        if n_ignore > 0:
            non_empty[:n_ignore] = False
        update_idx = np.flatnonzero(non_empty)

        if len(update_idx) > 0:
            new_means = np.empty((len(update_idx), n_dim), dtype=np.float64)
            update_counts = counts[update_idx]
            for d in range(n_dim):
                new_means[:, d] = (
                    np.bincount(points_to_centroid, weights=X_arr[:, d], minlength=n_centroids)[update_idx]
                    / update_counts
                )
            centroids[update_idx] = new_means

        _project_onto_unit_simplex_rows(centroids)
        centroids /= centroids.sum(axis=1, keepdims=True)

        delta = np.abs(centroids - last_centroids).sum(axis=1).mean()

        if delta < a_tol:
            break

    return centroids


class ReductionBasedReferenceDirectionFactory(ReferenceDirectionFactory):
    """Factory for generating reference directions using reduction and k-means."""

    def __init__(
        self,
        n_dim: int,
        n_points: int | None,
        scaling: float | None = None,
        n_sample_points: int = 10000,
        sampling: str = "kraemer",
        kmeans: bool = True,
        kmeans_max_iter: int = 1000,
        kmeans_a_tol: float = 0.0001,
        **kwargs,  # type: ignore[no-untyped-def]
    ) -> None:
        """Initialize the reduction-based reference direction factory.

        Args:
            n_dim: Number of objectives.
            n_points: Number of reference directions to generate.
            scaling: Scaling factor for the reference directions.
            n_sample_points: Number of points to sample from the simplex.
            sampling: Sampling method ("kraemer" or other).
            kmeans: Whether to apply k-means refinement.
            kmeans_max_iter: Maximum iterations for k-means.
            kmeans_a_tol: Convergence tolerance for k-means.
            **kwargs: Additional arguments for parent class.

        Raises:
            Exception: If n_points is None.
        """
        super().__init__(n_dim, scaling, **kwargs)
        self.n_sample_points = n_sample_points
        self.sampling = sampling
        self.kmeans = kmeans
        self.kmeans_max_iter = kmeans_max_iter
        self.kmeans_a_tol = kmeans_a_tol

        if n_points is None:
            raise Exception("Please provide the number of points to be factored!")

        self.n_points = n_points

    def _do(self, random_state: int | None = None) -> NDArray:
        """Generate reference directions.

        Args:
            random_state: Random seed for reproducibility.

        Returns:
            Array of reference directions.
        """
        rnd = sample_on_unit_simplex(
            self.n_sample_points,
            self.n_dim,
            random_state=random_state,
            unit_simplex_mapping=self.sampling,
        )

        def h(n: int) -> int:
            return get_partition_closest_to_points(n, self.n_dim)

        H = h(self.n_points)

        E = UniformReferenceDirectionFactory(self.n_dim, n_partitions=H).do()
        E = E[np.any(E == 0, axis=1)]

        # add the edge coordinates
        X = np.vstack([E, rnd])

        I = select_points_with_maximum_distance(  # noqa: E741
            X, self.n_points, selected=list(range(len(E)))
        )
        centroids = X[I].copy()

        if self.kmeans:
            centroids = kmeans(X, centroids, self.kmeans_max_iter, self.kmeans_a_tol, len(E))

        return centroids
