"""Tests for reference direction generation, farthest-point selection, and k-means reduction."""

import numpy as np

from pymoo.algorithms.moo.pinsga2 import AutomatedDM, PINSGA2
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from pymoo.util.misc import cdist, find_duplicates
from pymoo.util.ref_dirs import MultiLayerReferenceDirectionFactory, get_reference_directions
from pymoo.util.ref_dirs.misc import project_onto_unit_simplex_recursive
from pymoo.util.ref_dirs.reduction import _project_onto_unit_simplex_rows, kmeans
from pymoo.util.reference_direction import (
    UniformReferenceDirectionFactory,
    das_dennis,
    das_dennis_recursion,
    map_onto_unit_simplex,
    select_points_with_maximum_distance,
)


def _ref_select_points_with_maximum_distance(X, n_select, selected=None, random_state=None):
    selected = [] if selected is None else list(selected)
    n_points = len(X)
    D = cdist(X, X)
    if len(selected) == 0:
        selected = [int(random_state.integers(n_points))]
    not_selected = [i for i in range(n_points) if i not in selected]
    dist_to_closest_selected = D[:, selected].min(axis=1)
    while len(selected) < n_select:
        idx_in_ns = dist_to_closest_selected[not_selected].argmax()
        chosen = int(not_selected[idx_in_ns])
        is_closer = D[chosen] < dist_to_closest_selected
        dist_to_closest_selected[is_closer] = D[chosen][is_closer]
        selected.append(chosen)
        not_selected = [pt for pt in not_selected if pt != chosen]
    return selected


def _ref_kmeans(X, centroids, n_max_iter, a_tol, n_ignore):
    C = centroids.copy()
    for _ in range(n_max_iter):
        last = C.copy()
        labels = cdist(X, C).argmin(axis=1)
        buckets = [[] for _ in range(len(C))]
        for j, k in enumerate(labels):
            buckets[k].append(j)
        for j in range(n_ignore, len(buckets)):
            C[j] = np.mean(X[buckets[j]], axis=0)
        project_onto_unit_simplex_recursive(C)
        C /= C.sum(axis=1)[:, None]
        delta = np.abs(C - last).sum(axis=1).mean()
        if delta < a_tol:
            break
    return C


def test_das_dennis_matches_recursion_exactly():
    # Zero partitions special case
    np.testing.assert_allclose(das_dennis(0, 3), np.full((1, 3), 1.0 / 3.0), rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(das_dennis(0, 1), np.ones((1, 1)), rtol=1e-15, atol=1e-15)

    for n_partitions, n_dim in [(1, 1), (5, 2), (12, 3), (6, 5), (4, 7)]:
        ref_dirs = []
        ref_dir = np.full(n_dim, np.nan)
        das_dennis_recursion(ref_dirs, ref_dir, n_partitions, n_partitions, 0)
        expected = np.concatenate(ref_dirs, axis=0)
        actual = das_dennis(n_partitions, n_dim)
        np.testing.assert_allclose(actual, expected, rtol=1e-15, atol=1e-15)
        np.testing.assert_allclose(actual.sum(axis=1), 1.0, atol=1e-14)
        assert np.all(actual >= 0.0)


def test_multilayer_deduplication_matches_find_duplicates():
    layer1 = UniformReferenceDirectionFactory(3, n_partitions=6).do()
    layer2 = UniformReferenceDirectionFactory(3, n_partitions=4).do()
    layer3 = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0 + 5e-17], [0.2, 0.3, 0.5]])
    combined = np.concatenate([layer1, layer2, layer3], axis=0)

    factory = MultiLayerReferenceDirectionFactory(layer1, layer2, layer3)
    actual = factory.do()
    expected = combined[~find_duplicates(combined, epsilon=1e-16)]

    np.testing.assert_array_equal(actual, expected)


def test_map_onto_unit_simplex_kraemer_precision_and_no_mutation():
    rng = np.random.default_rng(42)
    rnd = rng.random((200, 6))
    rnd_copy = rnd.copy()

    mapped = map_onto_unit_simplex(rnd, "kraemer")
    # Must not mutate caller input
    np.testing.assert_array_equal(rnd, rnd_copy)
    assert mapped.shape == (200, 6)
    assert np.all(mapped >= 0.0)
    np.testing.assert_allclose(mapped.sum(axis=1), 1.0, rtol=0.0, atol=1e-15)

    # Reference order-statistic spacings on [0, 1]
    buf = np.column_stack([np.zeros(200), rnd[:, :-1], np.ones(200)])
    buf.sort(axis=1)
    expected = np.diff(buf, axis=1)
    np.testing.assert_allclose(mapped, expected, rtol=0.0, atol=1e-15)

    # Edge cases: n_dim=1 and n_points=0
    assert map_onto_unit_simplex(np.empty((0, 3)), "kraemer").shape == (0, 3)
    one_d = map_onto_unit_simplex(rng.random((10, 1)), "kraemer")
    np.testing.assert_allclose(one_d, 1.0)


def test_select_points_with_maximum_distance_exact_match_and_edge_cases():
    rng = np.random.default_rng(7)
    X = rng.random((250, 5))

    # Default selected=None and random_state=None (regression for NoneType crash)
    sel_default = select_points_with_maximum_distance(X, 15, seed=123)
    sel_expected = _ref_select_points_with_maximum_distance(X, 15, random_state=np.random.default_rng(123))
    assert sel_default == sel_expected
    assert len(set(sel_default)) == 15

    # Explicit initial selected subset across multiple seeds
    # Regression: upstream `if idx != index_in_not_selected` dropped unrelated points and kept chosen points
    for seed in range(5):
        r = np.random.default_rng(seed + 10)
        pts = r.random((120, 4))
        init = [0, 5, 17]
        got = select_points_with_maximum_distance(pts, 60, selected=init)
        ref = _ref_select_points_with_maximum_distance(pts, 60, selected=init)
        assert got == ref
        assert len(set(got)) == 60

    # Already met selection
    assert select_points_with_maximum_distance(X, 3, selected=[1, 2, 3, 4]) == [1, 2, 3, 4]

    # n_select larger than n_points
    small = X[:6]
    assert len(select_points_with_maximum_distance(small, 20, selected=[0])) == 6

    # Extreme coordinate scale (no sqeuclidean overflow to inf)
    huge = X[:40] * 1e200
    sel_huge = select_points_with_maximum_distance(huge, 10, seed=1)
    assert len(sel_huge) == 10 and len(set(sel_huge)) == 10


def test_kmeans_equivalence_and_empty_cluster_safety():
    rng = np.random.default_rng(99)
    X = map_onto_unit_simplex(rng.random((500, 4)), "kraemer")
    init = X[:25].copy()

    # Exact equivalence when no clusters are empty
    c_fast = kmeans(X, init.copy(), n_max_iter=30, a_tol=1e-6, n_ignore=4)
    c_ref = _ref_kmeans(X, init.copy(), n_max_iter=30, a_tol=1e-6, n_ignore=4)
    np.testing.assert_allclose(c_fast, c_ref, rtol=1e-13, atol=1e-13)
    # First n_ignore centroids must remain fixed
    np.testing.assert_allclose(c_fast[:4], init[:4], rtol=1e-15, atol=1e-15)

    # Empty cluster regression: duplicate distant centroid must not turn into NaN
    centroids_with_empty = np.vstack([init[:5], np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])])
    res = kmeans(X, centroids_with_empty, n_max_iter=10, a_tol=1e-4, n_ignore=5)
    assert np.all(np.isfinite(res))
    assert np.all(res >= -1e-15)
    np.testing.assert_allclose(res.sum(axis=1), 1.0, atol=1e-14)

    # Zero iterations guard
    np.testing.assert_array_equal(kmeans(X, init.copy(), n_max_iter=0, a_tol=1e-4, n_ignore=0), init)


def test_vectorized_simplex_projection_matches_recursive():
    rng = np.random.default_rng(5)
    X = rng.normal(loc=0.1, scale=0.3, size=(40, 5))
    X[0] = np.array([-0.1, 0.2, 0.5, 0.6, 0.1])
    X[1] = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    expected = project_onto_unit_simplex_recursive(X.copy())
    actual = _project_onto_unit_simplex_rows(X.copy())
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)

    # All-non-positive row must remain valid on the unit simplex
    X_deg = np.array([[-5.0, -2.0, -1.0, -0.5]])
    proj = _project_onto_unit_simplex_rows(X_deg.copy())
    np.testing.assert_allclose(proj, np.full((1, 4), 0.25), atol=1e-15)


def test_reduction_factory_and_pinsga2_end_to_end():
    for n_dim, n_points in [(2, 10), (3, 50), (5, 120), (8, 100)]:
        ref = get_reference_directions("reduction", n_dim, n_points=n_points, seed=1)
        assert ref.shape == (n_points, n_dim)
        assert np.all(np.isfinite(ref))
        assert np.all(ref >= -1e-14)
        np.testing.assert_allclose(ref.sum(axis=1), 1.0, atol=1e-12)

    # Integration check with PINSGA2 (uses select_points_with_maximum_distance)
    class _SimpleDM(AutomatedDM):
        def makeDecision(self, pts):
            return pts[:, 0].argsort()

        def makePairwiseDecision(self, pts):
            return self.get_pairwise_ranks_func(pts, np.ones(pts.shape[1]))

    res = minimize(
        get_problem("dtlz2", n_var=7, n_obj=3),
        PINSGA2(pop_size=20, tau=3, ranking_type="absolute", automated_dm=_SimpleDM()),
        ("n_gen", 6),
        seed=1,
        verbose=False,
    )
    assert res.F is not None and np.all(np.isfinite(res.F))
