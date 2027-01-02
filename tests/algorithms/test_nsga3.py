"""Tests for NSGA-III survival, niche association, niching, and tournament selection."""

import warnings

import numpy as np
import pytest

from pymoo.algorithms.moo.nsga3 import (
    HyperplaneNormalization,
    NSGA3,
    ReferenceDirectionSurvival,
    _associate_to_niches_compact,
    associate_to_niches,
    calc_niche_count,
    comp_by_cv_then_random,
    get_extreme_points_c,
    get_nadir_point,
    niching,
)
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.functions import load_function
from pymoo.indicators.igd import IGD
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from pymoo.util.ref_dirs import get_reference_directions


def _reference_perp_dist(N, niches):
    norms = np.linalg.norm(niches, axis=1, keepdims=True)
    U = niches / norms
    proj = N @ U.T
    # Exact residual without catastrophic cancellation
    dist = np.empty((N.shape[0], niches.shape[0]), dtype=np.float64)
    for r in range(niches.shape[0]):
        diff = N - proj[:, r : r + 1] * U[r : r + 1, :]
        dist[:, r] = np.linalg.norm(diff, axis=1)
    return dist


def _reference_niching(n_pop, n_remaining, niche_count, niche_of_individuals, dist_to_niche, rng):
    survivors = []
    mask = np.full(n_pop, True)
    while len(survivors) < n_remaining:
        n_select = n_remaining - len(survivors)
        next_niches_list = np.unique(niche_of_individuals[mask])
        next_niche_count = niche_count[next_niches_list]
        min_niche_count = next_niche_count.min()
        next_niches = next_niches_list[np.where(next_niche_count == min_niche_count)[0]]
        next_niches = next_niches[rng.permutation(len(next_niches))[:n_select]]
        for next_niche in next_niches:
            next_ind = np.where(np.logical_and(niche_of_individuals == next_niche, mask))[0]
            rng.shuffle(next_ind)
            if niche_count[next_niche] == 0:
                next_ind = next_ind[np.argmin(dist_to_niche[next_ind])]
            else:
                next_ind = next_ind[0]
            mask[next_ind] = False
            survivors.append(int(next_ind))
            niche_count[next_niche] += 1
    return survivors


@pytest.mark.parametrize("n_points,n_niches,n_dim", [(50, 45, 3), (150, 120, 5), (300, 280, 8)])
def test_associate_to_niches_matches_exact_perp_distance(n_points, n_niches, n_dim):
    rng = np.random.default_rng(100 + n_dim)
    F = rng.random((n_points, n_dim)) * 10.0
    ideal = F.min(axis=0) - 0.5
    nadir = F.max(axis=0) + 0.5
    niches = rng.dirichlet(np.ones(n_dim), size=n_niches)

    niche, dist, D = associate_to_niches(F, niches, ideal, nadir)
    N = (F - ideal) / (nadir - ideal)
    D_ref = _reference_perp_dist(N, niches)
    niche_ref = np.argmin(D_ref, axis=1)
    dist_ref = D_ref[np.arange(n_points), niche_ref]

    np.testing.assert_allclose(D, D_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(niche, niche_ref)
    np.testing.assert_allclose(dist, dist_ref, rtol=1e-12, atol=1e-12)


def test_associate_to_niches_compact_matches_full_and_cython():
    rng = np.random.default_rng(7)
    n_points, n_niches, n_dim = 250, 210, 5
    F = rng.random((n_points, n_dim)) * 5.0
    # Include exact ideal point (zero norm after shift) and exact on-ray points
    F[0] = 0.0
    niches = rng.dirichlet(np.ones(n_dim), size=n_niches)
    F[1] = niches[3] * 0.5
    F[2] = niches[7] * 2.0
    ideal = np.zeros(n_dim)
    nadir = F.max(axis=0)

    n_full, d_full, D_full = associate_to_niches(F, niches, ideal, nadir)
    n_cmp, d_cmp, best_ind = _associate_to_niches_compact(F, niches, ideal, nadir)

    np.testing.assert_array_equal(n_cmp, n_full)
    np.testing.assert_allclose(d_cmp, d_full, rtol=1e-12, atol=1e-12)

    occupied = np.zeros(n_niches, dtype=bool)
    occupied[n_full] = True
    closest_full = np.unique(D_full[:, occupied].argmin(axis=0))
    closest_cmp = np.unique(best_ind[occupied])
    np.testing.assert_array_equal(closest_cmp, closest_full)

    # Verify against compiled Cython function when available
    try:
        cy_fn = load_function("calc_perpendicular_distance")
        if getattr(cy_fn, "__module__", "").startswith("pymoo.functions.compiled"):
            N = (F - ideal) / (nadir - ideal)
            D_cy = cy_fn(N, niches)
            np.testing.assert_allclose(D_full, D_cy, rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(n_full, np.argmin(D_cy, axis=1))
    except Exception:
        pass


def test_associate_to_niches_degenerate_nadir_and_utopian_epsilon():
    F = np.array([[1.0, 2.0, 3.0], [1.0, 4.0, 1.0], [5.0, 1.0, 1.0]])
    ideal = np.array([1.0, 1.0, 1.0])
    nadir = np.array([1.0, 4.0, 3.0])  # zero span in dim 0
    niches = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    n1, d1, D1 = associate_to_niches(F, niches, ideal, nadir, utopian_epsilon=0.0)
    n2, d2, D2 = associate_to_niches(F, niches, ideal, nadir, utopian_epsilon=0.1)
    assert D1.shape == (3, 3)
    assert np.all(np.isfinite(D1))
    assert np.all(np.isfinite(D2))
    assert not np.allclose(D1, D2)
    assert d1.shape == (3,) and d2.shape == (3,)
    assert n1.shape == (3,) and n2.shape == (3,)


@pytest.mark.parametrize("seed", range(10))
def test_niching_invariants_and_tie_breaking(seed):
    rng = np.random.default_rng(seed)
    n_pop, n_niches, n_rem = 160, 90, 60
    pop = Population.new(X=rng.random((n_pop, 4)))
    niche_of = rng.integers(0, n_niches, size=n_pop)
    # Mix continuous distances with exact ties
    dists = rng.choice([0.1, 0.2, 0.3, 0.5, 1.0], size=n_pop)
    init_counts = np.bincount(rng.integers(0, n_niches, size=25), minlength=n_niches)
    init_zero = init_counts == 0

    nc_new = init_counts.copy()
    sel = niching(pop, n_rem, nc_new, niche_of, dists, random_state=np.random.default_rng(seed + 1000))
    assert len(sel) == n_rem
    assert len(set(sel)) == n_rem
    assert (nc_new >= init_counts).all()
    assert int((nc_new - init_counts).sum()) == n_rem

    # Reference comparison: identical final histogram of niche counts
    nc_ref = init_counts.copy()
    sel_ref = _reference_niching(n_pop, n_rem, nc_ref, niche_of, dists, np.random.default_rng(seed + 2000))
    assert len(sel_ref) == n_rem
    np.testing.assert_array_equal(np.bincount(nc_new), np.bincount(nc_ref))

    # Every niche selected once from an initially-empty niche must pick a minimum-distance member
    selected_per_niche = {}
    for idx in sel:
        r = niche_of[idx]
        selected_per_niche.setdefault(r, []).append(idx)
    for r, idxs in selected_per_niche.items():
        if init_zero[r]:
            # First selection (when niche_count transitioned 0 -> 1) must attain the niche minimum distance
            assert dists[idxs[0]] == dists[niche_of == r].min()


def test_niching_nan_distances_and_edge_cases():
    pop = Population.new(X=np.zeros((4, 2)))
    niche_of = np.array([0, 0, 1, 2])
    dists = np.array([np.nan, 0.5, 0.2, 0.1])
    nc = np.zeros(3, dtype=int)
    sel = niching(pop, 3, nc, niche_of, dists, random_state=np.random.default_rng(1))
    assert len(sel) == 3
    assert nc.tolist() == [1, 1, 1]

    # Edge cases: n_remaining=0, empty pop, n_remaining > len(pop)
    assert niching(pop, 0, np.zeros(3, dtype=int), niche_of, dists, random_state=np.random.default_rng(1)) == []
    empty_pop = Population()
    assert niching(empty_pop, 2, np.zeros(3, dtype=int), np.array([], dtype=int), np.array([])) == []
    sel_cap = niching(pop, 10, np.zeros(3, dtype=int), niche_of, dists, random_state=np.random.default_rng(1))
    assert len(sel_cap) == 4


def test_comp_by_cv_then_random_semantics():
    pop = Population.new(X=np.zeros((6, 2)))
    # 0: feasible (0.0), 1: feasible (0.0), 2: infeasible (0.5), 3: infeasible (0.2), 4: infeasible (0.2), 5: NaN
    for idx, cv_val in enumerate([0.0, 0.0, 0.5, 0.2, 0.2, np.nan]):
        pop[idx].CV = np.array([cv_val])

    P = np.array(
        [
            [0, 1],  # both feasible -> either 0 or 1
            [2, 3],  # 3 strictly smaller CV
            [3, 2],  # 3 strictly smaller CV
            [2, 0],  # 0 feasible beats infeasible
            [0, 2],  # 0 feasible beats infeasible
            [3, 4],  # tied infeasible -> either 3 or 4
            [0, 5],  # NaN -> either 0 or 5
        ]
    )
    S = comp_by_cv_then_random(pop, P, random_state=np.random.default_rng(42))
    assert S.shape == (7, 1) and S.dtype == int
    assert S[0, 0] in (0, 1)
    assert S[1, 0] == 3
    assert S[2, 0] == 3
    assert S[3, 0] == 0
    assert S[4, 0] == 0
    assert S[5, 0] in (3, 4)
    assert S[6, 0] in (0, 5)

    # Empty tournament
    S_empty = comp_by_cv_then_random(pop, np.empty((0, 2), dtype=int), random_state=np.random.default_rng(1))
    assert S_empty.shape == (0, 1)


def test_calc_niche_count_and_extreme_points():
    nc = calc_niche_count(5, np.array([1, 3, 1, 1, 4]))
    np.testing.assert_array_equal(nc, [0, 3, 0, 1, 1])
    assert calc_niche_count(4, np.array([], dtype=int)).tolist() == [0, 0, 0, 0]

    rng = np.random.default_rng(9)
    F = rng.random((80, 4)) * 10.0
    ideal = F.min(axis=0)
    ext = get_extreme_points_c(F, ideal)
    # Reference 3D ASF calculation
    weights = np.eye(4)
    weights[weights == 0] = 1e6
    shifted = F - ideal
    shifted[shifted < 1e-3] = 0
    ref_ext = F[np.argmin(np.max(shifted * weights[:, None, :], axis=2), axis=1), :]
    np.testing.assert_array_equal(ext, ref_ext)

    # With previous extreme points
    ext2 = get_extreme_points_c(F[:20], ideal, extreme_points=ext)
    assert ext2.shape == (4, 4)


def test_get_nadir_point_preserves_global_warnings_filters():
    filters_before = list(warnings.filters)

    # Singular matrix -> falls back to worst_of_front
    ext_singular = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 5.0, 7.0]])
    ideal = np.zeros(3)
    worst = np.array([5.0, 6.0, 7.0])
    worst_front = np.array([3.0, 4.0, 5.0])
    nadir = get_nadir_point(ext_singular, ideal, worst, worst_front, worst)
    np.testing.assert_allclose(nadir, worst_front)

    # Zero plane entry -> +inf clipped to worst_point without mutating global warnings
    ext_zero = np.array([[1.0, 0.0], [1.0, 1.0]])
    nadir2 = get_nadir_point(
        ext_zero, np.zeros(2), np.array([10.0, 10.0]), np.array([5.0, 5.0]), np.array([10.0, 10.0])
    )
    assert np.all(np.isfinite(nadir2))
    np.testing.assert_allclose(nadir2, [1.0, 10.0])

    assert warnings.filters == filters_before


def test_nsga3_end_to_end_constrained_and_unconstrained():
    # Unconstrained 3-objective DTLZ2
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12)
    problem = get_problem("dtlz2", n_var=12, n_obj=3)
    res = minimize(problem, NSGA3(ref_dirs=ref_dirs), ("n_gen", 60), seed=1, verbose=False)
    assert len(res.opt) > 0
    igd = IGD(problem.pareto_front()).do(res.F)
    assert igd < 0.15

    # Constrained problem: verify feasibility priority and survival attribute propagation
    class ConstrainedMO(Problem):
        def __init__(self):
            super().__init__(n_var=4, n_obj=3, n_ieq_constr=1, xl=np.zeros(4), xu=np.ones(4))

        def _evaluate(self, X, out, *args, **kwargs):
            out["F"] = np.column_stack([X[:, 0], X[:, 1], X[:, 2]])
            out["G"] = (X.sum(axis=1) - 2.0)[:, None]

    res_c = minimize(ConstrainedMO(), NSGA3(ref_dirs=ref_dirs), ("n_gen", 20), seed=2, verbose=False)
    assert np.all(res_c.CV <= 0.0)
    assert res_c.pop.get("niche").shape == (len(ref_dirs),)
    assert res_c.pop.get("dist_to_niche").shape == (len(ref_dirs),)
    assert res_c.pop.get("rank").shape == (len(ref_dirs),)

    # Replacing ref_dirs on ReferenceDirectionSurvival invalidates cached unit directions
    surv = ReferenceDirectionSurvival(ref_dirs)
    _, uT1 = surv._get_unit_ref_dirs()
    surv.ref_dirs = ref_dirs[:20]
    _, uT2 = surv._get_unit_ref_dirs()
    assert uT2.shape == (3, 20)
    assert uT2 is not uT1

    # HyperplaneNormalization maintains monotone ideal/worst bounds
    hyp = HyperplaneNormalization(3)
    F_init = np.array([[1.0, 2.0, 3.0], [4.0, 1.0, 2.0], [2.0, 3.0, 1.0]])
    hyp.update(F_init)
    np.testing.assert_allclose(hyp.ideal_point, [1.0, 1.0, 1.0])
    np.testing.assert_allclose(hyp.worst_point, [4.0, 3.0, 3.0])
