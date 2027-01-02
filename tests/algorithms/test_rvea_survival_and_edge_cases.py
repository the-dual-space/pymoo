"""Tests for RVEA APD survival, reference-direction utilities, and edge cases."""

import numpy as np
import pytest

from pymoo.algorithms.moo.rvea import APDSurvival, RVEA, calc_gamma, calc_V
from pymoo.core.population import Population
from pymoo.optimize import minimize
from pymoo.problems.many import DTLZ2
from pymoo.util.ref_dirs import get_reference_directions


def _reference_apd_survival(ref_dirs, F, n_gen, n_max_gen, alpha=2.0):
    """Direct reference implementation of the pre-optimization APDSurvival._do."""
    ideal = F.min(axis=0)
    F_trans = F - ideal
    dist = np.linalg.norm(F_trans, axis=1)
    dist[dist < 1e-64] = 1e-64
    F_prime = F_trans / dist[:, None]

    V = calc_V(ref_dirs)
    gamma = calc_gamma(V)
    acute_angle = np.arccos(np.clip(F_prime @ V.T, -1.0, 1.0))
    niches = acute_angle.argmin(axis=1)

    n_dirs = len(V)
    niches_to_ind = [[] for _ in range(n_dirs)]
    for k, i in enumerate(niches):
        niches_to_ind[i].append(int(k))

    survivors = []
    theta_all = np.empty(len(F), dtype=float)
    apd_all = np.empty(len(F), dtype=float)
    opt_all = np.zeros(len(F), dtype=bool)

    M = F.shape[1] if F.shape[1] > 2.0 else 1.0
    for k in range(n_dirs):
        assigned = niches_to_ind[k]
        if assigned:
            theta = acute_angle[assigned, k]
            penalty = M * ((n_gen / n_max_gen) ** alpha) * (theta / gamma[k])
            apd = dist[assigned] * (1.0 + penalty)
            surv = assigned[int(apd.argmin())]
            theta_all[assigned] = theta
            apd_all[assigned] = apd
            opt_all[surv] = True
            survivors.append(surv)

    return survivors, theta_all, apd_all, niches, opt_all, niches_to_ind, F[survivors].max(axis=0)


@pytest.mark.parametrize("seed", [1, 7, 42])
def test_apd_survival_exact_equivalence_with_reference(seed):
    rng = np.random.default_rng(seed)
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=8)
    problem = DTLZ2(n_obj=3)
    F = rng.dirichlet(np.ones(3), size=len(ref_dirs) * 3)

    exp_surv, exp_theta, exp_apd, exp_niches, exp_opt, exp_map, exp_nadir = _reference_apd_survival(
        ref_dirs, F, n_gen=17, n_max_gen=50, alpha=2.0
    )

    pop = Population.new(F=F.copy())
    surv = APDSurvival(ref_dirs, alpha=2.0)
    ret = surv._do(problem, pop, n_survive=len(ref_dirs), n_gen=17, n_max_gen=50)

    np.testing.assert_array_equal(ret.get("F"), F[exp_surv])
    np.testing.assert_allclose(pop.get("theta"), exp_theta, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(pop.get("apd"), exp_apd, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(pop.get("niche"), exp_niches)
    np.testing.assert_array_equal(pop.get("opt"), exp_opt)
    assert surv.niches == exp_map
    np.testing.assert_array_equal(surv.nadir, exp_nadir)


def test_calc_v_and_calc_gamma_edge_cases():
    # Zero reference direction produces finite vector without NaN
    v_zero = calc_V(np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]]))
    assert np.all(np.isfinite(v_zero))
    np.testing.assert_allclose(v_zero[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(v_zero[1], [0.6, 0.8, 0.0])

    # Empty and single reference direction
    v_empty = calc_V(np.empty((0, 3)))
    assert v_empty.shape == (0, 3)
    assert calc_gamma(v_empty).shape == (0,)

    gamma_single = calc_gamma(np.array([[1.0, 0.0, 0.0]]))
    assert gamma_single.shape == (1,)
    assert np.isfinite(gamma_single[0]) and gamma_single[0] > 0.0

    # Duplicate directions stay finite and >= 1e-64
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=6)
    v_dup = calc_V(np.vstack([ref_dirs, ref_dirs[:3]]))
    gamma_dup = calc_gamma(v_dup)
    assert np.all(np.isfinite(gamma_dup))
    assert np.all(gamma_dup >= 1e-64)

    # Matches exact sort reference on non-trivial unit vectors
    g_part = calc_gamma(calc_V(ref_dirs))
    V = calc_V(ref_dirs)
    g_sort = np.maximum(np.arccos(np.clip((-np.sort(-1 * (V @ V.T)))[:, 1], -1.0, 1.0)), 1e-64)
    np.testing.assert_array_equal(g_part, g_sort)


def test_apd_survival_empty_pop_single_ref_zero_gen_and_list_ref_dirs():
    problem = DTLZ2(n_obj=3)

    # Empty populations (both unsized Population(0) and 0-row Population.new)
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=4)
    surv = APDSurvival(ref_dirs)
    for empty_pop in (Population(0), Population.new(F=np.empty((0, 3)))):
        ret_empty = surv._do(problem, empty_pop, n_survive=len(ref_dirs), n_gen=1, n_max_gen=10)
        assert len(ret_empty) == 0
        assert surv.nadir is None
        assert surv.niches == [[] for _ in range(len(ref_dirs))]

    # Single reference direction passed as Python list
    surv_one = APDSurvival([[1.0, 1.0, 1.0]])
    rng = np.random.default_rng(5)
    F = rng.random((10, 3))
    pop = Population.new(F=F)
    ret_one = surv_one._do(problem, pop, n_survive=1, n_gen=5, n_max_gen=10)
    assert len(ret_one) == 1
    assert np.all(np.isfinite(ret_one.get("apd")))
    assert np.all(np.isfinite(ret_one.get("theta")))

    # Zero max generations and n_survive == 0 do not crash or produce NaN
    surv_zero = APDSurvival(ref_dirs)
    pop2 = Population.new(F=rng.random((20, 3)))
    ret_z = surv_zero._do(problem, pop2, n_survive=len(ref_dirs), n_gen=0, n_max_gen=0)
    assert len(ret_z) > 0
    assert np.all(np.isfinite(ret_z.get("apd")))

    ret_none = surv_zero._do(problem, Population.new(F=rng.random((20, 3))), n_survive=0, n_gen=1, n_max_gen=10)
    assert len(ret_none) == 0


def test_rvea_adapt_freq_zero_and_small_n_eval():
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=6)
    problem = DTLZ2(n_obj=3)

    # adapt_freq == 0 disables adaptation cleanly without divide-by-zero warnings
    res_no_adapt = minimize(problem, RVEA(ref_dirs, adapt_freq=0.0), ("n_gen", 10), seed=1, verbose=False)
    assert res_no_adapt.F is not None
    assert len(res_no_adapt.F) > 0
    assert np.all(np.isfinite(res_no_adapt.F))

    # n_eval < pop_size and n_eval == pop_size terminate cleanly without AssertionError or warnings
    for n_eval in (5, len(ref_dirs), len(ref_dirs) + 10):
        res = minimize(problem, RVEA(ref_dirs), ("n_eval", n_eval), seed=1, verbose=False)
        assert res.F is not None
        assert len(res.F) > 0
        assert np.all(np.isfinite(res.F))


def test_rvea_constant_objective_and_adapt():
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=6)
    surv = APDSurvival(ref_dirs)
    surv.ideal = np.array([0.0, 0.0, 0.25])
    surv.nadir = np.array([1.0, 1.0, 0.25])
    surv.adapt()
    assert np.all(np.isfinite(surv.V))
    assert np.all(np.isfinite(surv.gamma))
    np.testing.assert_allclose(np.linalg.norm(surv.V, axis=1), 1.0)
