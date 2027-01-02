"""Tests for Riesz s-Energy potential energy, analytical gradient, and factory fixes."""

import numpy as np
import pytest
from autograd import value_and_grad

from pymoo.util.ref_dirs import get_reference_directions
from pymoo.util.ref_dirs.energy import (
    RieszEnergyReferenceDirectionFactory,
    _project_onto_unit_simplex,
    calc_potential_energy,
    calc_potential_energy_with_grad,
)
from pymoo.util.ref_dirs.misc import project_onto_unit_simplex_recursive


def _reference_energy_and_grad(x, d, return_mutual_dist=False):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n <= 1:
        ret = [-np.inf, np.zeros_like(x)]
        if return_mutual_dist:
            ret.append(np.empty(0, dtype=np.float64))
        return tuple(ret)
    diff = x[:, None] - x[None, :]
    dist = np.sqrt((diff**2).sum(axis=2))
    np.fill_diagonal(dist, np.inf)
    eps = 10.0 ** (-320.0 / (d + 2.0))
    dist[dist < eps] = eps
    mutual_dist = dist[np.triu_indices(n, 1)]
    energy = (1.0 / mutual_dist**d).sum()
    log_energy = -np.log(len(mutual_dist)) + np.log(energy)
    grad = np.sum((-d * diff) / (dist ** (d + 2))[..., None], axis=1) / energy
    if return_mutual_dist:
        return log_energy, grad, mutual_dist
    return log_energy, grad


@pytest.mark.parametrize("d", [4, 6, 8, 10, 5, 7, 3.5])
@pytest.mark.parametrize("n,m", [(2, 3), (17, 3), (64, 5), (135, 4)])
def test_calc_potential_energy_with_grad_matches_reference_and_autograd(n, m, d):
    rng = np.random.default_rng(1000 + n * 13 + m)
    X = rng.dirichlet(np.ones(m), size=n)

    e_ref, g_ref, md_ref = _reference_energy_and_grad(X, d, return_mutual_dist=True)
    e_new, g_new, md_new = calc_potential_energy_with_grad(X, d, return_mutual_dist=True)
    e_only = calc_potential_energy(X, d)

    np.testing.assert_allclose(e_new, e_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e_only, e_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_new, g_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(np.sort(md_new), np.sort(md_ref), rtol=1e-13, atol=1e-13)

    # Verify against autograd on small/medium sizes (including non-divisible tile boundary n=135)
    if n <= 135 and float(d).is_integer():
        e_ag, g_ag = value_and_grad(calc_potential_energy)(X, float(d))
        np.testing.assert_allclose(e_new, e_ag, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g_new, g_ag, rtol=1e-11, atol=1e-11)


def test_coincident_points_clamped_to_eps():
    X = np.array([[0.5, 0.5], [0.5, 0.5], [0.2, 0.8]])
    for d in [4, 5, 3.5]:
        e_ref, g_ref = _reference_energy_and_grad(X, d)
        e_new, g_new = calc_potential_energy_with_grad(X, d)
        np.testing.assert_allclose(e_new, e_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g_new, g_ref, rtol=1e-12, atol=1e-12)
        assert np.all(np.isfinite(g_new))


def test_single_point_edge_case():
    X = np.array([[0.5, 0.5]])
    e, g, md = calc_potential_energy_with_grad(X, 4, return_mutual_dist=True)
    assert e == -np.inf
    np.testing.assert_array_equal(g, np.zeros_like(X))
    assert len(md) == 0
    assert calc_potential_energy(X, 4) == -np.inf


def test_step_with_freeze_none_and_all_frozen_with_fixed_points():
    from pymoo.util.ref_dirs.optimizer import Adam

    rng = np.random.default_rng(11)
    X = rng.dirichlet(np.ones(3), size=15)
    factory = RieszEnergyReferenceDirectionFactory(3, 15, n_max_iter=5)

    # Regression: _step(..., freeze=None) previously raised TypeError on np.logical_not(None)
    X_next, obj = factory._step(Adam(alpha=0.005), X.copy(), freeze=None)
    assert X_next.shape == X.shape
    assert np.isfinite(obj)
    np.testing.assert_allclose(X_next.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(X_next >= -1e-15)

    # Regression: _solve with all points frozen and extra frozen F must return len(X), not len(X) + len(F)
    X_edge = np.eye(3)  # all points on edges -> all frozen when freeze_edges=True
    F_extra = np.array([[0.5, 0.5, 0.0]])
    out = factory._solve(X_edge, F=F_extra, freeze_edges=True)
    assert out.shape == (3, 3)


def test_energy_factory_end_to_end_and_verify_gradient():
    ref_dirs = get_reference_directions("energy", 3, n_points=60, n_max_iter=20, verify_gradient=True, seed=1)
    assert ref_dirs.shape == (60, 3)
    np.testing.assert_allclose(ref_dirs.sum(axis=1), 1.0, atol=1e-10)
    assert np.all(ref_dirs >= -1e-12)

    # Also verify odd d works end-to-end
    X0 = np.random.default_rng(2).dirichlet(np.ones(4), size=30)
    ref_odd = RieszEnergyReferenceDirectionFactory(4, 30, d=5, n_max_iter=10, X=X0).do()
    assert ref_odd.shape == (30, 4)
    np.testing.assert_allclose(ref_odd.sum(axis=1), 1.0, atol=1e-10)


def test_vectorized_simplex_projection_matches_recursive():
    rng = np.random.default_rng(21)
    # Generate perturbed points with sum == 1 (including negative overshoots)
    X = rng.normal(0.3, 0.5, size=(200, 5))
    X += (1.0 - X.sum(axis=1, keepdims=True)) / 5.0
    X[0] = np.array([-10.0, 0.01, 0.01, 0.01, 0.97])
    X[1] = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    X_vec = _project_onto_unit_simplex(X.copy())
    X_rec = project_onto_unit_simplex_recursive(X.copy())
    np.testing.assert_allclose(X_vec, X_rec, rtol=1e-12, atol=1e-12)
    assert np.all(X_vec >= -1e-15)
    np.testing.assert_allclose(X_vec.sum(axis=1), 1.0, atol=1e-12)

    # All-negative row must not raise ZeroDivisionError / IndexError
    X_neg = np.array([[-1.0, -2.0, -3.0]])
    X_neg_proj = _project_onto_unit_simplex(X_neg.copy())
    assert np.all(np.isfinite(X_neg_proj))
