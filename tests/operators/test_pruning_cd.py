"""Tests for the compiled pruning with crowding distance (#876)."""

import numpy as np
import pytest

from pymoo.functions import is_compiled, load_function

pytestmark = pytest.mark.skipif(not is_compiled(), reason="needs the compiled extensions")


def _both(F, n_remove=0):
    python = load_function("calc_pcd", _type="python")(F.copy(), n_remove)
    cython = load_function("calc_pcd", _type="cython")(F.copy(), n_remove)
    # the compiled version divides the sum by the number of objectives
    return np.asarray(python), np.asarray(cython) * F.shape[1]


def test_tied_maximum_is_a_boundary_point():
    F = np.array([[0.0, 1.0, 0.5], [1.0, 0.0, 0.4], [0.5, 0.6, 1.0], [0.4, 0.5, 0.0], [1.0, 0.3, 0.45]])
    python, cython = _both(F)
    np.testing.assert_allclose(cython, python)


@pytest.mark.parametrize("n_points, n_obj", [(40, 3), (40, 10), (100, 3), (12, 10)])
def test_matches_python_while_removing_points(n_points, n_obj):
    rng = np.random.default_rng(1)
    for _ in range(20):
        F = rng.random((n_points, n_obj))
        for n_remove in (0, n_points // 2, n_points):
            python, cython = _both(F, n_remove)
            # which of several boundary points is dropped first differs, so only compare without that case
            if np.isfinite(python).any():
                np.testing.assert_allclose(cython, python)
