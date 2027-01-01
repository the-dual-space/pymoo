import numpy as np
from scipy.spatial.distance import pdist, squareform

from pymoo.operators.survival.rank_and_crowding.metrics import calc_2nn_fast, calc_mnn_fast


def _reference_mnn(F, n_neighbors):
    norm = np.max(F, axis=0) - np.min(F, axis=0)
    norm[norm == 0] = 1.0
    Fn = (F - F.min(axis=0)) / norm

    D = squareform(pdist(Fn, metric="sqeuclidean"))
    M = min(n_neighbors, F.shape[0] - 1)
    _D = np.partition(D, range(1, M + 1), axis=1)[:, 1 : M + 1]
    d = np.prod(_D, axis=1)

    extremes = np.concatenate((np.argmin(Fn, axis=0), np.argmax(Fn, axis=0)))
    d[extremes] = np.inf
    return d


def test_calc_2nn_fast_matches_reference_for_more_than_two_objectives():
    rng = np.random.default_rng(0)
    F = rng.random((10, 4))

    got = calc_2nn_fast(F)
    expected = _reference_mnn(F, 2)

    np.testing.assert_allclose(got, expected)
    assert not np.allclose(got, calc_mnn_fast(F))


def test_calc_2nn_fast_small_population_does_not_raise():
    # Three points with four objectives: n_points <= n_obj used to make
    # np.partition raise because the neighbour count was taken from n_obj.
    F = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0, 2.0],
        ]
    )

    got = calc_2nn_fast(F)
    expected = _reference_mnn(F, 2)

    np.testing.assert_allclose(got, expected)
    assert np.isinf(got[0])
    assert np.isfinite(got[1])
    assert np.isinf(got[2])


def test_calc_2nn_fast_fewer_points_than_neighbors_does_not_raise():
    F = np.array([[0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0]])

    got = calc_2nn_fast(F)

    np.testing.assert_allclose(got, _reference_mnn(F, 2))


def test_calc_mnn_fast_still_uses_number_of_objectives():
    rng = np.random.default_rng(1)
    F = rng.random((12, 5))

    got = calc_mnn_fast(F)
    expected = _reference_mnn(F, F.shape[1])

    np.testing.assert_allclose(got, expected)
    assert not np.allclose(got, calc_2nn_fast(F))
