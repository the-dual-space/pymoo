import numpy as np
import pytest

from pymoo.util.normalization import ZeroToOneNormalization, denormalize, normalize

n_var = 10


@pytest.fixture
def matrix_input():
    xl, xu = np.full(n_var, -5.0), np.full(n_var, 5.0)
    X = np.random.random((200, n_var)) * (xu - xl) + xl
    return X, xl, xu


@pytest.fixture
def vector_input():
    xl, xu = np.full(n_var, -5.0), np.full(n_var, 5.0)
    X = np.random.random(n_var) * (xu - xl) + xl
    return X, xl, xu


def test_zero_to_one(matrix_input):
    X, xl, xu = matrix_input

    norm = ZeroToOneNormalization(xl, xu)
    N = norm.forward(X)
    _X = norm.backward(N)
    np.testing.assert_allclose(X, _X)

    # now let us do just backward
    norm = ZeroToOneNormalization(xl, xu)
    _X = norm.backward(N)
    np.testing.assert_allclose(X, _X)


def test_zero_to_one_xl_and_xu_equal(matrix_input):
    X, xl, xu = matrix_input
    xl[0] = 15.0
    xu[0] = 15.0

    X[:, 0] = 15.0

    norm = ZeroToOneNormalization(xl, xu)
    N = norm.forward(X)
    np.testing.assert_allclose(N[:, 0], 0.0, atol=1e-12)

    _X = norm.backward(N)
    np.testing.assert_allclose(X, _X)


def test_zero_to_one_xl_has_nan(matrix_input):
    X, xl, xu = matrix_input

    xl[0] = np.nan
    xu[0] = np.nan

    norm = ZeroToOneNormalization(xl, xu)
    N = norm.forward(X)
    # NaN bounds leave the dimension untouched — assert exact passthrough.
    np.testing.assert_array_equal(N[:, 0], X[:, 0])

    _X = norm.backward(N)
    np.testing.assert_allclose(X, _X)


def test_zero_to_one_only_one_dim(vector_input):
    X, xl, xu = vector_input

    norm = ZeroToOneNormalization(xl, xu)
    N = norm.forward(X)
    _X = norm.backward(N)
    np.testing.assert_allclose(X, _X)


def test_zero_to_one_xl_and_xu_are_none(vector_input):
    X, xl, xu = vector_input

    norm = ZeroToOneNormalization(None, None)
    N = norm.forward(X)
    _X = norm.backward(N)
    np.testing.assert_allclose(X, _X)


def test_none_as_input(vector_input):
    X, xl, xu = vector_input
    norm = ZeroToOneNormalization(xl, xu)
    N = norm.forward(None)
    assert N is None


def test_only_xl(vector_input):
    X, xl, _ = vector_input
    norm = ZeroToOneNormalization(xl, None)

    N = norm.forward(xl)
    np.testing.assert_allclose(N, 0.0, atol=1e-12)

    np.testing.assert_allclose(X, norm.backward(norm.forward(X)))


def test_only_xu(vector_input):
    X, _, xu = vector_input
    norm = ZeroToOneNormalization(None, xu)

    N = norm.forward(xu)
    np.testing.assert_allclose(N, 1.0)

    np.testing.assert_allclose(X, norm.backward(norm.forward(X)))


def test_zero_to_one_with_integer_input():
    xl, xu = np.array([0, 0]), np.array([10, 10])
    X = np.array([[5, 7]])
    X_orig = X.copy()

    norm = ZeroToOneNormalization(xl, xu)
    fwd = norm.forward(X)
    assert fwd.dtype.kind == "f"
    np.testing.assert_allclose(fwd, [[0.5, 0.7]])
    np.testing.assert_array_equal(X, X_orig)

    N_int = np.array([[1, 0]])
    bwd = norm.backward(N_int)
    assert bwd.dtype.kind == "f"
    np.testing.assert_allclose(bwd, [[10.0, 0.0]])

    # Also test xl-only and xu-only branches with integer input.
    norm_xl = ZeroToOneNormalization(xl=np.array([0, 0]), xu=np.array([np.nan, np.nan]))
    assert norm_xl.forward(X).dtype.kind == "f"
    np.testing.assert_allclose(norm_xl.forward(X), [[5.0, 7.0]])
    norm_xu = ZeroToOneNormalization(xl=np.array([np.nan, np.nan]), xu=np.array([10, 10]))
    assert norm_xu.forward(X).dtype.kind == "f"
    np.testing.assert_allclose(norm_xu.forward(X), [[-4.0, -2.0]])

    # Keep module-level helpers covered too.
    np.testing.assert_allclose(normalize(X, xl=xl, xu=xu), [[0.5, 0.7]])
    bounds_l, bounds_u = np.array([0.5, 0.5]), np.array([3.0, 3.0])
    np.testing.assert_allclose(denormalize(N_int, bounds_l, bounds_u), [[3.0, 0.5]])
