import numpy as np

from pymoo.indicators.spacing import SpacingIndicator


def test_spacing_single_point():
    # A single point has no nearest neighbour; like the empty set
    # (default_if_empty) and a two-point set, its spacing is zero.
    assert SpacingIndicator().do(np.array([[0.0, 1.0]])) == 0.0


def test_spacing_empty():
    assert SpacingIndicator().do(np.empty((0, 2))) == 0.0


def test_spacing_two_points():
    assert SpacingIndicator().do(np.array([[0.0, 1.0], [1.0, 0.0]])) == 0.0


def test_spacing_uneven_points():
    F = np.array([[0.0, 3.0], [2.0, 1.0], [3.0, 0.0]])
    # Nearest-neighbour (cityblock) distances are 4, 2 and 2.
    d = np.array([4.0, 2.0, 2.0])
    expected = np.sqrt(np.sum((d - d.mean()) ** 2) / len(d))
    assert SpacingIndicator().do(F) == expected
