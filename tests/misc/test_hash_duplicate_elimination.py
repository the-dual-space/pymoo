import numpy as np

from pymoo.core.duplicate import HashDuplicateElimination
from pymoo.core.individual import Individual
from pymoo.core.population import Population

X = np.array([[1, 2], [1, 3], [1, 2], [4, 2]])


class IndividualWithID(Individual):
    def __hash__(self):
        return hash(tuple(self.X))


def test_custom_func():
    pop = Population.new(X=X)

    off = HashDuplicateElimination(func=lambda ind: tuple(ind.X)).do(pop)
    np.testing.assert_array_equal(off.get("X"), X[[0, 1, 3]])

    off = HashDuplicateElimination(func=lambda ind: ind.X[0]).do(pop)
    np.testing.assert_array_equal(off.get("X"), X[[0, 3]])


def test_custom_func_with_other_population():
    pop, other = Population.new(X=X), Population.new(X=X[1:2])

    off = HashDuplicateElimination(func=lambda ind: tuple(ind.X)).do(pop, other)
    np.testing.assert_array_equal(off.get("X"), X[[0, 3]])


def test_default_uses_hash_of_individual():
    pop = Population.create(*[IndividualWithID(X=x) for x in X])
    assert len(HashDuplicateElimination().do(pop)) == 3

    # without a custom `__hash__` all individuals are different
    assert len(HashDuplicateElimination().do(Population.new(X=X))) == 4
