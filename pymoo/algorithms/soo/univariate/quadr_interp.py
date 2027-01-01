"""Quadratic interpolation search algorithm."""

from pymoo.algorithms.base.bracket import BracketSearch
from pymoo.core.individual import Individual
from pymoo.core.population import Population


def quadr_interp_equ(xa, fa, xb, fb, xc, fc):
    h1 = xa - xc
    h2 = xb - xc
    d1 = fa - fc
    d2 = fb - fc
    xd = xc + 0.5 * (d1 * h2**2 - d2 * h1**2) / (d1 * h2 - d2 * h1)
    return xd


def quadr_interp(a, b, c):
    return Individual(X=quadr_interp_equ(a.X, a.F, b.X, b.F, c.X, c.F))


class QuadraticInterpolationSearch(BracketSearch):
    def __init__(self, a=None, b=None, **kwargs):
        """Quadratic interpolation search.

        References: 7.1.2 Quadratic Interpolation Search
        http://www.mathcs.emory.edu/~haber/math315/chap7.pdf

        Args:
            a: Lower bound individual.
            b: Upper bound individual.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(a, b, **kwargs)

    def _initialize_infill(self):
        super()._initialize_infill()
        a, b = self.a, self.b

        # set c to be directly in the middle between the two brackets
        c = Individual(X=a.X + (b.X - a.X) / 2)

        # create a population with all three individuals
        pop = Population.create(a, b, c)

        return pop

    def _advance(self, **kwargs):

        # all the elements in the interval
        a, b, c = self.pop

        # if this is the case then the function is not convex (which means U shaped)
        if c.F[0] >= a.F[0] or c.F[0] >= b.F[0]:
            # discard the worse endpoint so the bracket keeps the lower objective value
            if a.F[0] >= b.F[0]:
                a = c
            else:
                b = c

            c = Individual(X=a.X + (b.X - a.X) / 2)
            self.evaluator.eval(self.problem, c, algorithm=self)
            self.infills = c

        else:
            d = quadr_interp(a, b, c)
            self.evaluator.eval(self.problem, d, algorithm=self)
            self.infills = d

            if d.X[0] < c.X[0]:
                if d.F[0] < c.F[0]:
                    b, c = c, d
                else:
                    a = d
            elif d.X[0] > c.X[0]:
                if d.F[0] < c.F[0]:
                    a, c = c, d
                else:
                    b = d
            elif d.F[0] < c.F[0]:
                c = d

        self.pop = Population.create(a, b, c)
