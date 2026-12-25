"""Termination based on minimum function value reached."""

from pymoo.core.termination import Termination


class MinimumFunctionValueTermination(Termination):
    def __init__(self, fmin) -> None:
        super().__init__()
        self.fmin = fmin

    def _update(self, algorithm):
        opt = algorithm.opt

        if not any(opt.get("feas")):
            return 0.0

        f = opt.get("F").min()
        if f <= self.fmin:
            return 1.0

        # fmin / f is not a progress if the target is zero or negative
        return 1.0 / (1.0 + (f - self.fmin))
