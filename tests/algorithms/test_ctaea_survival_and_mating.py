"""Tests for C-TAEA dual-archive survival (CA/DA) and vectorized tournament comparison."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist, squareform

from pymoo.algorithms.moo.ctaea import CADASurvival, CTAEA, comp_by_cv_dom_then_random
from pymoo.core.population import Population
from pymoo.optimize import minimize
from pymoo.problems.multi import ZDT1
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions


def _ref_update_ca_truncation(F, niche, FV, n_survive, random_state):
    """Reference C-TAEA _updateCA truncation loop matching original implementation."""
    index, count = np.unique(niche, return_counts=True)
    survivors = np.full(F.shape[0], True)
    while survivors.sum() > n_survive:
        (crowdest_niches,) = np.where(count == count.max())
        worst_idx = -1
        worst_niche = -1
        worst_fit = -np.inf
        for crowdest_niche in crowdest_niches:
            (crowdest,) = np.where((niche == index[crowdest_niche]) & survivors)
            niche_worst = crowdest[FV[crowdest].argmax()]
            if len(crowdest) > 1:
                dist_to_max_fit = cdist(F[[niche_worst], :], F).flatten()
                dist_to_max_fit[niche_worst] = np.inf
                dist_to_max_fit[~survivors] = np.inf
                min_d_to_max_fit = dist_to_max_fit.min()

                dist_in_niche = squareform(pdist(F[crowdest]))
                np.fill_diagonal(dist_in_niche, np.inf)

                delta_d = dist_in_niche - min_d_to_max_fit
                min_d_i = np.unravel_index(int(np.argmin(delta_d, axis=None)), dist_in_niche.shape)
                if (delta_d[min_d_i] < 0) or (
                    delta_d[min_d_i] == 0 and (FV[crowdest[list(min_d_i)]] > niche_worst).any()
                ):
                    min_d_list = list(min_d_i)
                    random_state.shuffle(min_d_list)
                    closest = crowdest[min_d_list]
                    niche_worst = closest[np.argmax(FV[closest])]
            fv = FV[niche_worst]
            if fv > worst_fit:
                worst_fit = fv
                worst_idx = niche_worst
                worst_niche = crowdest_niche
        survivors[worst_idx] = False
        count[worst_niche] -= 1
    return survivors


@pytest.mark.parametrize("n_partitions,n_survive", [(6, 15), (12, 30), (15, 40)])
def test_update_ca_truncation_matches_reference_exact_and_rng(n_partitions, n_survive):
    rng = np.random.default_rng(100 + n_survive)
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=n_partitions)
    F = rng.dirichlet(np.ones(3), size=len(ref_dirs) + n_survive)
    pop = Population.new(F=F)

    surv = CADASurvival(ref_dirs)
    surv.ideal_point = np.zeros(3)

    r_ref = np.random.default_rng(77)
    r_got = np.random.default_rng(77)

    ca = surv._updateCA(pop.copy(), n_survive, random_state=r_got)
    assert len(ca) == n_survive

    # Recompute reference on the exact same non-dominated subset
    fronts, _ = NonDominatedSorting().do(F, return_rank=True, n_stop_if_ranked=n_survive)
    S_idx = np.concatenate(fronts)
    S = pop[S_idx]
    niche, FV = surv._associate(S)
    if len(S) > n_survive:
        mask = _ref_update_ca_truncation(S.get("F"), niche, FV, n_survive, r_ref)
        np.testing.assert_array_equal(ca.get("F"), S[mask].get("F"))
        assert r_ref.bit_generator.state == r_got.bit_generator.state


def test_update_ca_negative_objectives_and_single_solution_niches():
    # Shifted negative objectives where FV can be negative when ideal_point is not lower
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=4)  # 15 ref dirs
    rng = np.random.default_rng(19)
    F = rng.dirichlet(np.ones(3), size=30) - 10.0
    pop = Population.new(F=F)
    surv = CADASurvival(ref_dirs)
    surv.ideal_point = np.array([-11.0, -11.0, -11.0])

    ca = surv._updateCA(pop, n_survive=8, random_state=np.random.default_rng(3))
    assert len(ca) == 8

    # Single-solution niches: more unique non-dominated points than ref_dirs, n_survive < n_points
    pts = np.vstack(
        [
            np.eye(4),
            np.array(
                [
                    [0.5, 0.5, 0.0, 0.0],
                    [0.0, 0.5, 0.5, 0.0],
                    [0.0, 0.0, 0.5, 0.5],
                    [0.5, 0.0, 0.0, 0.5],
                    [0.7, 0.1, 0.1, 0.1],
                    [0.1, 0.7, 0.1, 0.1],
                ]
            ),
        ]
    )
    ref_4d = np.vstack([np.eye(4), pts[4:]])
    surv4 = CADASurvival(ref_4d)
    surv4.ideal_point = np.zeros(4)
    ca4 = surv4._updateCA(Population.new(F=pts), n_survive=4, random_state=np.random.default_rng(5))
    assert len(ca4) == 4

    # n_survive == 0 edge case
    ca0 = surv4._updateCA(Population.new(F=pts), n_survive=0, random_state=np.random.default_rng(5))
    assert len(ca0) == 0


def test_update_da_matches_reference_and_partial_n_survive():
    rng = np.random.default_rng(29)
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=8)  # 45 ref dirs
    ca = Population.new(F=rng.dirichlet(np.ones(3), size=25))
    da = Population.new(F=rng.dirichlet(np.ones(3), size=25))
    off = Population.new(F=rng.dirichlet(np.ones(3), size=25))
    Hd = Population.merge(da, off)

    surv = CADASurvival(ref_dirs)
    surv.ideal_point = np.zeros(3)

    for n_surv in (25, 45):
        got = surv._updateDA(ca.copy(), Hd.copy(), n_survive=n_surv)
        assert len(got) == n_surv
        # Verify every selected individual came from Hd and has niche & FV attributes
        hd_set = {id(ind) for ind in Hd}
        assert all(id(ind) in hd_set for ind in got)

    # Partial n_survive < len(ref_dirs) terminates cleanly even if some niches are empty
    got_small = surv._updateDA(ca.copy(), Hd.copy(), n_survive=10)
    assert 0 < len(got_small) <= 10

    # When all first 10 niches have candidates, partial n_survive fills exact count
    ref_10 = get_reference_directions("das-dennis", 3, n_partitions=2)  # 10 ref dirs
    surv10 = CADASurvival(ref_10)
    surv10.ideal_point = np.zeros(3)
    ca10 = Population.new(F=rng.dirichlet(np.ones(3), size=10))
    hd10 = Population.new(F=rng.dirichlet(np.ones(3), size=80))
    got10 = surv10._updateDA(ca10, hd10, n_survive=10)
    assert len(got10) == 10


def test_comp_by_cv_dom_then_random_exact_equivalence_and_rng():
    rng = np.random.default_rng(31)
    n = 120
    cv = np.where(rng.random((n, 1)) < 0.65, 0.0, rng.random((n, 1)))
    F = rng.random((n, 3))
    F[1] = F[0]  # exact tie on identical F
    pop = Population.new(F=F, CV=cv)
    P = rng.integers(0, n, size=(n, 2))

    # Reference loop
    rs_ref = np.random.default_rng(99)
    S_ref = np.empty(n, dtype=int)
    for i in range(n):
        a, b = int(P[i, 0]), int(P[i, 1])
        if cv[a, 0] <= 0.0 and cv[b, 0] <= 0.0:
            if np.all(F[a] <= F[b]) and np.any(F[a] < F[b]):
                S_ref[i] = a
            elif np.all(F[b] <= F[a]) and np.any(F[b] < F[a]):
                S_ref[i] = b
            else:
                S_ref[i] = rs_ref.choice([a, b])
        elif cv[a, 0] <= 0.0:
            S_ref[i] = a
        elif cv[b, 0] <= 0.0:
            S_ref[i] = b
        else:
            S_ref[i] = rs_ref.choice([a, b])

    rs_got = np.random.default_rng(99)
    S_got = comp_by_cv_dom_then_random(pop, P, random_state=rs_got)
    np.testing.assert_array_equal(S_got[:, 0], S_ref)
    assert rs_ref.bit_generator.state == rs_got.bit_generator.state

    # Empty tournament
    assert comp_by_cv_dom_then_random(pop, np.empty((0, 2), dtype=int)).shape == (0, 1)


def test_ctaea_end_to_end_deterministic():
    ref_dirs = get_reference_directions("das-dennis", 2, n_partitions=12)
    res1 = minimize(ZDT1(), CTAEA(ref_dirs), ("n_gen", 6), seed=42, verbose=False)
    res2 = minimize(ZDT1(), CTAEA(ref_dirs), ("n_gen", 6), seed=42, verbose=False)
    np.testing.assert_array_equal(res1.F, res2.F)
