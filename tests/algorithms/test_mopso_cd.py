"""MOPSO-CD: personal-best update, vectorized infill, leader selection, and archive management."""

import numpy as np

from pymoo.algorithms.moo.mopso_cd import MOPSO_CD
from pymoo.core.population import Population
from pymoo.optimize import minimize
from pymoo.problems.multi import ZDT1
from pymoo.util.archive import MultiObjectiveArchive


def _algorithm_with_pbest(F_pbest):
    algorithm = MOPSO_CD(pop_size=len(F_pbest))
    algorithm.random_state = np.random.default_rng(1)
    F_pbest = np.asarray(F_pbest, dtype=float)
    algorithm.pbest = Population.new("X", np.zeros((len(F_pbest), 2)), "F", F_pbest)
    algorithm.pbest_f = F_pbest.copy()
    return algorithm


def test_pbest_follows_dominance():
    algorithm = _algorithm_with_pbest([[1.0, 1.0], [1.0, 1.0]])
    new = Population.new("X", np.ones((2, 2)), "F", np.array([[0.5, 0.5], [2.0, 2.0]]))
    algorithm._update_pbest(new)
    np.testing.assert_array_equal(algorithm.pbest_f, [[0.5, 0.5], [1.0, 1.0]])


def test_pbest_takes_non_dominated_positions_half_of_the_time():
    # The new position and the personal best do not dominate each other. The crowding
    # distance of two points is infinite for both, so it cannot break the tie; the new
    # position must still be taken sometimes (with probability 0.5).
    n = 400
    algorithm = _algorithm_with_pbest(np.tile([1.0, 2.0], (n, 1)))
    new = Population.new("X", np.ones((n, 2)), "F", np.tile([2.0, 1.0], (n, 1)))
    algorithm._update_pbest(new)
    taken = np.mean(algorithm.pbest_f[:, 0] == 2.0)
    assert 0.35 < taken < 0.65


def test_pbest_exact_rng_parity_and_empty():
    rng_data = np.random.default_rng(7)
    F_old = rng_data.random((40, 3))
    F_new = rng_data.random((40, 3))
    F_new[0] = F_old[0]  # neither dominates

    a1 = _algorithm_with_pbest(F_old)
    a1.random_state = np.random.default_rng(99)
    a2 = _algorithm_with_pbest(F_old)
    a2.random_state = np.random.default_rng(99)

    new_X = rng_data.random((40, 2))
    new_pop = Population.new("X", new_X, "F", F_new)
    a1._update_pbest(new_pop)
    a2._update_pbest(new_pop)
    np.testing.assert_array_equal(a1.pbest_f, a2.pbest_f)
    np.testing.assert_array_equal(a1.pbest.get("X"), a2.pbest.get("X"))
    assert a1.random_state.integers(0, 10000) == a2.random_state.integers(0, 10000)

    # Empty update is a no-op
    before = a1.pbest_f.copy()
    a1._update_pbest(Population.empty())
    np.testing.assert_array_equal(a1.pbest_f, before)


def test_initial_population_is_evaluated_once():
    res = minimize(ZDT1(), MOPSO_CD(pop_size=20), ("n_gen", 3), seed=1, verbose=False)
    # 20 initial evaluations plus 20 for each of the 2 following generations.
    assert res.algorithm.evaluator.n_eval == 60


def test_select_diverse_leaders_computes_crowding_once_and_exact():
    rng = np.random.default_rng(11)
    pop_size, arch_size = 80, 60
    t = rng.random((arch_size, 2))
    t = t / t.sum(axis=1, keepdims=True)
    alg = MOPSO_CD(pop_size=pop_size, archive_size=arch_size)
    alg.setup(ZDT1(), termination=("n_gen", 5), seed=42)
    alg.archive = MultiObjectiveArchive(
        individuals=Population.new("X", rng.random((arch_size, 30)), "F", t), max_size=arch_size
    )

    cd_calls = 0
    orig_cd = alg.cd

    class _CountingCD:
        def do(self, *args, **kwargs):
            nonlocal cd_calls
            cd_calls += 1
            return orig_cd.do(*args, **kwargs)

    alg.cd = _CountingCD()
    leaders = alg._select_diverse_leaders()
    assert len(leaders) == pop_size
    assert cd_calls == 1

    # Single-element archive and empty-archive fallbacks
    alg.archive = MultiObjectiveArchive(individuals=alg.archive[:1], max_size=arch_size)
    assert alg._select_diverse_leaders() == [alg.archive[0]] * pop_size

    alg.archive = MultiObjectiveArchive(max_size=arch_size)
    alg.pop = Population.new("X", rng.random((10, 30)), "F", rng.random((10, 2)))
    leaders_empty = alg._select_diverse_leaders()
    assert len(leaders_empty) == pop_size

    # Fallback when cd.do raises
    alg.archive = MultiObjectiveArchive(
        individuals=Population.new("X", rng.random((arch_size, 30)), "F", t), max_size=arch_size
    )

    class _BrokenCD:
        def do(self, *args, **kwargs):
            raise RuntimeError("boom")

    alg.cd = _BrokenCD()
    leaders_fb = alg._select_diverse_leaders()
    assert len(leaders_fb) == pop_size


def test_vectorized_infill_matches_loop_bit_exact():
    rng = np.random.default_rng(23)
    pop_size, n_var, arch_size = 50, 12, 30
    prob = ZDT1(n_var=n_var)

    alg = MOPSO_CD(pop_size=pop_size, archive_size=arch_size)
    alg.setup(prob, termination=("n_gen", 5), seed=77)
    alg.pop = Population.new("X", rng.uniform(-0.2, 1.2, size=(pop_size, n_var)), "F", rng.random((pop_size, 2)))
    alg.pbest = Population.new("X", rng.uniform(0.0, 1.0, size=(pop_size, n_var)), "F", rng.random((pop_size, 2)))
    t = rng.random((arch_size, 2))
    t = t / t.sum(axis=1, keepdims=True)
    alg.archive = MultiObjectiveArchive(
        individuals=Population.new("X", rng.random((arch_size, n_var)), "F", t),
        max_size=arch_size,
    )
    alg.velocities = rng.uniform(-0.5, 0.5, size=(pop_size, n_var))

    # Reference per-particle loop using the same RNG seed
    rs_ref = np.random.default_rng(1234)
    crowding = alg.cd.do(alg.archive.get("F"))
    arch_X = alg.archive.get("X")
    chosen = []
    for _ in range(pop_size):
        i1 = int(rs_ref.integers(0, arch_size))
        i2 = int(rs_ref.integers(0, arch_size))
        chosen.append(i1 if crowding[i1] > crowding[i2] else i2)

    v_ref = alg.velocities.copy()
    X_ref = np.zeros_like(v_ref)
    xl, xu = prob.bounds()
    for i in range(pop_size):
        r1 = rs_ref.random(n_var)
        r2 = rs_ref.random(n_var)
        lx = arch_X[chosen[i]]
        v_ref[i] = np.clip(
            alg.w * v_ref[i] + alg.c1 * r1 * (alg.pbest[i].X - alg.pop[i].X) + alg.c2 * r2 * (lx - alg.pop[i].X),
            -alg.v_max,
            alg.v_max,
        )
        X_ref[i] = np.clip(alg.pop[i].X + v_ref[i], xl, xu)

    alg.random_state = np.random.default_rng(1234)
    off = alg._infill()
    np.testing.assert_allclose(off.get("X"), X_ref, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(alg.velocities, v_ref, rtol=0.0, atol=1e-15)
    assert rs_ref.integers(0, 10000) == alg.random_state.integers(0, 10000)


def test_update_archive_truncation_and_small_sizes():
    rng = np.random.default_rng(31)
    n = 250
    t = rng.random((n, 2))
    t = t / t.sum(axis=1, keepdims=True)
    pop = Population.new("X", rng.random((n, 5)), "F", t)

    alg = MOPSO_CD(pop_size=50, archive_size=40)
    alg.setup(ZDT1(), termination=("n_gen", 5), seed=1)
    alg.archive = MultiObjectiveArchive(max_size=40)
    arch = alg._update_archive(pop)
    assert len(arch) == 40
    # All selected solutions must be unique
    assert len({id(ind) for ind in arch}) == 40

    # Edge cases: archive_size=1, archive_size=0, tiny non-dominated set of size 2
    for arch_sz in (1, 0):
        alg2 = MOPSO_CD(pop_size=10, archive_size=arch_sz)
        alg2.setup(ZDT1(), termination=("n_gen", 5), seed=1)
        alg2.archive = MultiObjectiveArchive(max_size=arch_sz)
        a = alg2._update_archive(pop[:5])
        assert len(a) == arch_sz

    alg3 = MOPSO_CD(pop_size=10, archive_size=1)
    alg3.setup(ZDT1(), termination=("n_gen", 5), seed=1)
    alg3.archive = MultiObjectiveArchive(max_size=1)
    pop2 = Population.new("X", np.array([[0.0], [1.0]]), "F", np.array([[0.0, 1.0], [1.0, 0.0]]))
    a3 = alg3._update_archive(pop2)
    assert len(a3) == 1
