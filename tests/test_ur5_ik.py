import numpy as np

from ur5_ik import (
    closest_q,
    fwdkin,
    ik_ur,
    ik_ur_always_8,
    ik_ur_one_solution,
    rand_angle,
    ur5e_kin,
    wrap_to_pi,
)
from ur5_ik import ikgeo


def _solution_distance(a, b):
    """Smallest (wrapped) per-joint distance between two joint vectors."""
    return np.max(np.abs(wrap_to_pi(np.asarray(a) - np.asarray(b))))


def test_recovers_random_joint_angles():
    kin = ur5e_kin()
    rng = np.random.default_rng(2)
    for _ in range(100):
        q = rand_angle(6, rng=rng)
        R_06, p_0T = fwdkin(kin, q)
        Q, is_LS = ik_ur(R_06, p_0T, kin)
        assert Q.shape[0] == 6
        assert Q.shape[1] >= 1
        q_best, idx, err = closest_q(Q, q)
        assert err < 1e-9
        assert not is_LS[idx]


def test_known_example_solution_included():
    kin = ur5e_kin()
    q = np.deg2rad([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    R_06, p_0T = fwdkin(kin, q)
    Q, _ = ik_ur(R_06, p_0T, kin)
    assert np.min([_solution_distance(q, Q[:, i]) for i in range(Q.shape[1])]) < 1e-9


def test_always_8_returns_eight():
    kin = ur5e_kin()
    rng = np.random.default_rng(3)
    for _ in range(10):
        q = rand_angle(6, rng=rng)
        R_06, p_0T = fwdkin(kin, q)
        Q, is_LS = ik_ur_always_8(R_06, p_0T, kin)
        assert Q.shape == (6, 8)
        assert is_LS.shape == (8,)
        q_best, _, err = closest_q(Q, q)
        assert err < 1e-9


def test_one_solution_closes_kinematic_loop():
    kin = ur5e_kin()
    q = np.deg2rad([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    R_06, p_0T = fwdkin(kin, q)

    q_sol, is_LS = ik_ur_one_solution(R_06, p_0T, kin)
    assert not is_LS
    R_sol, p_sol = fwdkin(kin, q_sol)
    assert np.allclose(R_sol, R_06)
    assert np.allclose(p_sol, p_0T)


def test_one_solution_matches_first_full_solution():
    kin = ur5e_kin()
    rng = np.random.default_rng(4)
    for _ in range(20):
        q = rand_angle(6, rng=rng)
        R_06, p_0T = fwdkin(kin, q)

        Q, is_LS = ik_ur(R_06, p_0T, kin)
        q_sol, ls_sol = ik_ur_one_solution(R_06, p_0T, kin)

        assert _solution_distance(q_sol, Q[:, 0]) < 1e-12
        assert bool(ls_sol) == bool(is_LS[0])


def test_matches_ikgeo_package_solution_sets():
    kin = ur5e_kin()
    rng = np.random.default_rng(5)
    for _ in range(20):
        q = rand_angle(6, rng=rng)
        R_06, p_0T = fwdkin(kin, q)

        Q_local, _ = ik_ur(R_06, p_0T, kin)
        Q_pkg, _ = ikgeo.ik_ur(R_06, p_0T, kin)

        assert Q_local.shape == Q_pkg.shape
        # every local solution has a matching package solution and vice versa
        for i in range(Q_local.shape[1]):
            assert min(_solution_distance(Q_local[:, i], Q_pkg[:, j])
                       for j in range(Q_pkg.shape[1])) < 1e-7
        for j in range(Q_pkg.shape[1]):
            assert min(_solution_distance(Q_pkg[:, j], Q_local[:, i])
                       for i in range(Q_local.shape[1])) < 1e-7
