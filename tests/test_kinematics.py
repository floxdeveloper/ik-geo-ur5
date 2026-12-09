import numpy as np

from ur5_ik import R_6T, fwdkin, rand_angle, robotjacobian, ur5e_kin
from ur5_ik import ikgeo


def test_zero_pose():
    kin = ur5e_kin()
    R, p = fwdkin(kin, np.zeros(6))
    assert np.allclose(R, np.eye(3))
    assert np.allclose(p, [-0.8172, -0.2329, 0.0628])


def test_known_fk_poses():
    kin = ur5e_kin()

    q1 = np.deg2rad(90.0) * np.ones(6)
    _, p1 = fwdkin(kin, q1)
    assert np.allclose(p1, np.array([133.3, 292.5, -162.9]) / 1000.0, atol=1e-6)

    q2 = np.deg2rad([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    R_06, p2 = fwdkin(kin, q2)
    assert np.allclose(p2, np.array([-509.12, -290.14, -359.6]) / 1000.0, atol=1e-6)

    rot_vec = np.deg2rad([55.76, -153.20, 58.44])
    from ur5_ik import rot

    R_test = rot(rot_vec / np.linalg.norm(rot_vec), np.linalg.norm(rot_vec))
    # The axis-angle values in the tutorial are rounded, hence the looser atol.
    assert np.allclose(R_06 @ R_6T, R_test, atol=1e-4)


def test_fk_matches_ikgeo_package():
    kin = ur5e_kin()
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = rand_angle(6, rng=rng)
        R, p = fwdkin(kin, q)
        R_pkg, p_pkg = ikgeo.fwdkin(kin, q)
        assert np.allclose(R, R_pkg)
        assert np.allclose(p, p_pkg)


def test_jacobian_is_finite_and_singular_at_zero():
    kin = ur5e_kin()
    J = robotjacobian(kin, np.zeros(6))
    assert J.shape == (6, 6)
    assert np.all(np.isfinite(J))
    assert np.min(np.linalg.svd(J, compute_uv=False)) < 1e-6
