import numpy as np

from ur5_ik import (
    detect_intersecting_parallel_axes,
    dh_to_kin,
    format_intersecting_parallel_axes,
    ur5e_kin,
    ur5e_kin_before,
)

ALPHA = [np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0]
A = [0.0, -0.425, -0.3922, 0.0, 0.0, 0.0]
D = [0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996]


def test_dh_to_kin_matches_hardcoded_before():
    kin = dh_to_kin(ALPHA, A, D)
    expected = ur5e_kin_before()
    assert np.allclose(kin.H, expected.H)
    assert np.allclose(kin.P, expected.P)


def test_dh_to_kin_moving_origins_matches_solver_model():
    kin = dh_to_kin(ALPHA, A, D)
    # Move p_12 into the base and fold p_56 into the previous link.  The
    # solver model in ur5e_kin() is the result of these operations.
    assert np.allclose(kin.P[:, 1], 0.1625 * np.array([0.0, 0.0, 1.0]))
    moved = kin.P.copy()
    moved[:, 0] = moved[:, 0] + moved[:, 1]
    moved[:, 1] = 0.0
    moved[:, 4] = moved[:, 4] + moved[:, 5]
    moved[:, 5] = 0.0
    assert np.allclose(moved, ur5e_kin().P)


def test_detection_shapes_and_flags():
    kin = dh_to_kin(ALPHA, A, D)
    is_int, is_int_nc, is_par, is_sph = detect_intersecting_parallel_axes(kin)
    assert is_int.shape == (5,)
    assert is_int_nc.shape == (4,)
    assert is_par.shape == (5,)
    assert is_sph.shape == (4,)

    # Joints 2-3 and 3-4 are parallel (0-based indices 1 and 2).
    assert is_par[1]
    assert is_par[2]


def test_print_format_contains_all_sections():
    kin = dh_to_kin(ALPHA, A, D)
    text = format_intersecting_parallel_axes(*detect_intersecting_parallel_axes(kin))
    for label in (
        "Intersecting Joints:",
        "Intersecting Nonconsecutive Joints:",
        "Parallel Joints:",
        "Spherical Joints:",
    ):
        assert label in text
