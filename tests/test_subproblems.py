import numpy as np

from ur5_ik import rot, sp_1, sp_3, sp_4, wrap_to_pi


def test_sp_1_recovers_angle():
    k = np.array([0.0, 0.0, 1.0])
    p1 = np.array([1.0, 0.0, 0.0])
    theta_true = 0.7
    p2 = rot(k, theta_true) @ p1

    theta, is_LS = sp_1(p1, p2, k)
    assert not is_LS
    assert abs(wrap_to_pi(theta - theta_true)) < 1e-10


def test_sp_1_flags_least_squares():
    k = np.array([0.0, 0.0, 1.0])
    p1 = np.array([1.0, 0.0, 0.0])
    p2 = np.array([2.0, 0.0, 0.0])
    _, is_LS = sp_1(p1, p2, k)
    assert is_LS


def test_sp_3_recovers_angle():
    k = np.array([0.0, 0.0, 1.0])
    p1 = np.array([0.3, 0.0, 0.1])
    p2 = np.array([0.1, 0.2, 0.0])
    theta_true = 0.4
    d = np.linalg.norm(rot(k, theta_true) @ p1 - p2)

    theta, is_LS = sp_3(p1, p2, k, d)
    assert not is_LS
    assert np.min(np.abs(wrap_to_pi(theta - theta_true))) < 1e-10


def test_sp_4_recovers_angle():
    k = np.array([0.0, 0.0, 1.0])
    p = np.array([0.4, 0.0, 0.0])
    h = np.array([0.0, 1.0, 0.0])
    theta_true = 0.4
    d = h @ rot(k, theta_true) @ p

    theta, is_LS = sp_4(h, p, k, d)
    assert not is_LS
    assert np.min(np.abs(wrap_to_pi(theta - theta_true))) < 1e-10


def test_sp_4_least_squares_when_unreachable():
    k = np.array([0.0, 0.0, 1.0])
    p = np.array([0.4, 0.0, 0.0])
    h = np.array([0.0, 1.0, 0.0])
    theta, is_LS = sp_4(h, p, k, 10.0)
    assert is_LS
    assert theta.shape == (1,)
