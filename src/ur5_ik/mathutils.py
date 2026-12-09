"""Small geometric helpers used throughout the port.

Ported from the IK-Geo MATLAB toolbox (general-robotics-toolbox) and from the
self-contained helpers in ``ur5_single_file.m``.
"""

from __future__ import annotations

import numpy as np

zv = np.zeros(3)
ex = np.array([1.0, 0.0, 0.0])
ey = np.array([0.0, 1.0, 0.0])
ez = np.array([0.0, 0.0, 1.0])


def hat(k: np.ndarray) -> np.ndarray:
    """Skew-symmetric cross-product matrix of a 3-vector."""
    k = np.asarray(k, dtype=float).reshape(3)
    return np.array(
        [
            [0.0, -k[2], k[1]],
            [k[2], 0.0, -k[0]],
            [-k[1], k[0], 0.0],
        ]
    )


def rot(k: np.ndarray, theta: float) -> np.ndarray:
    """Rotation matrix about axis ``k`` by ``theta`` (Euler-Rodrigues)."""
    k = np.asarray(k, dtype=float).reshape(3)
    k = k / np.linalg.norm(k)
    K = hat(k)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def wrap_to_pi(a):
    """Wrap angle(s) to ``(-pi, pi]``."""
    return np.mod(np.asarray(a) + np.pi, 2.0 * np.pi) - np.pi


def rand_angle(size=1, rng=None):
    """Uniformly random angle(s) in ``[-pi, pi)``."""
    if rng is None:
        rng = np.random.default_rng()
    return rng.random(size) * 2.0 * np.pi - np.pi
