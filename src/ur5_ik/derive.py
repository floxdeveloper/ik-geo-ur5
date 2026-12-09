"""Kinematic parameter derivation helpers.

Translated from the IK-Geo MATLAB files ``automatic_IK/dh_to_kin.m``,
``automatic_IK/detect_intersecting_parallel_axes.m`` and
``automatic_IK/print_intersecting_parallel_axes.m``.
"""

from __future__ import annotations

import numpy as np

from .kinematics import Kinematics
from .mathutils import rot


def dh_to_kin(alpha_vec, a_vec, d_vec) -> Kinematics:
    """Convert Denavit-Hartenberg parameters to a product-of-exponentials model."""
    alpha_vec = np.asarray(alpha_vec, dtype=float).reshape(-1)
    a_vec = np.asarray(a_vec, dtype=float).reshape(-1)
    d_vec = np.asarray(d_vec, dtype=float).reshape(-1)

    N = len(alpha_vec)
    H = np.full((3, N), np.nan)
    P = np.full((3, N + 1), np.nan)

    P[:, 0] = [0.0, 0.0, 0.0]
    H[:, 0] = [0.0, 0.0, 1.0]
    R = np.eye(3)
    RT = np.eye(3)

    for i in range(N):
        P[:, i + 1] = d_vec[i] * R[:, 2] + a_vec[i] * R[:, 0]
        R = rot(R[:, 0], alpha_vec[i]) @ R
        if i == N - 1:
            RT = rot(R[:, 0], alpha_vec[i])
        else:
            H[:, i + 1] = R[:, 2]

    return Kinematics(H=H, P=P, joint_type=np.zeros(N), RT=RT)


def detect_intersecting_parallel_axes(kin: Kinematics):
    """Detect intersecting, nonconsecutive-intersecting, parallel and spherical axes.

    Returns four boolean arrays.  ``is_spherical[i]`` refers to the joint
    triple ``(i, i+1, i+2)`` in 0-based Python indexing.
    """
    THRESH = 1e-3
    N = kin.n_joints
    H = kin.H
    P = kin.P

    assert P.shape[1] == N + 1
    assert H.shape[1] == N

    is_intersecting = np.zeros(N - 1, dtype=bool)
    is_intersecting_nonconsecutive = np.zeros(N - 2, dtype=bool)
    is_parallel = np.zeros(N - 1, dtype=bool)
    is_spherical = np.zeros(N - 2, dtype=bool)

    prev_intersection = np.full(3, np.nan)
    for i in range(N - 1):
        j = i + 1
        p_ij = P[:, j]
        h_i = H[:, i]
        h_j = H[:, j]

        basis = np.column_stack([h_i, h_j])
        ab = np.linalg.pinv(basis) @ p_ij
        dist_ij = np.linalg.norm(p_ij - basis @ ab)
        if dist_ij < THRESH:
            is_intersecting[i] = True
            intersection = np.sum(P[:, : j + 1], axis=1) + h_j * ab[1]
            if i >= 1 and np.linalg.norm(intersection - prev_intersection) < THRESH:
                is_spherical[i - 1] = True
            prev_intersection = intersection
        else:
            prev_intersection = np.full(3, np.nan)

    for i in range(N - 2):
        is_intersecting_nonconsecutive[i] = True
        j = i + 1
        k = i + 2
        for theta in (0.0, 0.1, 0.2):
            p_ik = P[:, j] + rot(H[:, j], theta) @ P[:, k]
            h_i = H[:, i]
            h_k = rot(H[:, j], theta) @ H[:, k]

            basis = np.column_stack([h_i, h_k])
            ab = np.linalg.pinv(basis) @ p_ik
            dist_ik = np.linalg.norm(p_ik - basis @ ab)
            if not dist_ik < THRESH:
                is_intersecting_nonconsecutive[i] = False
                break

    for i in range(N - 1):
        if abs(np.dot(H[:, i], H[:, i + 1])) > 1.0 - THRESH:
            is_parallel[i] = True

    return (
        is_intersecting,
        is_intersecting_nonconsecutive,
        is_parallel,
        is_spherical,
    )


def format_intersecting_parallel_axes(
    is_intersecting, is_intersecting_nonconsecutive, is_parallel, is_spherical
) -> str:
    """Build the console report produced by ``print_intersecting_parallel_axes``."""

    def pairs(flags, offset):
        return "".join(f"({i + 1}, {i + 1 + offset}) " for i in np.flatnonzero(flags))

    def triples(flags):
        return "".join(f"({i + 1}, {i + 2}, {i + 3}) " for i in np.flatnonzero(flags))

    lines = [
        "Intersecting Joints: " + pairs(is_intersecting, 1),
        "Intersecting Nonconsecutive Joints: "
        + pairs(is_intersecting_nonconsecutive, 2),
        "Parallel Joints: " + pairs(is_parallel, 1),
        "Spherical Joints: " + triples(is_spherical),
    ]
    return "\n".join(lines)


def print_intersecting_parallel_axes(
    is_intersecting, is_intersecting_nonconsecutive, is_parallel, is_spherical
) -> None:
    """Print intersecting / parallel axes to the console (MATLAB-compatible)."""
    print(format_intersecting_parallel_axes(
        is_intersecting,
        is_intersecting_nonconsecutive,
        is_parallel,
        is_spherical,
    ))
