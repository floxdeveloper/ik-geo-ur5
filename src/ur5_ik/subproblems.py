"""Canonical IK-Geo subproblem solutions.

Ported from the IK-Geo MATLAB files ``+subproblem/sp_1.m``, ``sp_3.m`` and
``sp_4.m``.  The UR5 solver only needs subproblems 1, 3 and 4.
"""

from __future__ import annotations

import numpy as np


def sp_1(p1, p2, k) -> tuple[float, bool]:
    """Subproblem 1 (circle and point): find theta with ``rot(k, theta) p1 = p2``."""
    p1 = np.asarray(p1, dtype=float).reshape(3)
    p2 = np.asarray(p2, dtype=float).reshape(3)
    k = np.asarray(k, dtype=float).reshape(3)

    KxP = np.cross(k, p1)
    A = np.column_stack([KxP, -np.cross(k, KxP)])
    x = A.T @ p2
    theta = float(np.arctan2(x[0], x[1]))

    is_LS = abs(np.linalg.norm(p1) - np.linalg.norm(p2)) > 1e-8 or abs(
        np.dot(k, p1) - np.dot(k, p2)
    ) > 1e-8
    return theta, bool(is_LS)


def sp_3(p1, p2, k, d) -> tuple[np.ndarray, bool]:
    """Subproblem 3 (circle and sphere): find theta with ``||rot(k,theta) p1 - p2|| = d``."""
    p1 = np.asarray(p1, dtype=float).reshape(3)
    p2 = np.asarray(p2, dtype=float).reshape(3)
    k = np.asarray(k, dtype=float).reshape(3)
    rhs = 0.5 * (np.dot(p1, p1) + np.dot(p2, p2) - d * d)
    return sp_4(p2, p1, k, rhs)


def sp_4(h, p, k, d) -> tuple[np.ndarray, bool]:
    """Subproblem 4 (circle and plane): find theta with ``h . rot(k, theta) p = d``."""
    h = np.asarray(h, dtype=float).reshape(3)
    p = np.asarray(p, dtype=float).reshape(3)
    k = np.asarray(k, dtype=float).reshape(3)

    A_11 = np.cross(k, p)
    A_1 = np.column_stack([A_11, -np.cross(k, A_11)])
    A = h @ A_1

    b = d - (h @ k) * (k @ p)
    norm_A_2 = A @ A
    x_ls_tilde = A_1.T @ (h * b)

    if norm_A_2 > b * b:
        xi = np.sqrt(norm_A_2 - b * b)
        x_N_prime_tilde = np.array([A[1], -A[0]])
        sc_1 = x_ls_tilde + xi * x_N_prime_tilde
        sc_2 = x_ls_tilde - xi * x_N_prime_tilde
        theta = np.array(
            [np.arctan2(sc_1[0], sc_1[1]), np.arctan2(sc_2[0], sc_2[1])]
        )
        is_LS = False
    else:
        theta = np.array([np.arctan2(x_ls_tilde[0], x_ls_tilde[1])])
        is_LS = True

    return theta, bool(is_LS)
