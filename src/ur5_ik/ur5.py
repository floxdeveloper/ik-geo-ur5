"""UR5/UR5e kinematics and the hand-derived inverse kinematics solver.

Translated from ``hardcoded_ur5_IK.m``, ``hardcoded_ur5_IK_one_solution.m``,
``demo_video/hardcoded_ur5_IK_always_8.m`` and the ``IK_UR`` function in
``ur5_single_file.m``.
"""

from __future__ import annotations

import numpy as np

from .kinematics import Kinematics
from .mathutils import ex, ey, ez, rot, wrap_to_pi, zv
from .subproblems import sp_1, sp_3, sp_4

# Kinematics parameters with joint origins moved to be coincident
# (i.e. p_12 = p_56 = 0).  This is the model used by the solver.
_UR5E_P_AFTER = np.column_stack(
    [
        0.1625 * ez,
        zv,
        -0.425 * ex,
        -0.3922 * ex,
        -0.1333 * ey - 0.0997 * ez,
        zv,
        -0.0996 * ey,
    ]
)
_UR5E_H = np.column_stack([ez, -ey, -ey, -ey, -ez, -ey])

# Kinematics parameters before moving the joint origins, as returned by
# ``dh_to_kin`` (see ``ur5_derive_kinematic_params.m``).
_UR5E_P_BEFORE = np.column_stack(
    [
        zv,
        0.1625 * ez,
        -0.425 * ex,
        -0.3922 * ex,
        -0.1333 * ey,
        -0.0997 * ez,
        -0.0996 * ey,
    ]
)

# Fixed transform from frame 6 to the task frame T.
R_6T = rot(ex, np.deg2rad(90.0))


def ur5e_kin() -> Kinematics:
    """UR5e kinematics with coincident joint origins (solver model)."""
    return Kinematics(H=_UR5E_H.copy(), P=_UR5E_P_AFTER.copy(), joint_type=np.zeros(6))


def ur5e_kin_before() -> Kinematics:
    """UR5e kinematics before moving joint origins (``dh_to_kin`` output)."""
    return Kinematics(
        H=_UR5E_H.copy(), P=_UR5E_P_BEFORE.copy(), joint_type=np.zeros(6)
    )


def _solve(R_06, p_0T, kin, first_only: bool, always_8: bool):
    assert kin.n_joints == 6, "UR5 IK solver requires exactly 6 joints"
    P = kin.P
    H = kin.H

    solutions: list[np.ndarray] = []
    ls_flags: list[bool] = []

    p_06 = p_0T - P[:, 0] - R_06 @ P[:, 6]

    # Find q1 using Subproblem 4
    theta1, theta1_is_ls = sp_4(H[:, 1], p_06, -H[:, 0], H[:, 1] @ np.sum(P[:, 1:5], axis=1))
    if always_8 and theta1_is_ls:
        theta1 = np.array([theta1[0], theta1[0]])
    if first_only:
        theta1 = theta1[:1]

    for q_1 in np.atleast_1d(theta1):
        R_01 = rot(H[:, 0], q_1)

        # Find q5 using Subproblem 4
        theta5, theta5_is_ls = sp_4(
            H[:, 1],
            H[:, 5],
            H[:, 4],
            H[:, 1] @ (R_01.T @ R_06 @ H[:, 5]),
        )
        if always_8 and theta5_is_ls:
            theta5 = np.array([theta5[0], theta5[0]])
        if first_only:
            theta5 = theta5[:1]

        for q_5 in np.atleast_1d(theta5):
            R_45 = rot(H[:, 4], q_5)

            # Solve for theta_14 using Subproblem 1
            theta_14, theta_14_is_LS = sp_1(
                R_45 @ H[:, 5], R_01.T @ R_06 @ H[:, 5], H[:, 1]
            )

            # Solve for q6 using Subproblem 1
            q_6, q_6_is_LS = sp_1(R_45.T @ H[:, 1], R_06.T @ R_01 @ H[:, 1], -H[:, 5])

            # Solve for q3 using Subproblem 3
            d_inner = R_01.T @ p_06 - P[:, 1] - rot(H[:, 1], theta_14) @ P[:, 4]
            d = np.linalg.norm(d_inner)
            theta_3, theta_3_is_LS = sp_3(-P[:, 3], P[:, 2], H[:, 1], d)
            if always_8 and theta_3_is_LS:
                theta_3 = np.array([theta_3[0], theta_3[0]])
            if first_only:
                theta_3 = theta_3[:1]

            for q_3 in np.atleast_1d(theta_3):
                # Solve for q2 using Subproblem 1
                q_2, q_2_is_LS = sp_1(
                    P[:, 2] + rot(H[:, 1], q_3) @ P[:, 3], d_inner, H[:, 1]
                )

                # Find q4 by subtraction
                q_4 = wrap_to_pi(theta_14 - q_2 - q_3)

                q_i = np.array([q_1, q_2, q_3, q_4, q_5, q_6], dtype=float)
                solutions.append(q_i)
                ls_flags.append(
                    bool(
                        theta1_is_ls
                        or theta5_is_ls
                        or theta_14_is_LS
                        or theta_3_is_LS
                        or q_2_is_LS
                        or q_6_is_LS
                    )
                )

    if solutions:
        Q = np.column_stack(solutions)
    else:
        Q = np.empty((6, 0))
    return Q, np.asarray(ls_flags, dtype=bool)


def ik_ur(R_06, p_0T, kin: Kinematics | None = None):
    """All UR5 IK solutions (translation of ``IK_UR`` / ``hardcoded_ur5_IK``)."""
    kin = ur5e_kin() if kin is None else kin
    R_06 = np.asarray(R_06, dtype=float).reshape(3, 3)
    p_0T = np.asarray(p_0T, dtype=float).reshape(3)
    return _solve(R_06, p_0T, kin, first_only=False, always_8=False)


def ik_ur_one_solution(R_06, p_0T, kin: Kinematics | None = None):
    """One UR5 IK solution (translation of ``hardcoded_ur5_IK_one_solution``)."""
    kin = ur5e_kin() if kin is None else kin
    R_06 = np.asarray(R_06, dtype=float).reshape(3, 3)
    p_0T = np.asarray(p_0T, dtype=float).reshape(3)
    Q, is_LS = _solve(R_06, p_0T, kin, first_only=True, always_8=False)
    q = Q[:, 0] if Q.shape[1] else np.full(6, np.nan)
    return q, bool(is_LS[0]) if is_LS.size else True


def ik_ur_always_8(R_06, p_0T, kin: Kinematics | None = None):
    """UR5 IK that always returns 8 solutions (translation of ``_always_8``)."""
    kin = ur5e_kin() if kin is None else kin
    R_06 = np.asarray(R_06, dtype=float).reshape(3, 3)
    p_0T = np.asarray(p_0T, dtype=float).reshape(3)
    return _solve(R_06, p_0T, kin, first_only=False, always_8=True)
