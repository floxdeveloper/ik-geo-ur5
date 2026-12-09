"""Forward kinematics, Jacobians and helpers.

Translated from the IK-Geo MATLAB toolbox functions ``fwdkin.m``,
``fwdkin_inter.m``, ``robotjacobian.m`` and ``closest_q.m``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mathutils import hat, rot, wrap_to_pi


@dataclass
class Kinematics:
    """Product-of-exponentials kinematics description.

    Attributes
    ----------
    H:
        ``3 x N`` array of actuator axes (columns ``h_1 ... h_N``).
    P:
        ``3 x (N + 1)`` array of actuator displacements
        (columns ``p_{O,1} ... p_{N,T}``).
    joint_type:
        ``N`` vector of joint types: ``0`` rotational, ``1`` prismatic,
        ``2`` mobile orientation, ``3`` mobile translation.
    RT:
        Optional fixed end-effector rotation (the ``R_6T`` of the tutorial).
    """

    H: np.ndarray
    P: np.ndarray
    joint_type: np.ndarray = field(default_factory=lambda: np.zeros(0))
    RT: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.H = np.asarray(self.H, dtype=float)
        self.P = np.asarray(self.P, dtype=float)
        self.joint_type = np.asarray(self.joint_type, dtype=float).reshape(-1)
        n = self.H.shape[1]
        if self.joint_type.size == 0:
            self.joint_type = np.zeros(n)
        if self.RT is not None:
            self.RT = np.asarray(self.RT, dtype=float)

    @property
    def n_joints(self) -> int:
        return self.H.shape[1]


def fwdkin(kin: Kinematics, theta) -> tuple[np.ndarray, np.ndarray]:
    """General forward kinematics for a serial chain robot."""
    theta = np.asarray(theta, dtype=float).reshape(-1)
    p = kin.P[:, 0].copy()
    R = np.eye(3)

    for i in range(kin.n_joints):
        jt = kin.joint_type[i]
        if jt == 0 or jt == 2:  # rotational actuators
            R = R @ rot(kin.H[:, i], theta[i])
        elif jt == 1 or jt == 3:  # translational actuators
            p = p + R @ kin.H[:, i] * theta[i]
        p = p + R @ kin.P[:, i + 1]
    return R, p


def fwdkin_inter(kin: Kinematics, theta, inter) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Like :func:`fwdkin` but also returns intermediate joint positions.

    ``inter`` is a 0-based iterable of joint indices (Python convention).
    """
    theta = np.asarray(theta, dtype=float).reshape(-1)
    inter = list(inter)
    inter_set = set(inter)
    p = kin.P[:, 0].copy()
    R = np.eye(3)
    p_inter = np.full((3, len(inter)), np.nan)
    i_inter = 0

    for i in range(kin.n_joints):
        if i in inter_set:
            p_inter[:, i_inter] = p
            i_inter += 1

        jt = kin.joint_type[i]
        if jt == 0 or jt == 2:
            R = R @ rot(kin.H[:, i], theta[i])
        elif jt == 1 or jt == 3:
            p = p + R @ kin.H[:, i] * theta[i]
        p = p + R @ kin.P[:, i + 1]
    return R, p, p_inter


def robotjacobian(kin: Kinematics, theta) -> np.ndarray:
    """Geometric Jacobian mapping joint velocities to end-effector velocity."""
    theta = np.asarray(theta, dtype=float).reshape(-1)
    n = kin.n_joints
    p = kin.P[:, 0].copy()
    R = np.eye(3)
    J = np.zeros((6, n))

    hi = np.zeros((3, n))
    pOi = np.zeros((3, n + 1))
    pOi[:, 0] = p

    for i in range(n):
        jt = kin.joint_type[i]
        if jt == 0 or jt == 2:
            R = R @ rot(kin.H[:, i], theta[i])
        elif jt == 1 or jt == 3:
            p = p + R @ kin.H[:, i] * theta[i]
        p = p + R @ kin.P[:, i + 1]
        pOi[:, i + 1] = p
        hi[:, i] = R @ kin.H[:, i]

    pOT = pOi[:, -1]
    j = 0
    for i in range(n):
        jt = kin.joint_type[i]
        if jt == 0:  # revolute
            J[:, j] = np.concatenate([hi[:, i], hat(hi[:, i]) @ (pOT - pOi[:, i])])
            j += 1
        elif jt == 1:  # prismatic
            J[:, j] = np.concatenate([np.zeros(3), hi[:, i]])
            j += 1
        # joint types 2/3 (mobile) are not used by the UR5 and are omitted here
    return J


def closest_q(Q, q_prev):
    """Return the solution in ``Q`` closest to ``q_prev``.

    Parameters
    ----------
    Q:
        ``N x M`` matrix whose columns are candidate joint vectors.
    q_prev:
        Reference joint vector.

    Returns
    -------
    (q, index, diff_norm)
    """
    Q = np.asarray(Q, dtype=float)
    q_prev = np.asarray(q_prev, dtype=float).reshape(-1)
    if Q.size == 0:
        return q_prev.copy(), -1, float("inf")
    Q_diff = wrap_to_pi(Q - q_prev[:, None])
    norms = np.linalg.norm(Q_diff, axis=0)
    index = int(np.argmin(norms))
    return Q[:, index].copy(), index, float(norms[index])
