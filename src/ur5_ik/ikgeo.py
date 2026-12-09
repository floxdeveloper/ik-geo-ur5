"""Thin adapter around the ``ik-geo`` PyPI package.

The ``ik-geo`` package (Rust-backed) exposes a general ``Robot`` solver but no
subproblem functions.  It also uses the opposite rotation convention from the
MATLAB code: its ``forward_kinematics`` returns ``R.T`` and ``get_ik`` expects
``R.T``.  The helpers here hide that difference so the rest of the translation
can use the MATLAB convention (``R = R_06``).
"""

from __future__ import annotations

import numpy as np

from .kinematics import Kinematics
from .ur5 import ur5e_kin


def make_robot(kin: Kinematics | None = None):
    """Build an ``ik_geo.Robot`` from a kinematics model (UR5e by default)."""
    from ik_geo import Robot

    kin = ur5e_kin() if kin is None else kin
    h = np.ascontiguousarray(kin.H.T, dtype=float)
    p = np.ascontiguousarray(kin.P.T, dtype=float)
    return Robot.three_parallel_two_intersecting(h, p)


def fwdkin(R_or_kin, q=None):
    """Forward kinematics via ``ik-geo`` using the MATLAB ``R`` convention.

    Call as ``fwdkin(q)`` for the default UR5e or ``fwdkin(kin, q)``.
    """
    if q is None:
        kin = ur5e_kin()
        q = R_or_kin
    else:
        kin = R_or_kin
    R, p = make_robot(kin).forward_kinematics(np.asarray(q, dtype=float))
    return np.asarray(R, dtype=float).T, np.asarray(p, dtype=float)


def ik_ur(R_06, p_0T, kin: Kinematics | None = None):
    """All IK solutions from the ``ik-geo`` package (``Q``, ``is_LS``)."""
    kin = ur5e_kin() if kin is None else kin
    R_06 = np.asarray(R_06, dtype=float).reshape(3, 3)
    p_0T = np.asarray(p_0T, dtype=float).reshape(3)

    solutions = make_robot(kin).get_ik(R_06.T, p_0T)
    if not solutions:
        return np.empty((6, 0)), np.zeros(0, dtype=bool)
    Q = np.column_stack([np.asarray(q, dtype=float) for q, _ in solutions])
    is_LS = np.asarray([bool(ls) for _, ls in solutions], dtype=bool)
    return Q, is_LS


def ik_ur_sorted(R_06, p_0T, kin: Kinematics | None = None):
    """IK solutions from ``ik-geo`` sorted by error.

    Returns ``(Q, errors, is_LS)``.
    """
    kin = ur5e_kin() if kin is None else kin
    R_06 = np.asarray(R_06, dtype=float).reshape(3, 3)
    p_0T = np.asarray(p_0T, dtype=float).reshape(3)

    solutions = make_robot(kin).get_ik_sorted(R_06.T, p_0T)
    if not solutions:
        return np.empty((6, 0)), np.zeros(0), np.zeros(0, dtype=bool)
    Q = np.column_stack([np.asarray(q, dtype=float) for q, _, _ in solutions])
    errors = np.asarray([float(e) for _, e, _ in solutions], dtype=float)
    is_LS = np.asarray([bool(ls) for _, _, ls in solutions], dtype=bool)
    return Q, errors, is_LS
