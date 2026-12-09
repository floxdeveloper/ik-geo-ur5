"""Self-contained UR5 IK demo (translation of ``ur5_single_file.m``)."""

from __future__ import annotations

import numpy as np

from ur5_ik import (
    R_6T,
    closest_q,
    fwdkin,
    ik_ur,
    rand_angle,
    rot,
    ur5e_kin,
)
from ur5_ik.ikgeo import ik_ur as ik_ur_ikgeo
from ur5_ik.mathutils import ex, ez


def _show(label: str, value) -> None:
    print(label)
    print(np.array2string(value, precision=4, suppress_small=True))


def main() -> None:
    kin = ur5e_kin()

    # Forward kinematics for a few specified joint angles
    q_test_0 = np.zeros(6)
    q_test_1 = np.deg2rad(90.0) * np.ones(6)
    q_test_2 = np.deg2rad([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])

    R_06_0, p_0T_0 = fwdkin(kin, q_test_0)
    R_06_1, p_0T_1 = fwdkin(kin, q_test_1)
    R_06_2, p_0T_2 = fwdkin(kin, q_test_2)

    p_test_0 = np.array([-817.2, -232.9, 62.8]) / 1000.0
    R_test_0 = rot(ex, np.deg2rad(90.0))  # zero pose: same as R_6T

    p_test_1 = np.array([133.3, 292.5, -162.9]) / 1000.0
    R_test_1 = rot(ez, np.deg2rad(90.0))

    p_test_2 = np.array([-509.12, -290.14, -359.6]) / 1000.0
    rot_vec = np.deg2rad([55.76, -153.20, 58.44])
    R_test_2 = rot(rot_vec / np.linalg.norm(rot_vec), np.linalg.norm(rot_vec))

    _show("[p_test_0 p_0T_0] =", np.column_stack([p_test_0, p_0T_0]))
    _show("[R_test_0 R_06_0 R_6T] =", np.column_stack([R_test_0, R_06_0 @ R_6T]))

    _show("[p_test_1 p_0T_1] =", np.column_stack([p_test_1, p_0T_1]))
    _show("[R_test_1 R_06_1 R_6T] =", np.column_stack([R_test_1, R_06_1 @ R_6T]))

    _show("[p_test_2 p_0T_2] =", np.column_stack([p_test_2, p_0T_2]))
    _show("[R_test_2 R_06_2 R_6T] =", np.column_stack([R_test_2, R_06_2 @ R_6T]))

    # Forward kinematics for a random joint vector, then recover it with IK
    rng = np.random.default_rng(0)
    q = rand_angle(6, rng=rng)
    R_06, p_0T = fwdkin(kin, q)

    Q, is_LS = ik_ur(R_06, p_0T, kin)
    print(f"\nFound {Q.shape[1]} local IK solutions (any least-squares: {bool(is_LS.any())})")
    print("Per-solution joint error Q - q (wrapped):")
    print(np.array2string((Q - q[:, None] + np.pi) % (2 * np.pi) - np.pi, precision=2, suppress_small=True))

    q_best, idx, err = closest_q(Q, q)
    print(f"\nClosest solution #{idx} has max error {err:.3e} rad")

    # Cross-check against the ik-geo PyPI package
    Q_pkg, is_LS_pkg = ik_ur_ikgeo(R_06, p_0T, kin)
    q_best_pkg, idx_pkg, err_pkg = closest_q(Q_pkg, q)
    print(
        f"ik-geo package: {Q_pkg.shape[1]} solutions, closest #{idx_pkg} "
        f"max error {err_pkg:.3e} rad"
    )


if __name__ == "__main__":
    main()
