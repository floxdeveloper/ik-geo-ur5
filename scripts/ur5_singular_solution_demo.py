"""Show that the UR5 IK still works at a singular configuration.

Translation of ``testing/ur5_singular_solution_demo.m``.
"""

from __future__ import annotations

import numpy as np

from ur5_ik import fwdkin, ik_ur, robotjacobian, ur5e_kin


def main() -> None:
    kin = ur5e_kin()

    # Generate a singular pose (all joint angles zero)
    q_0 = np.zeros(6)
    R_06, p_0T = fwdkin(kin, q_0)

    # Confirm the singularity
    J = robotjacobian(kin, q_0)
    print("Min singular value:", np.min(np.linalg.svd(J, compute_uv=False)))

    # IK still works at the singularity
    Q, is_LS = ik_ur(R_06, p_0T, kin)
    print(f"Found {Q.shape[1]} solutions; least-squares flags: {is_LS}")
    print("Solutions (rad):")
    np.set_printoptions(precision=6, suppress=True)
    print(Q)


if __name__ == "__main__":
    main()
