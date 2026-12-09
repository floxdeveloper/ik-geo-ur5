"""Generate the OpenRAVE/IKFast XML descriptions.

Translation of ``ikfast/ur5_generate_ikfast_urdf.m``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ur5_ik import Kinematics, generate_openrave_xml, ur5e_kin, ur5e_kin_before
from ur5_ik.mathutils import ey, ez, zv


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "ikfast"

    # These kinematic parameters are AFTER setting p_12 = p_56 = 0
    kin_after = ur5e_kin()
    print(generate_openrave_xml(kin_after, "UR5e", out_dir))

    # These kinematic parameters are BEFORE setting p_12 = p_56 = 0
    kin_before = ur5e_kin_before()
    print(generate_openrave_xml(kin_before, "UR5e_nonzero", out_dir))

    # p_56 = 0, but p_12 != 0
    kin_semizero = Kinematics(
        H=np.column_stack([ez, -ey, -ey, -ey, -ez, -ey]),
        P=np.column_stack(
            [
                zv,
                0.1625 * ez,
                -0.425 * np.array([1.0, 0.0, 0.0]),
                -0.3922 * np.array([1.0, 0.0, 0.0]),
                -0.1333 * ey - 0.0997 * ez,
                zv,
                -0.0996 * ey,
            ]
        ),
        joint_type=np.zeros(6),
    )
    print(generate_openrave_xml(kin_semizero, "UR5e_semizero", out_dir))


if __name__ == "__main__":
    main()
