from pathlib import Path

import numpy as np

from ur5_ik import Kinematics, generate_openrave_xml, ur5e_kin, ur5e_kin_before
from ur5_ik.mathutils import ey, ez, zv

ROOT = Path(__file__).resolve().parent.parent


def _semizero():
    return Kinematics(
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


def _generate(tmp_path, kin, name):
    return generate_openrave_xml(kin, name, tmp_path).read_text()


def test_generated_xml_matches_committed_files(tmp_path):
    cases = {
        "UR5e": ur5e_kin(),
        "UR5e_nonzero": ur5e_kin_before(),
        "UR5e_semizero": _semizero(),
    }
    for name, kin in cases.items():
        generated = _generate(tmp_path, kin, name)
        committed = (ROOT / "ikfast" / f"{name}.xml").read_text()
        assert generated == committed, f"XML mismatch for {name}"
