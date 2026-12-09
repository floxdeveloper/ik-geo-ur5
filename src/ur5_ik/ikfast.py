"""OpenRAVE / IKFast XML generation.

Translated from the IK-Geo MATLAB file ``ikfast/generate_openrave_xml.m``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .kinematics import Kinematics


def _fmt_num(x: float) -> str:
    x = float(x)
    if x == 0.0:
        return "0"
    return f"{x:.15g}"


def _fmt_vec(v) -> str:
    return " ".join(_fmt_num(x) for x in np.asarray(v, dtype=float).reshape(-1))


def generate_openrave_xml(kin: Kinematics, robot_name: str, out_dir=".") -> Path:
    """Write an OpenRAVE KinBody XML file for ``kin`` and return its path."""
    N = kin.n_joints
    P = kin.P
    H = kin.H

    lines: list[str] = []
    lines.append('<?xml version="1.0" encoding="UTF-8"?>')
    lines.append(f'<Robot name="{robot_name}">')
    lines.append("    <KinBody>")

    lines.append('        <Body name="base" type="dynamic">')
    lines.append(f"            <Translation>{_fmt_vec([0, 0, 0])}</Translation>")
    lines.append("        </Body>")

    for i in range(N):
        name = f"link_{i + 1}"
        prev_name = "base" if i == 0 else f"link_{i}"
        lines.append(f'        <Body name="{name}" type="dynamic">')
        lines.append(f"            <offsetfrom>{prev_name}</offsetfrom>")
        lines.append(f"            <Translation>{_fmt_vec(P[:, i])}</Translation>")
        lines.append("        </Body>")

    lines.append('        <Body name="EE" type="dynamic">')
    lines.append(f"            <offsetfrom>link_{N}</offsetfrom>")
    lines.append(f"            <Translation>{_fmt_vec(P[:, N])}</Translation>")
    lines.append("        </Body>")

    for i in range(N):
        body1_name = "base" if i == 0 else f"link_{i}"
        body2_name = f"link_{i + 1}"
        lines.append(
            f'        <Joint circular="true" name="joint_{i + 1}" type="hinge">'
        )
        lines.append(f"            <body>{body1_name}</body>")
        lines.append(f"            <body>{body2_name}</body>")
        lines.append(f"            <offsetfrom>{body2_name}</offsetfrom>")
        lines.append(f"            <axis>{_fmt_vec(H[:, i])}</axis>")
        lines.append("        </Joint>")

    lines.append('        <Joint name="joint_EE" enable="false">')
    lines.append(f"            <body>link_{N}</body>")
    lines.append("            <body>EE</body>")
    lines.append(f"            <limits>{_fmt_vec([0, 0])}</limits>")
    lines.append("        </Joint>")

    joint_names = " ".join([f"joint_{i + 1}" for i in range(N)] + ["joint_EE"])
    lines.append("        <Manipulator>")
    lines.append("            <effector>EE</effector>")
    lines.append("            <base>base</base>")
    lines.append(f"            <joints>{joint_names}</joints>")
    lines.append("        </Manipulator>")

    lines.append("    </KinBody>")
    lines.append("</Robot>")

    out_path = Path(out_dir) / f"{robot_name}.xml"
    out_path.write_text("\n".join(lines) + "\n")
    return out_path
