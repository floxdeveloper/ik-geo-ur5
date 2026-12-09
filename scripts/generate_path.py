"""Compute IK along a straight-line Cartesian path.

Numeric translation of ``demo_video/generate_path.m``.  The original rendered
a robot animation and GIF; rendering is intentionally skipped here.
"""

from __future__ import annotations

import numpy as np

from ur5_ik import ik_ur_always_8, rot
from ur5_ik.mathutils import ex


def main() -> None:
    N = 100
    lam = np.linspace(0.0, 1.0, N)
    p_A = np.array([0.4, -0.7, 0.2])
    p_B = np.array([0.4, 0.5, 0.2])
    p_path = p_A[:, None] + lam * (p_B - p_A)[:, None]

    R_06 = rot(ex, np.deg2rad(30.0))

    Q_path = np.full((6, 8, N), np.nan)
    for i in range(N):
        Q_path[:, :, i], _ = ik_ur_always_8(R_06, p_path[:, i])

    print("Q_path shape:", Q_path.shape)
    print("finite entries:", np.isfinite(Q_path).sum(), "of", Q_path.size)

    q4 = Q_path[3, :, :]  # joint 4 for all 8 branches along the path
    print(f"q4 range: [{np.nanmin(q4):.4f}, {np.nanmax(q4):.4f}] rad")
    print("q4 first/last samples per branch:")
    np.set_printoptions(precision=4, suppress=True)
    print(np.column_stack([q4[:, 0], q4[:, -1]]))


if __name__ == "__main__":
    main()
