"""Derive UR5e POE parameters from DH parameters.

Translation of ``ur5_derive_kinematic_params.m``.
"""

from __future__ import annotations

import numpy as np

from ur5_ik import (
    detect_intersecting_parallel_axes,
    dh_to_kin,
    print_intersecting_parallel_axes,
    ur5e_kin,
)


def main() -> None:
    # UR5e Denavit-Hartenberg parameters
    alpha_vec = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])
    a_vec = np.array([0.0, -0.425, -0.3922, 0.0, 0.0, 0.0])
    d_vec = np.array([0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996])

    kin = dh_to_kin(alpha_vec, a_vec, d_vec)

    detection = detect_intersecting_parallel_axes(kin)
    print_intersecting_parallel_axes(*detection)

    np.set_printoptions(precision=6, suppress=True)
    print("\nP (before moving joint origins) =")
    print(kin.P)
    print("H =")
    print(kin.H)

    print("\nP (after moving joint origins, used by the solver) =")
    print(ur5e_kin().P)


if __name__ == "__main__":
    main()
