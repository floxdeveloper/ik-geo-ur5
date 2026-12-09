"""Accuracy and timing benchmark (translation of ``testing/ur5_timing_test.m``).

The MATLAB version compiles the solver with MATLAB Coder and uses ``tic``/``toc``.
Here we run the pure-Python solver with ``time.perf_counter``.
"""

from __future__ import annotations

import time

import numpy as np

from ur5_ik import closest_q, fwdkin, ik_ur, ik_ur_one_solution, rand_angle, ur5e_kin


def _rotation_angle(R: np.ndarray) -> float:
    s = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    c = 0.5 * (np.trace(R) - 1.0)
    return float(np.arctan2(np.linalg.norm(s), c))


def _benchmark(label: str, solve, poses, repeats: int = 25) -> None:
    # Warm up
    for R, p in poses[:10]:
        solve(R, p)

    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for R, p in poses:
            solve(R, p)
        times.append((time.perf_counter() - t0) / len(poses))
    times_us = np.asarray(times) * 1e6
    print(
        f"{label}: min {times_us.min():8.2f} us   "
        f"median {np.median(times_us):8.2f} us   "
        f"mean {times_us.mean():8.2f} us"
    )


def main() -> None:
    kin = ur5e_kin()
    rng = np.random.default_rng(0)

    # Generate random FK poses
    N = 1000
    poses = []
    q_list = []
    for _ in range(N):
        q = rand_angle(6, rng=rng)
        R_06, p_0T = fwdkin(kin, q)
        poses.append((R_06, p_0T))
        q_list.append(q)

    # ---------------- Accuracy test ----------------
    q_norms = np.empty(N)
    p_norms = np.empty(N)
    R_norms = np.empty(N)
    for i, (R_06, p_0T) in enumerate(poses):
        Q, _ = ik_ur(R_06, p_0T, kin)
        q_test, _, diff_norm = closest_q(Q, q_list[i])
        q_norms[i] = diff_norm

        R_06_test, p_0T_test = fwdkin(kin, q_test)
        p_norms[i] = np.linalg.norm(p_0T - p_0T_test)
        R_norms[i] = _rotation_angle(R_06.T @ R_06_test)

    print(f"Accuracy over {N} random poses (median):")
    print(f"  ||dq||        : {np.median(q_norms):.3e} rad")
    print(f"  angle(dR_06)  : {np.median(R_norms):.3e} rad")
    print(f"  ||dp_0T||     : {np.median(p_norms):.3e} m")

    # ---------------- Timing test ----------------
    bench_poses = poses[:250]
    print("\nTiming (pure Python):")
    _benchmark("all solutions ", lambda R, p: ik_ur(R, p, kin), bench_poses)
    _benchmark("one solution  ", lambda R, p: ik_ur_one_solution(R, p, kin), bench_poses)


if __name__ == "__main__":
    main()
