import time

import numpy as np

from ur5_ik import closest_q, fwdkin, ik_ur, rand_angle, ur5e_kin


def test_accuracy_and_timing_smoke():
    kin = ur5e_kin()
    rng = np.random.default_rng(6)

    poses = []
    for _ in range(50):
        q = rand_angle(6, rng=rng)
        R_06, p_0T = fwdkin(kin, q)
        poses.append((q, R_06, p_0T))

    worst = 0.0
    t0 = time.perf_counter()
    for q, R_06, p_0T in poses:
        Q, _ = ik_ur(R_06, p_0T, kin)
        _, _, err = closest_q(Q, q)
        worst = max(worst, err)
    elapsed = time.perf_counter() - t0

    assert worst < 1e-9
    assert elapsed > 0.0
