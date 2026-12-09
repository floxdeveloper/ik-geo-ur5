# How to Build a High-Performance UR5 Inverse Kinematics Solver With IK-Geo

Supporting code for the tutorial available at
https://alexanderelias.com/ur5-ik/

This code is based on IK-Geo: https://github.com/rpiRobotics/ik-geo


Diagrams are made with my MATLAB diagrams library: https://github.com/aelias36/matlab-diagrams

## Python translation

This repository now contains a Python translation of the original MATLAB
project. The environment and packages are managed with
[pixi](https://pixi.sh). The original `.m` files are kept as the reference
implementation.

### Quick start

```bash
pixi install        # create the environment (Python 3.12 + numpy + ik-geo)
pixi run test       # run the pytest suite
pixi run demo       # ur5_single_file.m  -> FK/IK demo
pixi run derive     # ur5_derive_kinematic_params.m
pixi run singular   # testing/ur5_singular_solution_demo.m
pixi run path       # demo_video/generate_path.m (numeric part only)
pixi run ikfast     # ikfast/ur5_generate_ikfast_urdf.m
pixi run bench      # testing/ur5_timing_test.m (pure-Python benchmark)
```

### Layout

```
src/ur5_ik/
  mathutils.py     hat, rot, wrap_to_pi, rand_angle
  kinematics.py    Kinematics, fwdkin, fwdkin_inter, robotjacobian, closest_q
  subproblems.py   sp_1, sp_3, sp_4 (IK-Geo subproblem solutions)
  ur5.py           UR5e parameters, ik_ur, ik_ur_one_solution, ik_ur_always_8
  derive.py        dh_to_kin, detect_/print_intersecting_parallel_axes
  ikfast.py        generate_openrave_xml
  ikgeo.py         adapter for the `ik-geo` PyPI package
scripts/           command-line ports of the original MATLAB scripts
tests/             pytest suite (kinematics, IK, derive, IKFast, ik-geo cross-check)
```

### Use of the `ik-geo` Python package

The translation uses the [ik-geo](https://pypi.org/project/ik-geo/) PyPI
package (the Rust-backed general IK solver) wherever it provides the required
functionality, and ports the remaining helpers directly from the BSD-3-Clause
IK-Geo MATLAB sources.

What the `ik-geo` package provides:

- `Robot` factory methods for the standard kinematic families.
- `get_ik` / `get_ik_sorted` (all solutions, with least-squares flags).
- `forward_kinematics`.

What it does **not** provide (therefore reimplemented in this repository):

- The subproblem solvers `sp_1`, `sp_3`, `sp_4` (see `subproblems.py`).
- `dh_to_kin` and the intersecting/parallel/spherical axis detection and
  printing helpers (see `derive.py`).
- `fwdkin_inter`, `robotjacobian`, `closest_q` (see `kinematics.py`).
- `generate_openrave_xml` (see `ikfast.py`).
- The `diagrams` plotting helpers and Robotics System Toolbox rendering.

Two additional details about the `ik-geo` package are handled in `ikgeo.py`:

1. It uses the transposed rotation convention: its `forward_kinematics`
   returns `R.T` and `get_ik` expects `R.T`. The adapter converts to/from the
   MATLAB convention used throughout this project.
2. Its built-in `Robot.ur5()` uses a different UR5 model than the tutorial's
   UR5e parameters. The adapter instead builds a
   `three_parallel_two_intersecting` robot from the tutorial's `H`/`P`.

### Rendering is not ported

In line with the original request, the rendering-only pieces are not
translated: `diagrams/*.m`, the robot animation/GIF export in
`demo_video/generate_path.m`, and `demo_video/generate_webp.py` (already
Python). All numeric path generation and IK results are still reproduced.
