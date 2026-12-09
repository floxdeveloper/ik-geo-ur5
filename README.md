# How to Build a High-Performance UR5 Inverse Kinematics Solver With IK-Geo

Supporting code for the tutorial available at
https://alexanderelias.com/ur5-ik/

This code is based on IK-Geo: https://github.com/rpiRobotics/ik-geo

## Python translation

This repository is a Python translation of the original MATLAB project. The
original MATLAB sources have been removed; everything here is Python (plus the
generated IKFast XML files under `ikfast/`). The environment and packages are
managed with [pixi](https://pixi.sh).

### Quick start

```bash
pixi install        # create the environment (Python 3.12 + numpy + ik-geo)
pixi run test       # run the pytest suite
pixi run demo       # self-contained FK/IK demo
pixi run derive     # derive UR5e POE parameters from DH parameters
pixi run singular   # IK at a singular configuration
pixi run path       # IK along a straight-line Cartesian path (numeric part)
pixi run ikfast     # generate the OpenRAVE/IKFast XML files
pixi run bench      # accuracy and pure-Python timing benchmark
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
scripts/           command-line demos and benchmarks
tests/             pytest suite (kinematics, IK, derive, IKFast, ik-geo cross-check)
```

### Use of the `ik-geo` Python package

The translation uses the [ik-geo](https://pypi.org/project/ik-geo/) PyPI
package (the Rust-backed general IK solver) wherever it provides the required
functionality, and provides the remaining helpers itself based on the
BSD-3-Clause IK-Geo algorithms.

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
- Plotting and robot rendering helpers.

Two additional details about the `ik-geo` package are handled in `ikgeo.py`:

1. It uses the transposed rotation convention: its `forward_kinematics`
   returns `R.T` and `get_ik` expects `R.T`. The adapter converts to/from the
   convention used throughout this project.
2. Its built-in `Robot.ur5()` uses a different UR5 model than the tutorial's
   UR5e parameters. The adapter instead builds a
   `three_parallel_two_intersecting` robot from the tutorial's `H`/`P`.

### Rendering is not included

The rendering-only parts of the original project (3D diagrams and the robot
animation/GIF export) were not carried over. `demo_video/generate_webp.py`
remains for compositing externally rendered PNG frames; all numeric path
generation and IK results are reproduced.
