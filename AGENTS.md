# AGENTS.md

Python-only port of the IK-Geo UR5/UR5e inverse-kinematics tutorial. The
original MATLAB sources were removed; do not reintroduce them.

## Commands

- Everything runs through pixi (env: Python 3.12, numpy, pytest, `ik-geo==1.0.3`, editable `src/ur5_ik`).
- `pixi install` after changing `pixi.toml`/`pyproject.toml` or metadata (updates `pixi.lock`, which is committed — never hand-edit it).
- `pixi run test` (= `pytest -q`). Single test: `pixi run pytest tests/test_ur5_ik.py -k always_8`.
- Other tasks: `pixi run demo | derive | singular | path | ikfast | bench`.
- No lint, format, typecheck, or CI config exists. Do not invent a linter; verify with `pixi run test` and the scripts.

## Non-obvious invariants (easy to get wrong)

- Rotation convention: this project uses the tutorial/MATLAB convention `R = R_06`. The `ik-geo` PyPI package is transposed: its `forward_kinematics` returns `R.T` and `get_ik` expects `R.T`. Always call through `ur5_ik.ikgeo`; do not call `ik_geo` directly.
- Do not use `Robot.ur5()` — it is a different robot model. Build `Robot.three_parallel_two_intersecting` from the tutorial `H`/`P` (already done in `ikgeo.make_robot`).
- Two UR5e kinematic models: `ur5e_kin()` is the "after moving joint origins" model used by the solver; `ur5e_kin_before()` is the raw `dh_to_kin` output. Do not swap them. `R_6T` is a separate fixed tool rotation and is not part of `kin`.
- `ikfast/*.xml` are golden files compared byte-for-byte by `tests/test_ikfast.py`. `pixi run ikfast` must leave `git diff ikfast/` empty; keep the number formatting in `ikfast.py` MATLAB-compatible.
- Reachable random poses can be near-singular: `ik_ur` may return fewer than 8 solutions and some flagged `is_LS=True` (this matches the `ik-geo` package). Pick solutions with `closest_q`; do not assert all solutions are non-least-squares.

## Layout / scope

- `src/ur5_ik/` is the library (import `ur5_ik`); `scripts/` are runnable entrypoints; `tests/` is pytest.
- Rendering was intentionally not ported. `demo_video/generate_webp.py` is a leftover that needs Pillow/imageio (not in the pixi env) and is not tested. Do not add plotting/rendering deps unless explicitly asked.
