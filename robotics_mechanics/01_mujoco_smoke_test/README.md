# Local MuJoCo + SO-101 Smoke Test

## Goal
Get the shared SO-101 tabletop scene (`lerobot/so101-tabletop-mujoco`) running locally on macOS with `mjpython`, write a minimal load/inspect/step/reset script, inspect bodies/joints/actuators/`qpos`, and verify how MJCF XML collision and joint tags behave on a cube.

## Setup
- **Machine:** MacBook Pro M1 (32 GB, macOS arm64)
- **Python / packages:** Managed via root `pyproject.toml` (Python 3.12, `mujoco>=4.1.0`, `huggingface-hub>=2.6.0`); see [../README.md](../README.md) for setup
- **Scene snapshot:** `lerobot/so101-tabletop-mujoco` pinned at commit `e68145d8bd793c27fa2c13e31369a616895c5acb` via [download_scene.py](../download_scene.py) into gitignored `robotics_mechanics/assets/so101-tabletop-mujoco/` (`/robotics_mechanics/assets/` in `.gitignore`)
- **Script:** [smoke_test.py](smoke_test.py) (viewer keys: `Space` pause/play, `Right` step 1 tick, `Backspace` reset; add `--paused` to start frozen at `t=0`; drop `--viewer --paused` and use `uv run python` for headless runs)

| Mode | Command (macOS viewer) | Expected visuals |
| :--- | :--- | :--- |
| Default | `uv run mjpython robotics_mechanics/01_mujoco_smoke_test/smoke_test.py --viewer` | Arm folded in home pose with 4 cubes in a 2×2 grid beside the green box; stays still at equilibrium until you drag a **Control** slider or `Ctrl + right-drag` a cube. |
| `--raw` | `uv run mjpython robotics_mechanics/01_mujoco_smoke_test/smoke_test.py --raw --viewer --paused` | Arm starts upright (all-zero pose) and all 4 cubes spawn overlapping as one flickering cube; stepping bursts them apart and flings the yellow cube off the table onto the floor. |
| `--exp` | `uv run mjpython robotics_mechanics/01_mujoco_smoke_test/smoke_test.py --exp --viewer --paused` | Arm in home pose; the red cube sinks straight through the table and floor (collisions off), the blue cube stays frozen floating 12 cm mid-air (fixed body, still solid), and green/yellow rest normally. |

## Observation
- **Programmatic `MjSpec` assembly & default timestep (important for fixed-rate control):**
  - `so101_tabletop.xml` does **not** `<include>` the arm. It defines `<site name="so101_mount" pos="0 0 0"/>`, and `robotstudio_so101/so101.xml` is attached via `spec.attach(arm, site="so101_mount", prefix="")`.
  - `so101_tabletop.xml` omits `<option>`, and `attach()` does not inherit child options, so `arm.option` must be copied onto `spec.option` before `spec.compile()`.
  - **Note for fixed-rate control:** `robotstudio_so101/so101.xml` defaults to `timestep="0.005"` (**200 Hz**, `integrator="implicitfast"`, `gravity=[0, 0, -9.81]`). **30 Hz actions** do not fit a whole number of 200 Hz steps (6.67 per action), so the shared `env.py` rounds to 7 substeps and sets `model.opt.timestep = 1/210 s`. The next exercise can compare this with a finer timestep such as 500 Hz (`dt = 0.002s`), which also does not divide evenly (16.67 steps per action): the same rounding gives 17 substeps, so the effective rate is 510 Hz (`dt ≈ 0.00196 s`).
- **Model dimensions & `qpos` layout:**
  - Baseline scene: `nbody=14`, `njnt=10`, `nq=34`, `nv=30`, `nu=6`, `ngeom=68`, `ncam=3`.
  - `nq` (34) > `nv` (30) because each of the 4 cube `<freejoint/>`s stores 7 floats in `qpos` `[x, y, z, qw, qx, qy, qz]` (`qpos[0:28]`) vs. 6 velocities in `qvel` `[vx, vy, vz, wx, wy, wz]`.
  - The 6 SO-101 arm hinge joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) occupy `qpos[28:34]` (radians) and are driven by 6 `sts3215` position actuators (`kp = 998.22`, `forcerange = [-2.94, +2.94]`).
- **Raw XML spawn vs. clean `reset_scene()`:**
  - In raw `so101_tabletop.xml` (`--raw`), all 4 cubes spawn overlapping at `(0.23, 0, 0.015)` with `ncon=40` (16 cube-table + 24 inter-penetrating cube-cube contacts). After 200 steps (`1.0 s`), contact resolution launches them apart, and `yellow_cube` flies off the table (`x = +0.7725`) onto the floor (`z = -0.7351`).
  - With `reset_scene()` placing cubes in a 2×2 grid (`z = 0.015`) and setting arm joints **plus matching `data.ctrl`** to the folded home pose, `ncon=16` (`4 cubes × 4 bottom corners`), all cubes settle by 0.1 mm (`z = +0.0149`), and the arm holds home within `0.001 rad`.
  - Setting `qpos` without updating `data.ctrl` causes the `kp = 998.22` position actuators to immediately snap the arm back to `0`.
- **MJCF XML experiment (`--exp`):**
  - Applied in code by `apply_mjcf_experiment()` on the scene `MjSpec` before compiling. It is equivalent to this XML diff on top of `so101_tabletop.xml`:
    ```diff
         <body name="red_cube" pos="0.23 0 0.015">
           <freejoint/>
    -      <geom class="cube" material="red_wood"/>
    +      <geom class="cube" material="red_wood" contype="0" conaffinity="0"/>
         </body>
         <body name="green_cube" pos="0.23 0 0.015">
           <freejoint/>
           <geom class="cube" material="green_wood"/>
         </body>
    -    <body name="blue_cube" pos="0.23 0 0.015">
    -      <freejoint/>
    +    <body name="blue_cube" pos="0.26 -0.09 0.12">
           <geom class="cube" material="blue_wood"/>
         </body>
    ```
  - **Collision off (`red_cube`, `contype="0" conaffinity="0"`):** falls straight through the table (~0.1 s) and floor (~0.4 s), reaching `z = -4.8655 m` after 200 steps (`1.0 s`, matching `0.015 - ½ g t² ≈ -4.89 m`).
  - **Fixed body (`blue_cube`, removed `<freejoint/>`):** `njnt` drops `10 → 9`, `nq` drops `34 → 27` (`-7`), `nv` drops `30 → 24` (`-6`), and `ncon` drops `16 → 8` (4 from each edit: `red_cube` no longer collides, and `blue_cube` no longer touches the table). Arm joint `qpos` indices shift from `28:34` to `21:27` (good reason to always look up joints by name via `model.joint(name).qposadr[0]`). `blue_cube` stays frozen at `(+0.2600, -0.0900, +0.1200)` with collisions still active (`contype=1, conaffinity=1`).

## What Broke
- **Loading `so101_tabletop.xml` directly has no robot arm:** Caught during planning before writing code; requires `MjSpec.attach` + copying `arm.option`.
- **`KeyError: np.int32(0)` on joint-type lookup:** `model.jnt_type[i]` returns `np.int32`, which does not match dict keys typed as `mujoco.mjtJoint` enums unless wrapped via `mujoco.mjtJoint(model.jnt_type[i])`.
- **`Space` did nothing in `launch_passive`:** Unlike managed `mujoco.viewer.launch`, `launch_passive` hands stepping control to our Python loop, so pause/step/reset keys do nothing until wired via `key_callback` (now bound to `Space` = pause/play, `Right` = step 1 tick, `Backspace` = reset, plus `--paused` to start frozen at `t=0`). Also, at static equilibrium (cubes flat on table, `ctrl == qpos`), nothing moves until you drag a **Control** slider or double-click a cube + **Ctrl + right-drag**.
- **Benign MuJoCo 4.1.0 warning:** `spec.attach(..., prefix="")` emits `UserWarning: Attaching a spec with an empty prefix may prevent the model from being saved correctly.` (expected when keeping Menagerie joint names unprefixed to match `env.py`).
- **Cold `mjpython` launch:** First invocation of `uv run mjpython` took ~18 s on macOS before subsequent runs became fast.
