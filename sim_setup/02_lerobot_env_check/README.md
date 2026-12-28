# Virtual Cameras & Joint-Unit Check in LeRobot

## Goal
Load `lerobot/so101-tabletop-mujoco` through LeRobot's EnvHub API (`make_env` + `HubEnvConfig`), render and inspect the virtual `front` and `wrist` cameras, verify policy tensor preprocessing (`HWC uint8` → `CHW float32`), and confirm the exact joint and action unit conventions against raw MuJoCo `qpos`/`ctrl` in radians.

## Setup
- **Machine:** MacBook Pro M1 (32 GB, macOS arm64)
- **Python / packages:** Managed via root [pyproject.toml](../../pyproject.toml) (Python 3.12, `lerobot>=0.7.1`, `mujoco>=4.1.0`, `numpy>=2.0.0`, `huggingface-hub>=2.6.0`); see [../README.md](../README.md) for setup
- **EnvHub Space snapshot:** `lerobot/so101-tabletop-mujoco@4f090101b57675e6f97c1c262655b30773d95bf3` (fetched automatically into the Hugging Face cache by `HubEnvConfig` with `trust_remote_code=True`)
- **Script:** [inspect_env.py](inspect_env.py) — saves gitignored PNG renders (`reset_front.png`, `reset_wrist.png`, and `cameras_overview.png`) under `sim_setup/02_lerobot_env_check/assets/`

| Mode | Command | What it does |
| :--- | :--- | :--- |
| Default | `uv run python sim_setup/02_lerobot_env_check/inspect_env.py` | Loads the pinned EnvHub Space snapshot, checks observation/action formats and joint unit conversions, runs a closed-loop pan + gripper open/close check, and saves rendered PNGs. |
| `--local` | `uv run python sim_setup/02_lerobot_env_check/inspect_env.py --local` | Runs offline using the local asset copy downloaded by [download_scene.py](../download_scene.py). |
| `--include-top` | `uv run python sim_setup/02_lerobot_env_check/inspect_env.py --include-top` | Also renders the scene's optional overhead `top` camera alongside `front` and `wrist`. |
| `--seed <N>` | `uv run python sim_setup/02_lerobot_env_check/inspect_env.py --seed 7` | Samples a different randomized cube/box layout, joint offset, and `front` camera jitter (default `42`). |

*(Tip: `SO101Env` also accepts `camera_fovy` via `make_env_kwargs`—e.g. `{"wrist_cam": 80.0}`—to adjust camera zoom without editing the MJCF XML.)*

## Observation
- **Environment metadata (`EnvDescriptor`):**
  - `sim_type=envhub`, `robot_type=so_follower`, `control_mode=position`, `fps=30`, `max_episode_steps=3600`, `semantics=so101-joint-degrees-v1`.
  - Task prompt exposed via `info["task"]`: `"Put all the cubes in the green box."`
  - `make_env(HubEnvConfig(...), n_envs=1)` returns `{"so101_tabletop": {0: LocalVectorEnv(num_envs=1)}}` with canonical observation keys (`observation.images.front`, `observation.images.wrist`, `observation.state`).
- **Virtual cameras & tensor preprocessing:**
  - `SO101Env` renders offscreen via `mujoco.Renderer(model, height=480, width=640)`—no GUI window or `mjpython` is needed on macOS (uses CGL offscreen OpenGL; headless Linux/Colab requires `MUJOCO_GL=egl`).
  - Raw `env.reset()` returns `(1, 480, 640, 3)` `uint8` (`[0, 255]`) **true RGB** arrays (visually verified on `cameras_overview.png`: red/blue/green/yellow wooden cubes, green box, and turquoise SO-101 arm render with correct colors—no BGR swap).
  - `prepare_canonical_observation(obs)` converts camera images to `(1, 3, 480, 640)` `torch.float32` in `[0.0, 1.0]` and `observation.state` to `(1, 6)` `torch.float32`.
  - **Framing:** `front` shows the full workspace (all 4 cubes, green box, and arm, with the top of the folded elbow touching the upper frame border at home pose). `wrist` (`wrist_cam`, mounted on the gripper body) anchors the fixed jaw at the bottom while the moving jaw swings in from the right edge as the gripper closes.
- **Joint & action units (`so101-joint-degrees-v1` vs. raw MuJoCo radians):**
  - Max conversion discrepancy between LeRobot `observation.state` and the exact formula from raw MuJoCo `data.qpos`: `1.52e-06`.

| Joint | LeRobot unit | MuJoCo `ctrlrange` (rad) | LeRobot range | Reset (`seed=42`) |
| :--- | :--- | :--- | :--- | :--- |
| `shoulder_pan.pos` | degrees | `[-1.9199, +1.9199]` | `[-110.0, +110.0]` | `+1.096°` (`+0.0191 rad`) |
| `shoulder_lift.pos` | degrees | `[-1.7453, +1.7453]` | `[-100.0, +100.0]` | `-60.244°` (`-1.0515 rad`) |
| `elbow_flex.pos` | degrees | `[-1.6900, +1.6900]` | `[-96.8, +96.8]` | `+61.434°` (`+1.0722 rad`) |
| `wrist_flex.pos` | degrees | `[-1.6581, +1.6581]` | `[-95.0, +95.0]` | `+35.789°` (`+0.6246 rad`) |
| `wrist_roll.pos` | degrees | `[-2.7439, +2.8412]` | `[-157.2, +162.8]` | `-1.623°` (`-0.0283 rad`) |
| `gripper.pos` | `0–100` | `[-0.1745, +1.7453]` | `[0.0, 100.0]` | `31.902` (`+0.4380 rad`) |

  - **Gripper affine scale & clipping:** `0.0 → -0.1745 rad (-10.0°, closed)`, `50.0 → +0.7854 rad (+45.0°)`, `100.0 → +1.7453 rad (+100.0°, open)`. Out-of-range commands (`-20.0`, `150.0`) clip cleanly to `[lo, hi]`.
  - **Closed-loop tracking & reset randomization:** Holding `+25°` on `shoulder_pan` with `gripper=90` (30 steps / 1.0 s at 30 fps) then `gripper=5` tracked to exact targets (`[26.10, …, 90.00]` → `[26.10, …, 5.00]`), visually confirmed by the arm panning left toward the red/blue cubes and the moving jaw opening out of frame then closing into frame. Comparing `seed=42` vs. `seed=43` confirmed built-in reset jitter (`front` camera position delta `[+3.6, +6.6, -0.1] mm`, max joint delta `3.35`, mean front pixel diff `17.32 / 255`).

## What Broke
- **`make_env("lerobot/so101-tabletop-mujoco")` raises `TypeError` in `lerobot 0.7.1`:** Passing a bare Hub repo string is no longer accepted; `make_env` now requires `HubEnvConfig(hub_path="lerobot/so101-tabletop-mujoco@<commit>", trust_remote_code=True)`.
- **Hugging Face Space vs. Model repo commit mismatch (`RevisionNotFoundError`):** `lerobot/so101-tabletop-mujoco` exists on Hugging Face as both a **model** repo (commit `e68145d8bd793c27fa2c13e31369a616895c5acb`, fetched by `snapshot_download`'s default `repo_type="model"` in [download_scene.py](../download_scene.py)) and a **Space** repo (commit `4f090101b57675e6f97c1c262655b30773d95bf3`). `lerobot`'s EnvHub loader calls `snapshot_download(..., repo_type="space")`, so pinning the model repo's commit SHA fails with `404 RevisionNotFoundError` until updated to the Space SHA (or passed as a local directory via `--local`).
- **Benign deprecation & compiler warnings:** `env.py` still declares `LEROBOT_SIM` (emitting a `FutureWarning` from `lerobot 0.7.1` favoring `sim_settings()`), and `spec.attach(..., prefix="")` emits the same benign MuJoCo 4.1.0 `UserWarning` noted in [01_mujoco_smoke_test](../01_mujoco_smoke_test/README.md).
