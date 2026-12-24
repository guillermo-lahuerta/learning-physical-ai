# Robotics Mechanics

Hands-on local MuJoCo exercises using the **SO-101** robot arm (`lerobot/so101-tabletop-mujoco`) to build intuition for simulation models, joint control, kinematics, and contacts.

## Setup

This repository uses [`uv`](https://docs.astral.sh/uv/) for Python environment management (Python 3.12).

1. **Install dependencies** (from the repo root):

   ```bash
   uv sync
   ```

2. **Download the shared tabletop scene** (gitignored under `robotics_mechanics/assets/`):

   ```bash
   uv run python robotics_mechanics/download_scene.py
   ```

3. **Run an exercise script:**

   ```bash
   # Headless run
   uv run python robotics_mechanics/01_mujoco_smoke_test/smoke_test.py

   # Interactive 3D viewer (macOS requires mjpython; Linux/Windows can use python)
   uv run mjpython robotics_mechanics/01_mujoco_smoke_test/smoke_test.py --viewer
   ```

> **macOS note:** `mujoco.viewer.launch_passive` requires running via `mjpython` (bundled with the `mujoco` package) so macOS runs the GUI loop on the main thread.

## Exercises

| Exercise | Topic | Notes & Code |
| :--- | :--- | :--- |
| 01 | Local MuJoCo + SO-101 smoke test (load, inspect, step, reset, MJCF tags) | [01_mujoco_smoke_test](01_mujoco_smoke_test/) |
