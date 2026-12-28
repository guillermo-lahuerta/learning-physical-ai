# Simulator & Pipeline Setup

Starter scripts and notes for verifying the virtual **SO-101** simulator (`lerobot/so101-tabletop-mujoco`), virtual cameras, joint/action unit conventions, and Google Colab GPU + Drive checkpointing before running training experiments.

## Setup

This repository uses [`uv`](https://docs.astral.sh/uv/) for Python environment management (Python 3.12).

1. **Install dependencies** (from the repo root):

   ```bash
   uv sync
   ```

2. **Download the shared tabletop scene** (needed for `01_mujoco_smoke_test` and `--local` runs; gitignored under `sim_setup/assets/`):

   ```bash
   uv run python sim_setup/download_scene.py
   ```

   *(Note: `02_lerobot_env_check` downloads the pinned EnvHub **Space** snapshot automatically into your Hugging Face cache via LeRobot.)*

3. **Run a setup script:**

   ```bash
   # Local MuJoCo smoke test (headless)
   uv run python sim_setup/01_mujoco_smoke_test/smoke_test.py

   # Local MuJoCo smoke test (interactive 3D viewer; macOS requires mjpython)
   uv run mjpython sim_setup/01_mujoco_smoke_test/smoke_test.py --viewer

   # LeRobot EnvHub virtual cameras & joint-unit check (saves PNGs to sim_setup/02_lerobot_env_check/assets/)
   uv run python sim_setup/02_lerobot_env_check/inspect_env.py
   ```

> **macOS / headless note:** `mujoco.viewer.launch_passive` requires running via `mjpython` (bundled with the `mujoco` package) so macOS runs the GUI loop on the main thread. Offscreen camera rendering (`mujoco.Renderer`, used by `02_lerobot_env_check`) runs with regular `python` on macOS; on headless Linux/Colab, set `MUJOCO_GL=egl`.

## Contents

| # | Topic | Notes & Code |
| :--- | :--- | :--- |
| 01 | Local MuJoCo + SO-101 smoke test (load, inspect, step, reset, MJCF tags) | [01_mujoco_smoke_test](01_mujoco_smoke_test/) |
| 02 | Virtual cameras & joint/action unit check in LeRobot (`make_env`, RGB renders, degrees vs. radians) | [02_lerobot_env_check](02_lerobot_env_check/) |
