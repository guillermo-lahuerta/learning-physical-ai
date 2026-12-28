# Simulator & Pipeline Setup

Stage 2 starter scripts and notes for verifying the virtual **SO-101** simulator (`lerobot/so101-tabletop-mujoco`), virtual cameras, joint/action unit conventions, and Google Colab GPU + Drive checkpointing before starting Stage 3 training experiments.

## Setup

This repository uses [`uv`](https://docs.astral.sh/uv/) for Python environment management (Python 3.12).

1. **Install dependencies** (from the repo root):

   ```bash
   uv sync
   ```

2. **Download the shared tabletop scene** (gitignored under `sim_setup/assets/`):

   ```bash
   uv run python sim_setup/download_scene.py
   ```

3. **Run a setup script:**

   ```bash
   # Headless run
   uv run python sim_setup/01_mujoco_smoke_test/smoke_test.py

   # Interactive 3D viewer (macOS requires mjpython; Linux/Windows can use python)
   uv run mjpython sim_setup/01_mujoco_smoke_test/smoke_test.py --viewer
   ```

> **macOS note:** `mujoco.viewer.launch_passive` requires running via `mjpython` (bundled with the `mujoco` package) so macOS runs the GUI loop on the main thread. On headless Linux/Colab, set `MUJOCO_GL=egl`.

## Tasks

| Task | Topic | Notes & Code |
| :--- | :--- | :--- |
| 01 | Local MuJoCo + SO-101 smoke test (load, inspect, step, reset, MJCF tags) | [01_mujoco_smoke_test](01_mujoco_smoke_test/) |
