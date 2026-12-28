"""Inspect virtual cameras, observation formats, and joint/action units in LeRobot's SO-101 sim.

Run with the pinned Hugging Face EnvHub Space snapshot (default):
    uv run python sim_setup/02_lerobot_env_check/inspect_env.py

Run offline using the local asset copy downloaded by sim_setup/download_scene.py:
    uv run python sim_setup/02_lerobot_env_check/inspect_env.py --local

Also include the optional overhead `top` camera:
    uv run python sim_setup/02_lerobot_env_check/inspect_env.py --include-top
"""

import argparse
from pathlib import Path

import numpy as np
from lerobot.envs import HubEnvConfig, descriptor_features, make_env, prepare_canonical_observation
from PIL import Image, ImageDraw

# EnvHub loads repo_type="space", whose commits differ from the model repo snapshot.
DEFAULT_HUB_PATH = "lerobot/so101-tabletop-mujoco@4f090101b57675e6f97c1c262655b30773d95bf3"
LOCAL_ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets" / "so101-tabletop-mujoco"
OUTPUT_DIR = Path(__file__).resolve().parent / "assets"


def save_frame(frame: np.ndarray, path: Path) -> None:
    """Save an (H, W, 3) uint8 RGB frame to PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame, mode="RGB").save(path)


def save_contact_sheet(rows: list[tuple[str, dict[str, np.ndarray]]], path: Path) -> None:
    """Arrange camera frames across rows (each row = one sim state, columns = cameras) into one PNG."""
    cam_names = list(rows[0][1].keys())
    h, w, _ = next(iter(rows[0][1].values())).shape
    pad, banner_h = 12, 34

    sheet_w = pad + len(cam_names) * (w + pad)
    sheet_h = pad + len(rows) * (banner_h + h + pad)
    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(24, 24, 28))
    draw = ImageDraw.Draw(sheet)

    for row_idx, (label, frames) in enumerate(rows):
        y0 = pad + row_idx * (banner_h + h + pad)
        for col_idx, cam in enumerate(cam_names):
            x0 = pad + col_idx * (w + pad)
            draw.text((x0 + 6, y0 + 8), f"{label}  |  {cam} ({h}x{w} RGB)", fill=(235, 235, 235))
            sheet.paste(Image.fromarray(frames[cam], mode="RGB"), (x0, y0 + banner_h))

    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def extract_camera_frames(obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Pull single-env (H, W, 3) frames from canonical `observation.images.<name>` keys."""
    prefix = "observation.images."
    return {k.removeprefix(prefix): v[0] for k, v in obs.items() if k.startswith(prefix)}


def inspect_descriptor_and_observations(env, obs: dict[str, np.ndarray], info: dict) -> None:
    """Print EnvDescriptor metadata, raw env observation arrays, and LeRobot policy tensors."""
    desc = env.descriptor
    print("=== EnvDescriptor ===")
    print(
        f"sim_type={desc.sim_type}  robot_type={desc.robot_type}  "
        f"control_mode={desc.control_mode}  fps={desc.fps}  max_steps={desc.max_episode_steps}"
    )
    print(f"semantics={desc.semantics}")
    print(f"task={info['task'][0]!r}")
    print(f"state_names={list(desc.action_feature.names)}")

    print("\n=== Dataset / Policy Feature Specs (descriptor_features) ===")
    for name, feat in descriptor_features(desc).items():
        print(f"  {name:<26} type={feat.type.value:<6} shape={feat.shape}")

    print("\n=== Raw Env Observations (from env.reset) ===")
    for name, arr in obs.items():
        extra = ""
        if arr.ndim == 4 and arr.shape[-1] == 3:
            rgb_mean = arr[0].mean(axis=(0, 1))
            extra = f"  channel_means(R,G,B)=({rgb_mean[0]:.1f}, {rgb_mean[1]:.1f}, {rgb_mean[2]:.1f})"
        print(
            f"  {name:<26} shape={str(arr.shape):<18} dtype={str(arr.dtype):<8} "
            f"range=[{arr.min():.3f}, {arr.max():.3f}]{extra}"
        )

    tensors = prepare_canonical_observation(obs)
    print("\n=== Policy-Ready Tensors (prepare_canonical_observation) ===")
    for name, t in tensors.items():
        print(
            f"  {name:<26} shape={str(tuple(t.shape)):<18} dtype={str(t.dtype):<14} "
            f"range=[{t.min().item():.3f}, {t.max().item():.3f}]"
        )


def inspect_joint_and_action_units(env, obs: dict[str, np.ndarray]) -> None:
    """Compare LeRobot observation.state against raw MuJoCo qpos/ctrl in radians."""
    world = env._envs[0]._world
    state = obs["observation.state"][0]
    qpos_rad = world.data.qpos[world.qadr]
    ctrl_rad = world.data.ctrl[world.actuators]
    names = env.descriptor.action_feature.names

    print("\n=== Joint Units: LeRobot State vs. Raw MuJoCo (radians) ===")
    print(
        f"{'joint':<18} {'state':>9} {'unit':<6} {'qpos(rad)':>10} {'ctrl(rad)':>10} "
        f"{'ctrlrange(rad)':>18} {'ctrlrange(lerobot)':>20}"
    )
    max_err = 0.0
    for i, name in enumerate(names):
        lo, hi = world.lo[i], world.hi[i]
        if i < 5:
            expected = np.rad2deg(qpos_rad[i])
            unit = "deg"
            lr_rng = f"[{np.rad2deg(lo):+6.1f}, {np.rad2deg(hi):+6.1f}]"
        else:
            expected = (qpos_rad[i] - lo) / (hi - lo) * 100.0
            unit = "0-100"
            lr_rng = f"[{0.0:+6.1f}, {100.0:+6.1f}]"
        max_err = max(max_err, abs(float(state[i] - expected)))
        print(
            f"{name:<18} {state[i]:>9.3f} {unit:<6} {qpos_rad[i]:>+10.4f} {ctrl_rad[i]:>+10.4f} "
            f"[{lo:>+7.4f}, {hi:>+7.4f}]   {lr_rng:>20}"
        )
    print(f"Max conversion discrepancy (state vs. formula from qpos): {max_err:.2e}")

    # Verify gripper affine mapping and out-of-range clipping explicitly
    grip_samples = [(-20.0, "below 0 (clipped)"), (0.0, "closed"), (50.0, "half"), (100.0, "open"), (150.0, "above 100 (clipped)")]
    print("\n=== Gripper Scale & Clipping Check (to_ctrl) ===")
    base = np.zeros(6, dtype=np.float32)
    for val, note in grip_samples:
        base[5] = val
        rad = float(world.to_ctrl(base)[5])
        print(f"  action gripper={val:>6.1f}  ->  ctrl={rad:>+7.4f} rad ({np.rad2deg(rad):>+6.1f} deg)  [{note}]")


def run_motion_and_randomization_checks(env, obs_reset: dict[str, np.ndarray], seed: int) -> list[tuple[str, dict[str, np.ndarray]]]:
    """Step two clean position targets (pan + open gripper, then close gripper) and check seed jitter."""
    world = env._envs[0]._world
    s0 = obs_reset["observation.state"][0].copy()
    frames_rows: list[tuple[str, dict[str, np.ndarray]]] = [(f"reset (seed={seed})", extract_camera_frames(obs_reset))]

    # 1. Pan shoulder +25 deg and open gripper to 90 (hold for 1.0 s = 30 steps at 30 fps)
    target_open = s0.copy()
    target_open[0] = np.clip(s0[0] + 25.0, -100.0, 100.0)
    target_open[5] = 90.0
    for _ in range(30):
        obs_open, reward, terminated, truncated, info = env.step(target_open[None, :])
    frames_rows.append(("pan +25 deg, gripper=90", extract_camera_frames(obs_open)))

    # 2. Keep pan and close gripper to 5 (hold for 1.0 s = 30 steps)
    target_closed = target_open.copy()
    target_closed[5] = 5.0
    for _ in range(30):
        obs_closed, reward, terminated, truncated, info = env.step(target_closed[None, :])
    frames_rows.append(("pan +25 deg, gripper=5", extract_camera_frames(obs_closed)))

    print("\n=== Closed-Loop Action Tracking Check (30 steps = 1.0 s each at 30 fps) ===")
    print(f"  start state:          {np.array2string(s0, precision=2, suppress_small=True)}")
    print(f"  cmd (pan+25, grip90): {np.array2string(target_open, precision=2, suppress_small=True)}")
    print(f"  reached state:        {np.array2string(obs_open['observation.state'][0], precision=2, suppress_small=True)}")
    print(f"  cmd (grip=5):         {np.array2string(target_closed, precision=2, suppress_small=True)}")
    print(f"  reached state:        {np.array2string(obs_closed['observation.state'][0], precision=2, suppress_small=True)}")
    print(f"  reward={reward[0]:.2f}  terminated={bool(terminated[0])}  truncated={bool(truncated[0])}")

    # 3. Verify seeded reset randomization (joints + front camera jitter + cube placement)
    front_cam_id = world.model.camera("front").id
    cam_pos_a = world.model.cam_pos[front_cam_id].copy()
    obs_other, _ = env.reset(seed=seed + 1)
    cam_pos_b = world.model.cam_pos[front_cam_id].copy()
    px_diff = np.abs(
        obs_reset["observation.images.front"][0].astype(np.int16)
        - obs_other["observation.images.front"][0].astype(np.int16)
    ).mean()
    joint_diff = np.abs(obs_reset["observation.state"][0] - obs_other["observation.state"][0]).max()
    print(f"\n=== Reset Randomization Check (seed={seed} vs. seed={seed + 1}) ===")
    print(f"  front cam pos delta (m): {np.array2string(cam_pos_b - cam_pos_a, precision=4)}")
    print(f"  max joint reset delta:   {joint_diff:.3f} (deg / 0-100)")
    print(f"  front mean pixel diff:   {px_diff:.2f} / 255")

    return frames_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect LeRobot SO-101 cameras and joint/action units")
    parser.add_argument("--hub-path", default=DEFAULT_HUB_PATH, help="EnvHub Space URI@commit or local directory")
    parser.add_argument("--local", action="store_true", help="Load from local sim_setup/assets/so101-tabletop-mujoco")
    parser.add_argument("--include-top", action="store_true", help="Also render the scene's overhead `top` camera")
    parser.add_argument("--seed", type=int, default=42, help="Reset RNG seed")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Where to save rendered PNG frames")
    args = parser.parse_args()

    hub_path = str(LOCAL_ASSETS_DIR) if args.local else args.hub_path
    make_env_kwargs = {}
    if args.include_top:
        make_env_kwargs["cameras"] = {"front": "front", "wrist": "wrist_cam", "top": "top"}

    cfg = HubEnvConfig(hub_path=hub_path, trust_remote_code=True, make_env_kwargs=make_env_kwargs)
    envs = make_env(cfg, n_envs=1)
    env = envs["so101_tabletop"][0]

    try:
        obs, info = env.reset(seed=args.seed)
        inspect_descriptor_and_observations(env, obs, info)
        inspect_joint_and_action_units(env, obs)
        rows = run_motion_and_randomization_checks(env, obs, args.seed)

        # Save individual reset frames + one combined contact sheet across states
        for cam_name, frame in rows[0][1].items():
            save_frame(frame, args.output_dir / f"reset_{cam_name}.png")
        sheet_path = args.output_dir / "cameras_overview.png"
        save_contact_sheet(rows, sheet_path)

        print(f"\nSaved frames to {args.output_dir}:")
        for cam_name in rows[0][1]:
            print(f"  - {args.output_dir / f'reset_{cam_name}.png'}")
        print(f"  - {sheet_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
