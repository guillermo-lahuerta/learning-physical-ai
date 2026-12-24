"""Minimal MuJoCo + SO-101 smoke test (load, inspect, step, reset, view).

Run headless inspection (clean reset):
    uv run python robotics_mechanics/01_mujoco_smoke_test/smoke_test.py

Compare with raw XML spawn (overlapping cubes + zero arm pose):
    uv run python robotics_mechanics/01_mujoco_smoke_test/smoke_test.py --raw

MJCF experiment (red cube collision off, blue cube fixed in mid-air via MjSpec):
    uv run python robotics_mechanics/01_mujoco_smoke_test/smoke_test.py --exp

Run with interactive viewer (must use mjpython on macOS; add --paused to step with Right arrow):
    uv run mjpython robotics_mechanics/01_mujoco_smoke_test/smoke_test.py --viewer
    uv run mjpython robotics_mechanics/01_mujoco_smoke_test/smoke_test.py --raw --viewer --paused
"""

import argparse
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets" / "so101-tabletop-mujoco"
DEFAULT_SCENE = ASSETS_DIR / "so101_tabletop.xml"
ARM_XML = ASSETS_DIR / "robotstudio_so101" / "so101.xml"

# Clean 2x2 grid on the table (z = half cube height = 0.015 m), clear of the green box at y = +0.125
CUBE_START_POS = {
    "red_cube": (0.20, -0.09, 0.015),
    "green_cube": (0.20, -0.03, 0.015),
    "blue_cube": (0.26, -0.09, 0.015),
    "yellow_cube": (0.26, -0.03, 0.015),
}

# Folded-above-table home posture in MuJoCo radians (matching env.py's HOME degrees + ~30% open gripper)
ARM_HOME_QPOS = {
    "shoulder_pan": 0.0,
    "shoulder_lift": np.deg2rad(-60.0),
    "elbow_flex": np.deg2rad(60.0),
    "wrist_flex": np.deg2rad(35.0),
    "wrist_roll": 0.0,
    "gripper": 0.40,
}

JOINT_TYPES = {
    mujoco.mjtJoint.mjJNT_FREE: "free",
    mujoco.mjtJoint.mjJNT_BALL: "ball",
    mujoco.mjtJoint.mjJNT_SLIDE: "slide",
    mujoco.mjtJoint.mjJNT_HINGE: "hinge",
}
JOINT_QPOS_DIM = {
    mujoco.mjtJoint.mjJNT_FREE: 7,
    mujoco.mjtJoint.mjJNT_BALL: 4,
    mujoco.mjtJoint.mjJNT_SLIDE: 1,
    mujoco.mjtJoint.mjJNT_HINGE: 1,
}


def apply_mjcf_experiment(spec: mujoco.MjSpec) -> None:
    """Edit the scene spec in code (same as hand-editing the XML) to see how MJCF tags behave."""
    # Collision off: contype=0 / conaffinity=0 -> red cube falls through table and floor
    red_geom = spec.body("red_cube").geoms[0]
    red_geom.contype = 0
    red_geom.conaffinity = 0

    # Fixed body: delete <freejoint/> -> blue cube is welded to world, frozen in mid-air
    blue = spec.body("blue_cube")
    spec.delete(blue.joints[0])
    blue.pos = [0.26, -0.09, 0.12]


def load_model(scene_path: Path, arm_path: Path = ARM_XML, exp: bool = False) -> mujoco.MjModel:
    """Attach the SO-101 arm onto so101_mount via MjSpec and compile MjModel."""
    missing = [p for p in (scene_path, arm_path) if not p.exists()]
    if missing:
        missing_list = "\n  ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Scene assets not found:\n  {missing_list}\n"
            "Download them first with: uv run python robotics_mechanics/download_scene.py"
        )

    spec = mujoco.MjSpec.from_file(str(scene_path))
    arm = mujoco.MjSpec.from_file(str(arm_path))

    # attach() does not inherit child options, so use the arm's unless the scene sets its own <option>
    if ET.parse(scene_path).getroot().find("option") is None:
        for attr in dir(arm.option):
            if not attr.startswith("_"):
                setattr(spec.option, attr, getattr(arm.option, attr))

    if exp:
        apply_mjcf_experiment(spec)

    spec.attach(arm, site="so101_mount", prefix="")
    return spec.compile()


def reset_scene(model: mujoco.MjModel, data: mujoco.MjData, raw: bool = False) -> None:
    """Reset simulation state; unless raw=True, space out cubes and hold arm at home pose."""
    mujoco.mj_resetData(model, data)

    if not raw:
        # Place each free-floating cube at a non-overlapping table pose (skip cubes made fixed in the XML)
        for name, xyz in CUBE_START_POS.items():
            body = model.body(name)
            if body.jntnum[0] != 1:
                continue  # fixed body (jntadr = -1): nothing to place
            jid = int(body.jntadr[0])
            if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                data.joint(jid).qpos[:] = [*xyz, 1.0, 0.0, 0.0, 0.0]  # [x, y, z, qw, qx, qy, qz]

        # Set arm joints AND matching actuator ctrl targets (otherwise kp=998 servos snap back to 0)
        for jname, target in ARM_HOME_QPOS.items():
            data.joint(jname).qpos = target
            data.actuator(jname).ctrl = target

    mujoco.mj_forward(model, data)


def inspect_model(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Print physics options, dimensions, bodies, joints, and actuators."""
    integrator = mujoco.mjtIntegrator(model.opt.integrator).name
    print("=== Physics Options ===")
    print(
        f"timestep={model.opt.timestep:.4f}s ({1 / model.opt.timestep:.0f} Hz)  "
        f"integrator={integrator}  gravity={model.opt.gravity.tolist()}"
    )

    print("\n=== Dimensions ===")
    print(
        f"nbody={model.nbody}  njnt={model.njnt}  nq={model.nq}  nv={model.nv}  "
        f"nu={model.nu}  ngeom={model.ngeom}  ncam={model.ncam}"
    )
    print("(Note: each freejoint uses 7 qpos [x,y,z, qw,qx,qy,qz] vs 6 qvel [lin, ang])")

    print("\n=== Bodies ===")
    print(f"{'id':>2}  {'name':<24}  {'parent':<22}  {'mass (kg)':>9}")
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or f"<body_{i}>"
        parent = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.body_parentid[i]) or "-"
        print(f"{i:>2}  {name:<24}  {parent:<22}  {model.body_mass[i]:>9.4f}")

    print("\n=== Joints & Current qpos ===")
    print(f"{'id':>2}  {'name':<16}  {'body':<20}  {'type':<5}  {'qpos idx':<8}  {'range':<17}  qpos")
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or f"<unnamed_{i}>"
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.jnt_bodyid[i]) or "-"
        jtype = mujoco.mjtJoint(model.jnt_type[i])
        adr = model.jnt_qposadr[i]
        dim = JOINT_QPOS_DIM[jtype]
        qslice = f"{adr}:{adr + dim}" if dim > 1 else f"{adr}"
        rng = f"[{model.jnt_range[i, 0]:+.2f}, {model.jnt_range[i, 1]:+.2f}]" if model.jnt_limited[i] else "unlimited"
        qvals = np.array2string(data.qpos[adr : adr + dim], precision=3, suppress_small=True)
        print(f"{i:>2}  {name:<16}  {body:<20}  {JOINT_TYPES[jtype]:<5}  {qslice:<8}  {rng:<17}  {qvals}")

    print("\n=== Actuators ===")
    print(f"{'id':>2}  {'name':<16}  {'joint':<16}  {'ctrlrange':<17}  {'kp':>7}  forcerange (Nm)")
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"<act_{i}>"
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[i, 0]) or "-"
        lo, hi = model.actuator_ctrlrange[i]
        kp = model.actuator_gainprm[i, 0]
        flo, fhi = model.actuator_forcerange[i]
        print(f"{i:>2}  {name:<16}  {jname:<16}  [{lo:+.2f}, {hi:+.2f}]   {kp:>7.2f}  [{flo:+.2f}, {fhi:+.2f}]")


def print_state(model: mujoco.MjModel, data: mujoco.MjData, label: str) -> None:
    """Print cube world-frame positions, arm joint angles, and active contact count."""
    arm_q = [data.qpos[model.joint(j).qposadr[0]] for j in ARM_HOME_QPOS]
    print(f"\n[{label}] t={data.time:.3f}s  ncon={data.ncon}")
    for name in CUBE_START_POS:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            x, y, z = data.xpos[bid]
            motion = "free" if model.body_jntnum[bid] > 0 else "fixed"
            gid = model.body_geomadr[bid]
            coll = f"contype={model.geom_contype[gid]} conaffinity={model.geom_conaffinity[gid]}"
            print(f"  {name:<12} ({motion:<5}, {coll})  xpos=({x:+.4f}, {y:+.4f}, {z:+.4f})")
    print(f"  arm qpos (rad): {np.array2string(np.array(arm_q), precision=3, suppress_small=True)}")
    print(f"  arm ctrl (rad): {np.array2string(data.ctrl, precision=3, suppress_small=True)}")


def run_headless_check(model: mujoco.MjModel, data: mujoco.MjData, raw: bool, steps: int = 200) -> None:
    """Verify reset -> step -> reset lifecycle headlessly."""
    reset_scene(model, data, raw=raw)
    qpos_initial = data.qpos.copy()
    print_state(model, data, "after reset")

    for _ in range(steps):
        mujoco.mj_step(model, data)
    print_state(model, data, f"after {steps} steps")

    reset_scene(model, data, raw=raw)
    restored = np.allclose(data.qpos, qpos_initial)
    print(f"\nReset restored initial qpos: {restored} (t={data.time:.3f}s)")


def run_viewer(model: mujoco.MjModel, data: mujoco.MjData, raw: bool, paused: bool = False) -> None:
    """Launch MuJoCo passive viewer with pause/single-step/reset keys (requires mjpython on macOS)."""
    KEY_SPACE, KEY_BACKSPACE, KEY_RIGHT = 32, 259, 262  # GLFW key codes
    state = {"paused": paused, "toggle": False, "steps": 0, "reset": False}

    def on_key(keycode: int) -> None:
        if keycode == KEY_SPACE:
            state["toggle"] = True
        elif keycode == KEY_RIGHT:
            state["steps"] += 1
        elif keycode == KEY_BACKSPACE:
            state["reset"] = True

    reset_scene(model, data, raw=raw)
    print(
        "\nLaunching passive viewer "
        "(Space=pause/play, Right=step 1 tick, Backspace=reset, Ctrl+right-drag=perturb)..."
    )
    if paused:
        print(f"[viewer] paused at t={data.time:.3f}s (press Right to step 1 tick, Space to play)")

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        while viewer.is_running():
            step_start = time.perf_counter()

            if state["toggle"]:
                state["toggle"] = False
                state["paused"] = not state["paused"]
                print(f"[viewer] {'paused' if state['paused'] else 'running'} (t={data.time:.3f}s)")

            if state["reset"]:
                state["reset"] = False
                state["steps"] = 0
                with viewer.lock():
                    reset_scene(model, data, raw=raw)
                print(f"[viewer] reset (t={data.time:.3f}s, {'paused' if state['paused'] else 'running'})")
            elif state["steps"] > 0:
                state["paused"] = True
                state["steps"] -= 1
                with viewer.lock():
                    mujoco.mj_step(model, data)
                print(f"[viewer] step -> t={data.time:.3f}s  ncon={data.ncon}")
            elif not state["paused"]:
                with viewer.lock():
                    mujoco.mj_step(model, data)

            viewer.sync()
            sleep = model.opt.timestep - (time.perf_counter() - step_start)
            if sleep > 0:
                time.sleep(sleep)


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal MuJoCo + SO-101 smoke test")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE, help="Path to tabletop MJCF XML")
    parser.add_argument("--raw", action="store_true", help="Skip clean reset (use raw XML initial poses)")
    parser.add_argument("--exp", action="store_true", help="Apply MJCF experiment (red collision off, blue fixed)")
    parser.add_argument("--viewer", action="store_true", help="Launch passive viewer (use mjpython on macOS)")
    parser.add_argument("--paused", action="store_true", help="Start viewer paused at t=0 (Right=step, Space=play)")
    args = parser.parse_args()

    model = load_model(args.scene, exp=args.exp)
    data = mujoco.MjData(model)
    reset_scene(model, data, raw=args.raw)

    inspect_model(model, data)
    run_headless_check(model, data, raw=args.raw)

    if args.viewer:
        run_viewer(model, data, raw=args.raw, paused=args.paused)


if __name__ == "__main__":
    main()
