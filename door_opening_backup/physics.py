"""Actual MuJoCo dynamics and wrist-mounted RGB-D acquisition.

No latch/door actuator is available to a policy. Scene truth remains inside
the simulator; observations expose images and calibrated robot/camera state.
"""

import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from .geometry import transform
from .model import DEFAULT_SCENE


class PhysicsWorld:
    def __init__(
        self, scene=DEFAULT_SCENE, *, seed=0, width=640, height=480,
        randomize_machine=False, pose="closed_locked", rgbd_source=None,
    ):
        import mujoco

        self.mj = mujoco
        self.scene = Path(scene).resolve()
        spec = mujoco.MjSpec.from_file(str(self.scene))
        # Preserve scene keyframes, remapping their controls after removing the
        # two machine drives. This retains the measured home and free-part poses.
        keep = [i for i, a in enumerate(spec.actuators) if a.name not in ("door_act", "lock_act")]
        for key in spec.keys:
            if len(key.ctrl):
                key.ctrl = np.asarray(key.ctrl)[keep]
        for name in ("door_act", "lock_act"):
            spec.delete(spec.actuator(name))
        wrist = spec.body("arm_wrist_3_link")
        wrist.add_camera(name="wrist_rgbd", pos=[0.07, 0, 0.08], quat=[0, 1, 0, 0], fovy=55.0)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.width, self.height = width, height
        self.renderer = None
        self.rgbd_source = rgbd_source
        self.step_callback = None
        self.release_mechanism = None
        self.wrench = None
        if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_NUMERIC, "pcb_release_settings") >= 0:
            self.release_mechanism = self._scene_helper("pcb_release", "ReleaseMechanism")(
                self.model, self.data
            )
        if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TEXT, "unscrewing_assumptions") >= 0:
            self.wrench = self._scene_helper("wrench_interaction", "WrenchInteraction")(
                self.model, self.data
            )
        self.arm = [
            self.model.joint("arm_" + name).id
            for name in (
                "shoulder_pan_joint",
                "shoulder_lift_joint",
                "elbow_joint",
                "wrist_1_joint",
                "wrist_2_joint",
                "wrist_3_joint",
            )
        ]
        self.qadr = self.model.jnt_qposadr[self.arm]
        # Inspection defaults to the exact measured layout. Optional placement
        # variation moves only the machine, leaving room, bench and loose tools fixed.
        if randomize_machine:
            shift = np.random.default_rng(seed).uniform([-0.04, -0.04, 0], [0.04, 0.04, 0])
            machine_bodies = {
                "machine_rear_frame", "cabinet", "printer_module", "bin",
                "interior_fixed", "door", "sensor_module",
            }
            for body in range(1, self.model.nbody):
                name = self.model.body(body).name
                if self.model.body_parentid[body] != 0 or name not in machine_bodies:
                    continue
                self.model.body_pos[body] += shift
                for joint in range(self.model.njnt):
                    if (self.model.jnt_bodyid[joint] == body
                            and self.model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE):
                        adr = self.model.jnt_qposadr[joint]
                        self.model.qpos0[adr : adr + 3] += shift
                        self.model.key_qpos[:, adr : adr + 3] += shift
        self.reset(pose)

    def _scene_helper(self, name, class_name):
        """Use the source checkout's runtime behavior alongside its XML/assets."""
        path = self.scene.with_name(name + ".py")
        spec = importlib.util.spec_from_file_location("_door_backup_" + name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, class_name)

    def reset(self, pose="closed_locked"):
        """Load a source-scene inspection pose, including controls and constraints."""
        self.mj.mj_resetDataKeyframe(self.model, self.data, self.model.key(pose).id)
        if self.release_mechanism is not None:
            self.release_mechanism.reset()
        if self.wrench is not None:
            self.wrench.reset()
        self.mj.mj_forward(self.model, self.data)

    def step(self, seconds=0.02, *, inspection_action=None, seat=False, robot_twist=False):
        """Advance dynamics with source release gates and socket interaction.

        inspection_action drives demo forces directly, as in view_lab.py;
        robot_twist instead requires the source wrench's grasp/engagement gates.
        Caller-supplied forces are preserved; helper forces last only one step.
        """
        if inspection_action not in (None, "unscrew", "pivot", "lift"):
            raise ValueError("unknown inspection action")
        if inspection_action is not None and self.release_mechanism is None:
            raise ValueError("scene has no PCB release mechanism")
        for _ in range(max(1, round(seconds / self.model.opt.timestep))):
            applied = self.data.qfrc_applied.copy(), self.data.xfrc_applied.copy()
            try:
                self.mj.mj_forward(self.model, self.data)
                if self.release_mechanism is not None:
                    self.release_mechanism.update()
                if self.wrench is not None:
                    self.wrench.update(seat=seat)
                if robot_twist:
                    if self.wrench is None or not self.wrench.command_robot_twist():
                        raise ValueError("socket twist requires a captured grasp and seated engagement")
                elif inspection_action is not None:
                    self.release_mechanism.drive(inspection_action)
                self.mj.mj_step(self.model, self.data)
                if self.release_mechanism is not None:
                    self.release_mechanism.update()
            finally:
                self.data.qfrc_applied[:] = applied[0]
                self.data.xfrc_applied[:] = applied[1]
        if self.step_callback is not None:
            self.step_callback()

    def rgbd(self):
        if self.rgbd_source is not None:
            return self.rgbd_source.capture(self)
        if self.renderer is None:
            self.renderer = self.mj.Renderer(self.model, self.height, self.width)
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera="wrist_rgbd")
        color = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().copy()
        camera = self.model.camera("wrist_rgbd").id
        # MuJoCo camera: +x right, +y up, -z forward. RGB-D optical: right/down/forward.
        optical = self.data.cam_xmat[camera].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        base = self.model.body("arm_base").id
        world_base = transform(self.data.xmat[base].reshape(3, 3), self.data.xpos[base])
        base_camera = np.linalg.inv(world_base) @ transform(optical, self.data.cam_xpos[camera])
        focal = self.height / (2 * np.tan(np.radians(55.0) / 2))
        return dict(
            color=color,
            depth=depth,
            depth_scale=1.0,
            camera_mount="static",
            extrinsics=base_camera.tolist(),
            joints=self.data.qpos[self.qadr].tolist(),
            intrinsics=dict(
                fx=focal, fy=focal, cx=(self.width - 1) / 2, cy=(self.height - 1) / 2, model="none"
            ),
            timestamp=time.time(),
            simulation_time=float(self.data.time),
        )

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
        if self.rgbd_source is not None:
            self.rgbd_source.close()


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Inspect the current v2 workcell or capture wrist RGB-D; no task execution"
    )
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--viewer", action="store_true", help="open the world for inspection")
    parser.add_argument("--open", action="store_true", help="load the open-door scene keyframe")
    parser.add_argument("--hide-walls", action="store_true", help="hide walls in the viewer")
    parser.add_argument("--wrench-physics", action="store_true", help="require socket grasp/seating for U")
    parser.add_argument("--view", choices=("overview", "inside", "top", "gripper"), default="overview")
    parser.add_argument("--randomize-machine", action="store_true", help="vary machine XY by +/-4 cm")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--renderer", choices=("mujoco", "isaac"), default="mujoco")
    parser.add_argument("--isaac-url", default="http://127.0.0.1:8766")
    parser.add_argument("--sensor-settings", type=Path, help="camera calibration/noise JSON")
    parser.add_argument("--clean", action="store_true", help="disable synthetic noise (Isaac only)")
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--step-seconds", type=float, default=0.0, help="physics interval between frames")
    parser.add_argument("--output", type=Path, default=Path("output/physics-frame.npz"))
    args = parser.parse_args()
    if args.frames < 1 or not np.isfinite(args.step_seconds) or args.step_seconds < 0:
        parser.error("frames must be positive and step-seconds finite/nonnegative")
    if args.viewer and args.renderer == "isaac":
        parser.error("--viewer inspects MuJoCo; use Isaac capture without --viewer")
    if args.renderer != "isaac" and (args.sensor_settings or args.clean):
        parser.error("--sensor-settings and --clean require --renderer isaac")
    source = None
    if args.renderer == "isaac":
        from .isaac_bridge import IsaacRGBD
        from .rgbd_sensor import load_config

        camera, noise = load_config(args.sensor_settings)
        if args.clean:
            noise.enabled = False
        source = IsaacRGBD(args.isaac_url, camera=camera, noise=noise)
    world = PhysicsWorld(
        args.scene, seed=args.seed, randomize_machine=args.randomize_machine,
        pose="unlocked_open" if args.open else "closed_locked", rgbd_source=source,
    )
    try:
        if args.viewer:
            view_world(
                world, view=args.view, hide_walls=args.hide_walls,
                wrench_physics=args.wrench_physics,
            )
            return
        args.output.parent.mkdir(parents=True, exist_ok=True)
        for index in range(args.frames):
            if index and args.step_seconds:
                world.step(args.step_seconds)
            frame = world.rgbd()
            output = args.output if args.frames == 1 else args.output.with_name(
                f"{args.output.stem}_{index:06d}.npz"
            )
            meta = {k: v for k, v in frame.items() if k not in ("color", "depth")}
            np.savez_compressed(
                output, color=frame["color"], depth=frame["depth"], meta=json.dumps(meta)
            )
            print(output)
    finally:
        world.close()


def view_world(world, *, view="overview", hide_walls=False, wrench_physics=False):
    """Inspection of the source release sequence; starts paused."""
    import mujoco.viewer

    views = {
        "overview": ((1.1, -.1, .95), 3.7, -100., -25.),
        "inside": ((.75, -.4, 1.35), 1.7, -100., -12.),
        "top": ((1.1, -.1, .1), 4.3, 90., -89.),
        "gripper": (world.data.site("arm_2fg7_tcp").xpos.copy(), .35, -100., -25.),
    }
    state = {
        "pose": None, "walls": not hide_walls, "running": False,
        "action": None, "seat": False, "grasp": False,
    }

    def key_callback(code):
        if code in (ord("O"), ord("C")):
            state["pose"] = "unlocked_open" if code == ord("O") else "closed_locked"
        elif code == ord("R"):
            state["walls"] = not state["walls"]
        elif code == 32:
            state["running"] = not state["running"]
        elif code in (ord("U"), ord("P"), ord("L")):
            state["action"] = {ord("U"): "unscrew", ord("P"): "pivot", ord("L"): "lift"}[code]
            state["running"] = True
        elif code == ord("G") and wrench_physics:
            state["grasp"] = True
        elif code == ord("E") and wrench_physics:
            state["seat"] = not state["seat"]
            state["running"] = state["seat"]

    print("Starts paused. O/C: open/closed | R: walls | SPACE: physics | U/P/L: unscrew/tilt/lift.")
    print("U/P/L use inspection forces; each stage pauses automatically. O/C reset the mechanism.")
    if wrench_physics:
        world.model.opt.timestep = .0005
        world.model.opt.iterations = 80
        for geom_id in range(world.model.ngeom):
            if world.model.body(world.model.geom_bodyid[geom_id]).name in (
                "ks_tools_10mm_extension", "unscrew_nut",
            ):
                world.model.geom_solref[geom_id] = [.001, 1]
                world.model.geom_solimp[geom_id] = [.9999, .9999, .0001, .5, 2]
        print("Socket mode: G capture/release nearby grasp, E seat; U requires grasp and engagement.")
    with mujoco.viewer.launch_passive(world.model, world.data, key_callback=key_callback) as viewer:
        with viewer.lock():
            lookat, distance, azimuth, elevation = views[view]
            viewer.cam.lookat[:] = lookat
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = distance, azimuth, elevation
        while viewer.is_running():
            start = time.monotonic()
            if state["pose"] is not None:
                world.reset(state["pose"])
                state["pose"] = None
                state.update(running=False, action=None, seat=False, grasp=False)
            if state["grasp"] and world.wrench is not None:
                state["grasp"] = False
                if world.data.eq_active[world.wrench.weld]:
                    world.wrench.release()
                    print("Wrench released")
                else:
                    print("Grasp captured" if world.wrench.grasp() else "Grasp blocked: align tool and jaws")
            if state["running"]:
                mechanism = world.release_mechanism
                previous = mechanism.stage if mechanism is not None else None
                action = state["action"]
                blocked = (
                    action is not None and mechanism is None
                    or action == "pivot" and previous != "pivot_allowed"
                    or action == "lift" and previous != "lift_allowed"
                )
                if blocked:
                    print("Blocked: unscrew, then tilt to 45 degrees, then lift.")
                    state.update(running=False, action=None)
                else:
                    try:
                        world.step(
                            world.model.opt.timestep, inspection_action=action, seat=state["seat"],
                            robot_twist=wrench_physics and action == "unscrew",
                        )
                    except ValueError as error:
                        print(error)
                        state.update(running=False, action=None)
                    if mechanism is not None and mechanism.stage != previous:
                        print("PCB:", mechanism.stage)
                        state.update(running=False, action=None)
            with viewer.lock():
                viewer.opt.geomgroup[1] = int(state["walls"])
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = 0
            viewer.sync()
            period = world.model.opt.timestep if state["running"] else 1 / 30
            time.sleep(max(0, period - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
