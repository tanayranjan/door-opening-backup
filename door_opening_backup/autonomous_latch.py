"""Simulation-only latch controller using the exact dataset perception pipeline.

This is a physical contact experiment, not the old synthetic demo. Success is
an image-derived latch rotation; no door/latch state or actuator drives policy.
"""

import argparse
import json
import time
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .geometry import checked_transform, rotation, transform
from .latch_dataset import atomic_json
from .latch_perception import LatchCalibration, LatchPerception
from .perception import PerceptionError


@dataclass
class LatchRunSettings:
    observation_joints: list | None = None
    contact_rotation_base: list | None = None
    approach_direction_base: list | None = None
    approach_distance_m: float = .03
    angle_step_deg: float = 2.
    goal_angle_deg: float = 80.
    max_steps: int = 100
    force_limit_n: float = 15.
    observation_mode: str = "precontact_and_after"
    finger_gap_mm: float = 38.
    lower_finger: str = "right"
    return_to_observation: bool = True

    def __post_init__(self):
        numbers = [self.approach_distance_m, self.angle_step_deg, self.goal_angle_deg,
                   self.max_steps, self.force_limit_n]
        if (not np.isfinite(numbers).all() or min(numbers) <= 0
                or self.angle_step_deg > 3 or self.goal_angle_deg > 90
                or type(self.max_steps) is not int):
            raise ValueError("invalid latch run limits")
        if self.observation_mode not in ("continuous", "precontact_and_after"):
            raise ValueError("invalid observation mode")
        if not np.isfinite(self.finger_gap_mm) or not 0 <= self.finger_gap_mm <= 38:
            raise ValueError("invalid finger gap")
        if self.lower_finger not in ("left", "right") or type(self.return_to_observation) is not bool:
            raise ValueError("invalid finger/return configuration")
        if self.observation_joints is not None:
            a = np.asarray(self.observation_joints, float)
            if a.shape != (6,) or not np.isfinite(a).all():
                raise ValueError("invalid observation joints")
        if self.contact_rotation_base is not None:
            checked_transform(transform(self.contact_rotation_base))
        if self.approach_direction_base is not None:
            a = np.asarray(self.approach_direction_base, float)
            if a.shape != (3,) or not np.isfinite(a).all() or np.linalg.norm(a) < 1e-6:
                raise ValueError("invalid approach direction")


class AutonomousLatch:
    """The only perception dependency is LatchPerception.observe()."""

    def __init__(self, backend, perception, settings=None, reviewer=None):
        self.backend, self.perception = backend, perception
        self.settings = settings or LatchRunSettings()
        self.events = []
        self.reviewer = reviewer
        self.last_frame = None
        self.last_observation = None

    def stage(self, name, plan, execute):
        plan = dict(plan, observation_mode=self.settings.observation_mode,
                    image_note="Last acquired observation, not a live image during this movement")
        self.events.append(dict(kind="stage", name=name, plan=plan))
        if self.reviewer is None:
            return execute()  # Programmatic simulation/tests; CLI supplies terminal gates.
        return self.reviewer.perform(name, plan, execute, frame=self.last_frame,
                                     observation=self.last_observation)

    def observe(self):
        self.last_frame = self.backend.rgbd()
        self.last_observation = None
        try:
            observation = self.perception.observe(self.last_frame)
            self.last_observation = observation
            if observation.metric_error or observation.contact_base_m is None:
                raise PerceptionError("metric latch localization unavailable: "+str(observation.metric_error))
            if observation.angle_rad is None:
                raise PerceptionError("autonomy needs calibrated pivot/axis/closed contact vector")
            if not -.1 <= observation.angle_rad <= np.radians(95):
                raise PerceptionError("observed latch angle outside physical range")
        except PerceptionError as error:
            self.events.append(dict(kind="observation_rejected", reason=str(error)))
            if self.reviewer is not None:
                self.reviewer.preview.publish("Observation rejected — no pose assumed",
                                              {"reason": str(error)}, self.last_frame,
                                              self.last_observation)
            raise
        self.events.append(dict(kind="observation", **observation.report()))
        return observation

    def run(self):
        c, s, b = self.perception.calibration, self.settings, self.backend
        try:
            if (c.finger_contact_flange_m is None or c.pivot_base_m is None
                    or c.opening_axis_base is None or c.closed_contact_vector_base_m is None):
                raise ValueError("supply the simulation contact/pivot calibration before motion")
            if s.contact_rotation_base is None or s.approach_direction_base is None:
                raise ValueError("configure contact orientation and approach direction before motion")
            geometry = b.validate_contact_setup(s, c)
            self.events.append(dict(kind="contact_geometry", **geometry))
            if s.observation_joints is not None:
                self.stage("MOVE_TO_OBSERVATION_POSE", {"joints": s.observation_joints},
                           lambda: b.move_joints(s.observation_joints))
            self.stage("SET_OPEN_JAW_GAP", {"physical_gap_mm": s.finger_gap_mm,
                                           "lower_finger": s.lower_finger},
                       lambda: b.set_gripper_gap(s.finger_gap_mm))
            initial = self.observe()
            if initial.angle_rad > np.radians(8):
                raise PerceptionError("start from a visually verified closed latch")
            axis = np.asarray(c.opening_axis_base, float)
            axis /= np.linalg.norm(axis)
            pivot, finger = np.asarray(c.pivot_base_m), np.asarray(c.finger_contact_flange_m)
            direction = np.asarray(s.approach_direction_base, float)
            direction /= np.linalg.norm(direction)
            orient = np.asarray(s.contact_rotation_base, float)
            point = np.asarray(initial.contact_base_m)
            target = transform(orient, point-orient @ finger)
            staging = target.copy()
            staging[:3, 3] += direction*s.approach_distance_m
            self.stage("APPROACH_WITH_VERTICAL_FINGERS",
                       {"target_flange": staging.tolist(), "contact_geometry": geometry},
                       lambda: b.move_flange(staging))
            self.stage("MAKE_LOWER_FINGER_CONTACT", {"target_flange": target.tolist()},
                       lambda: b.move_flange(target, allow_latch_contact=True))
            if s.observation_mode == "precontact_and_after":
                # Generate a bounded path from the pre-contact estimate. No
                # hidden image pose or simulated latch joint is used in this loop.
                path, angle = [], initial.angle_rad
                radius = np.linalg.norm(np.cross(axis, point-pivot))
                while angle < np.radians(s.goal_angle_deg)-1e-8:
                    if len(path) >= s.max_steps:
                        raise RuntimeError("planned latch path exceeds iteration limit")
                    step = min(np.radians(s.angle_step_deg), .002/max(radius, .005),
                               np.radians(s.goal_angle_deg)-angle)
                    angle += step
                    next_point = pivot + rotation(axis, angle-initial.angle_rad) @ (point-pivot)
                    path.append(transform(orient, next_point-orient @ finger))

                def execute_path():
                    for pose in path:
                        b.move_flange(pose, allow_latch_contact=True)

                self.stage("PUSH_BOUNDED_PATH_FIXED_TOOL_ORIENTATION",
                           {"targets_flange": [p.tolist() for p in path],
                            "goal_angle_deg": s.goal_angle_deg,
                            "note": "No visual feedback inside this approved bounded path; simulated contact/force monitoring remains active."},
                           execute_path)
                self.events.append(dict(kind="push_path_executed", verification="not yet observed"))
                return self.finish(direction, initial)
            observation = self.observe()
            for _ in range(s.max_steps):
                if observation.angle_rad >= np.radians(s.goal_angle_deg):
                    return self.finish(direction, initial)
                point = np.asarray(observation.contact_base_m)
                radius = np.linalg.norm(np.cross(axis, point-pivot))
                step = min(np.radians(s.angle_step_deg), .002/max(radius, .005),
                           np.radians(s.goal_angle_deg)-observation.angle_rad)
                turn = rotation(axis, step)
                # Keep the jaws vertical and the same finger toward the ground.
                # Only the compensated flange position follows the latch arc.
                next_point = pivot + turn @ (point-pivot)
                next_pose = transform(orient, next_point-orient @ finger)
                self.stage("PUSH_VISUALLY_CHECKED_SEGMENT", {"target_flange": next_pose.tolist()},
                           lambda: b.move_flange(next_pose, allow_latch_contact=True))
                following = self.observe()
                if (following.angle_rad < observation.angle_rad + np.radians(.1)
                        or following.angle_rad > observation.angle_rad + step + np.radians(4)):
                    raise RuntimeError("latch progress inconsistent with perception: contact loss or bad match")
                observation = following
            raise RuntimeError("latch iteration limit reached")
        except BaseException:
            b.stop()
            raise

    def finish(self, direction, initial):
        b, s = self.backend, self.settings
        retreat = b.flange_pose()
        retreat[:3, 3] += direction*s.approach_distance_m
        self.stage("WITHDRAW_FROM_LATCH", {"target_flange": retreat.tolist()},
                   lambda: b.move_flange(retreat, allow_latch_contact=True))
        if s.return_to_observation and s.observation_joints is not None:
            self.stage("RETURN_TO_OBSERVATION_POSE", {"joints": s.observation_joints},
                       lambda: b.move_joints(s.observation_joints))
        try:
            final = self.observe()
            verified = final.angle_rad >= np.radians(s.goal_angle_deg-3)
            reason = None if verified else "post-push image did not confirm the requested latch angle"
        except PerceptionError as error:
            verified, reason = False, str(error)
        self.stage("REVIEW_POST_PUSH_OBSERVATION", {"visually_verified": verified, "reason": reason},
                   lambda: None)
        return dict(status="observed_latch_rotation_reached" if verified else "push_executed_unverified",
                    reason=reason, events=self.events,
                    scope="MuJoCo latch only; no door-opening command or hardware execution")


class MuJoCoLatchBackend:
    def __init__(self, world, force_limit_n=15.):
        from .sim_arm import SimArm

        self.world, self.arm = world, SimArm(world, contact_force_limit_n=force_limit_n)

    def rgbd(self):
        return self.world.rgbd()

    def validate_contact_setup(self, settings, calibration):
        from .latch_tool_geometry import verify_contact_patch

        result = verify_contact_patch(
            self.world, np.asarray(settings.contact_rotation_base), settings.finger_gap_mm,
            -np.asarray(settings.approach_direction_base),
            np.asarray(calibration.finger_contact_flange_m), settings.lower_finger,
        )
        self.arm.vertical_guard = result["tip_separation_flange_m"], settings.lower_finger
        self.arm.intended_latch_finger = result["lower_body"]
        return result

    def __getattr__(self, name):
        return getattr(self.arm, name)


def nominal_sim_calibration(world):
    """Static source geometry prior, not runtime latch state or detected success."""
    from .model import MachineModel
    from .sim_arm import SimArm

    model = MachineModel.from_mjcf(world.scene)
    base_machine = np.linalg.inv(SimArm(world).base_world())  # nominal world machine frame
    closed_latch = base_machine @ model.door_transform(0) @ model.latch_transform(0)
    vector = model.latch_point.copy()
    vector[1] = model.latch_face[0, 1]
    return LatchCalibration(
        name="mujoco_nominal", plane_point_base_m=(closed_latch[:3, 3]
            + closed_latch[:3, :3] @ vector).tolist(),
        plane_normal_base=closed_latch[:3, 1].tolist(),
        pivot_base_m=closed_latch[:3, 3].tolist(),
        opening_axis_base=(closed_latch[:3, :3] @ model.latch_axis).tolist(),
        closed_contact_vector_base_m=(closed_latch[:3, :3] @ vector).tolist(),
        # Intentionally absent: source TCP/tip sites are not measured contact patches.
        finger_contact_flange_m=None,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--settings", type=Path, default=Path("config.latch_motion.example.json"))
    parser.add_argument("--sensor-settings", type=Path, default=Path("config.rgbd.example.json"))
    parser.add_argument("--isaac-url", default="http://127.0.0.1:8766")
    parser.add_argument("--write-nominal-calibration", type=Path)
    parser.add_argument("--prepare-sim-setup", type=Path,
                        help="generate camera, observation IK and vertical lower-finger contact setup")
    parser.add_argument("--review-port", type=int, default=8772)
    parser.add_argument("--auto", action="store_true", help="simulation only: bypass ENTER gates")
    parser.add_argument("--viewer", action="store_true", help="show a MuJoCo motion window when you run this")
    parser.add_argument("--output", type=Path, default=Path("output/autonomous-latch.json"))
    args = parser.parse_args(argv)
    from .physics import PhysicsWorld

    if args.prepare_sim_setup:
        from .prepare_latch_sim import prepare
        from .rgbd_sensor import load_config

        world = PhysicsWorld()
        try:
            camera, noise = load_config(args.sensor_settings)
            print(json.dumps(prepare(world, camera, noise, args.prepare_sim_setup), indent=2))
        finally:
            world.close()
        return 0

    if args.write_nominal_calibration:
        from dataclasses import asdict

        world = PhysicsWorld()
        try:
            atomic_json(args.write_nominal_calibration, asdict(nominal_sim_calibration(world)))
        finally:
            world.close()
        print("Wrote nominal geometry prior; measure/set finger_contact_flange_m before running.")
        return 0
    if not args.model or not args.calibration:
        parser.error("--model and --calibration required for autonomous simulation")
    from .isaac_bridge import IsaacRGBD
    from .rgbd_sensor import load_config

    settings = LatchRunSettings(**json.loads(args.settings.read_text()))
    pipeline = LatchPerception.load(args.model, args.calibration)
    camera, noise = load_config(args.sensor_settings)
    source = IsaacRGBD(args.isaac_url, camera=camera, noise=noise)
    world = PhysicsWorld(rgbd_source=source)
    from .latch_stage_review import StagePreview, TerminalStageReview

    controller = None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    preview_folder = args.output.parent / ("latch-stages-"+stamp)
    try:
        with ExitStack() as stack:
            if args.viewer:
                import mujoco.viewer

                viewer = stack.enter_context(mujoco.viewer.launch_passive(world.model, world.data))
                with viewer.lock():
                    viewer.cam.lookat[:] = [1.1, -.1, .95]
                    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.7, -100, -25
                    viewer.opt.geomgroup[1] = 0  # Hide room walls visually, keep collisions.
                last_sync = [0.]

                def sync():
                    if not viewer.is_running():
                        raise RuntimeError("MuJoCo viewer closed")
                    if time.monotonic()-last_sync[0] > 1/30:
                        viewer.sync()
                        last_sync[0] = time.monotonic()

                world.step_callback = sync
                viewer.sync()
            preview = stack.enter_context(StagePreview(preview_folder, args.review_port))
            print(f"Open {preview.url} in a separate browser window for RGB/depth and stage plans.",
                  flush=True)
            reviewer = TerminalStageReview(preview, automatic=args.auto)
            controller = AutonomousLatch(MuJoCoLatchBackend(world, settings.force_limit_n),
                                          pipeline, settings, reviewer=reviewer)
            try:
                report = controller.run()
                code = 0 if report["status"] == "observed_latch_rotation_reached" else 2
            except KeyboardInterrupt:
                report, code = dict(status="aborted", reason="interrupted", events=controller.events), 130
            except Exception as error:
                report, code = dict(status="aborted", reason=str(error), events=controller.events), 2
            report.update(calibration=pipeline.profile_report(), model=str(args.model),
                          review_audit=reviewer.audit, observation_directory=str(preview_folder))
            atomic_json(args.output, report)
            print(f"{report['status']}: {report.get('reason') or args.output}", flush=True)
            if not args.auto:
                try:
                    input("Review the last observation/window. ENTER to close the simulation: ")
                except (EOFError, KeyboardInterrupt):
                    pass
    finally:
        world.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
