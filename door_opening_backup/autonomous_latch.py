"""Simulation-only latch controller using the exact dataset perception pipeline.

This is a physical contact experiment, not the old synthetic demo. Success is
an image-derived latch rotation; no door/latch state or actuator drives policy.
"""

import argparse
import json
from dataclasses import dataclass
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

    def __post_init__(self):
        numbers = [self.approach_distance_m, self.angle_step_deg, self.goal_angle_deg,
                   self.max_steps, self.force_limit_n]
        if (not np.isfinite(numbers).all() or min(numbers) <= 0
                or self.angle_step_deg > 3 or self.goal_angle_deg > 90
                or type(self.max_steps) is not int):
            raise ValueError("invalid latch run limits")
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

    def __init__(self, backend, perception, settings=None):
        self.backend, self.perception = backend, perception
        self.settings = settings or LatchRunSettings()
        self.events = []

    def observe(self):
        observation = self.perception.observe(self.backend.rgbd(), require_metric=True)
        if observation.angle_rad is None:
            raise PerceptionError("autonomy needs calibrated pivot/axis/closed contact vector")
        if not -.1 <= observation.angle_rad <= np.radians(95):
            raise PerceptionError("observed latch angle outside physical range")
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
            if s.observation_joints is not None:
                b.move_joints(s.observation_joints)
            b.close_gripper()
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
            b.move_flange(staging)
            b.move_flange(target, allow_latch_contact=True)
            observation = self.observe()
            for _ in range(s.max_steps):
                if observation.angle_rad >= np.radians(s.goal_angle_deg):
                    # Withdraw and re-observe: a commanded arc alone is not success.
                    retreat = b.flange_pose()
                    retreat[:3, 3] += (rotation(axis, observation.angle_rad-initial.angle_rad)
                                      @ direction)*s.approach_distance_m
                    b.move_flange(retreat, allow_latch_contact=True)
                    final = self.observe()
                    if final.angle_rad < np.radians(s.goal_angle_deg-3):
                        raise RuntimeError("latch did not retain the observed rotation after withdrawal")
                    return dict(status="observed_latch_rotation_reached", events=self.events,
                                scope="MuJoCo latch only; not verified door opening or hardware execution")
                point = np.asarray(observation.contact_base_m)
                radius = np.linalg.norm(np.cross(axis, point-pivot))
                step = min(np.radians(s.angle_step_deg), .002/max(radius, .005),
                           np.radians(s.goal_angle_deg)-observation.angle_rad)
                turn = rotation(axis, step)
                orient = turn @ b.flange_pose()[:3, :3]
                next_point = pivot + turn @ (point-pivot)
                b.move_flange(transform(orient, next_point-orient @ finger), allow_latch_contact=True)
                following = self.observe()
                if (following.angle_rad < observation.angle_rad + np.radians(.1)
                        or following.angle_rad > observation.angle_rad + step + np.radians(4)):
                    raise RuntimeError("latch progress inconsistent with perception: contact loss or bad match")
                observation = following
            raise RuntimeError("latch iteration limit reached")
        except BaseException:
            b.stop()
            raise


class MuJoCoLatchBackend:
    def __init__(self, world, force_limit_n=15.):
        from .sim_arm import SimArm

        self.world, self.arm = world, SimArm(world, contact_force_limit_n=force_limit_n)

    def rgbd(self):
        return self.world.rgbd()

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
    parser.add_argument("--output", type=Path, default=Path("output/autonomous-latch.json"))
    args = parser.parse_args(argv)
    from .physics import PhysicsWorld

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
    controller = AutonomousLatch(MuJoCoLatchBackend(world, settings.force_limit_n), pipeline, settings)
    try:
        report, code = controller.run(), 0
    except KeyboardInterrupt:
        report, code = dict(status="aborted", reason="interrupted", events=controller.events), 130
    except Exception as error:
        report, code = dict(status="aborted", reason=str(error), events=controller.events), 2
    finally:
        world.close()
    report.update(calibration=pipeline.profile_report(), model=str(args.model))
    atomic_json(args.output, report)
    print(f"{report['status']}: {args.output}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
