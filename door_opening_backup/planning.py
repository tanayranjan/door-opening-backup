"""Rigid contact-point compensation and small hinge/latch arc segments."""

from dataclasses import dataclass, field

import numpy as np

from .geometry import checked_transform, points, rotation, transform


@dataclass
class Settings:
    # EXAMPLES from simulation; calibrate tool offsets and verify on the real closed gripper.
    latch_contact_tool: list = field(default_factory=lambda: [-0.0245, -0.0003, 0.015])
    door_contact_tool: list = field(default_factory=lambda: [0.0245, -0.0003, 0.015])
    approach_clearance_m: float = 0.05
    entry_clearance_m: float = 0.16
    max_cartesian_step_m: float = 0.002
    max_angular_step_rad: float = float(np.radians(2))
    unlock_angle_rad: float = float(np.radians(82))
    max_door_angle_rad: float = float(np.radians(105))
    min_seated_angle_rad: float = float(np.radians(70))
    angle_tracking_tolerance_rad: float = float(np.radians(4))
    contact_speed_m_s: float = 0.005
    free_speed_m_s: float = 0.02
    max_force_n: float = 15.0
    unload_distance_m: float = 0.015
    retained_dwell_s: float = 1.0
    operation_timeout_s: float = 1800.0
    pop_timeout_s: float = 8.0
    frame_max_age_s: float = 2.0

    def validate(self, model):
        for name, value in vars(self).items():
            values = np.asarray(value, float)
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite setting: {name}")
            if name.endswith("_tool"):
                if values.shape != (3,) or np.linalg.norm(values) > 0.2:
                    raise ValueError(f"invalid measured tool contact point: {name}")
            elif value <= 0:
                raise ValueError(f"setting must be positive: {name}")
        if not (np.radians(80) <= self.unlock_angle_rad <= model.latch_range[1]):
            raise ValueError("unlock goal must be between 80deg and latch joint limit")
        if not (self.min_seated_angle_rad < self.max_door_angle_rad <= -model.door_range[0]):
            raise ValueError("invalid door angular limits")
        if self.entry_clearance_m >= model.width:
            raise ValueError("entry clearance exceeds door width")
        if (
            self.max_cartesian_step_m > 0.005
            or self.max_angular_step_rad > np.radians(3)
            or self.contact_speed_m_s > 0.02
        ):
            raise ValueError("contact steps/speed exceed backup implementation limits")


@dataclass
class Motion:
    target: np.ndarray
    phase: str
    contact: bool
    speed_m_s: float
    force_limit_n: float
    object_angle: float
    normal_base: np.ndarray


class ArcPlanner:
    def __init__(self, model, settings=None):
        self.model, self.settings = model, settings or Settings()
        self.settings.validate(model)
        # TCP +z points toward hinge (-door y); fingers open along +door x.
        self.tool_rotation = np.column_stack(([1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]))

    def contact_pose(self, body_pose, point_body, tool_point, tool_rotation=None):
        r = body_pose[:3, :3] @ (self.tool_rotation if tool_rotation is None else tool_rotation)
        # T_base_tcp * p_tcp_contact = T_base_body * p_body_contact.
        t = points(body_pose, point_body) - r @ np.asarray(tool_point)
        return transform(r, t)

    def latch_pose(self, machine_pose, door_angle, latch_angle, pivot_correction=None):
        checked_transform(machine_pose)
        body = machine_pose @ self.model.door_transform(door_angle)
        if pivot_correction is not None:
            body = body @ transform(translation=pivot_correction)
        latch = body @ self.model.latch_transform(latch_angle)
        return self.contact_pose(latch, self.model.latch_point, self.settings.latch_contact_tool)

    def door_pose(self, machine_pose, angle):
        checked_transform(machine_pose)
        return self.contact_pose(
            machine_pose @ self.model.door_transform(angle),
            self.model.edge_contact,
            self.settings.door_contact_tool,
        )

    def next_angle(self, current, goal, radius):
        step = min(self.settings.max_angular_step_rad, self.settings.max_cartesian_step_m / radius)
        return current + float(np.clip(goal - current, -step, step))

    def motion(self, target, phase, angle, normal, contact=True):
        s = self.settings
        return Motion(
            checked_transform(target),
            phase,
            contact,
            s.contact_speed_m_s if contact else s.free_speed_m_s,
            s.max_force_n,
            angle,
            np.asarray(normal),
        )

    def door_normal(self, machine_pose, angle):
        return (machine_pose[:3, :3] @ rotation(self.model.hinge_axis, angle))[:, 0]

    def entry_poses(self, machine_pose, angle):
        """Staging outside free edge -> behind bezel -> guarded contact.

        These are waypoints, not a collision-free certificate. The backend must plan
        and validate all robot links/cable, door, cabinet and scene between them.
        """
        if self.model.free_edge_gap(angle) < self.settings.entry_clearance_m:
            raise ValueError("measured door gap cannot admit the calibrated closed tool")
        contact = self.door_pose(machine_pose, angle)
        door = machine_pose @ self.model.door_transform(angle)
        behind = contact.copy()
        behind[:3, 3] -= door[:3, 0] * self.settings.approach_clearance_m
        stage = behind.copy()
        stage[:3, 3] += door[:3, 1] * 0.12
        return stage, behind, contact
