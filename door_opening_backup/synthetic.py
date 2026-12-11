"""Synthetic RGB-D fixtures and a kinematic integration backend, NOT contact physics.

Demo deliberately assumes ideal motion tracking, a 15deg spring opening and a
retaining magnet. Virtual camera positions are chosen for visibility, not solved
from arm IK. Failures can be injected independently. It cannot certify hardware.
"""

import time

import cv2
import numpy as np

from .geometry import points, project, transform
from .latch import LatchDetector
from .perception import DoorDetector
from .tracking import HingeTracker


def look_at(eye, target):
    eye, target = np.asarray(eye), np.asarray(target)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return transform(np.column_stack([right, down, forward]), eye)


def render_door(
    model,
    machine_pose=None,
    angle=0.0,
    *,
    inner=False,
    noise_m=0.001,
    missing_fraction=0.04,
    outlier_fraction=0.03,
    seed=10,
):
    machine_pose = np.eye(4) if machine_pose is None else machine_pose
    door = machine_pose @ model.door_transform(angle)
    center = points(door, [0.0, model.width / 2, model.height / 2])
    sign = -1 if inner else 1
    eye = center + door[:3, :3] @ np.array([sign * 1.65, 0.05, 0.06])
    base_camera = look_at(eye, center)
    h, w, focal = 720, 960, 620.0
    frame = dict(
        color=np.full((h, w, 3), 185, np.uint8),
        depth=np.zeros((h, w), np.uint16),
        depth_scale=0.001,
        intrinsics=dict(fx=focal, fy=focal, cx=w / 2, cy=h / 2, model="none"),
        extrinsics=base_camera.tolist(),
        camera_mount="static",
        timestamp=time.time(),
        tcp_posture=[0] * 6,
    )
    camera_door = np.linalg.inv(base_camera) @ door
    surface_x = 0.0 if inner else model.face_x
    uv = project(points(camera_door, model.corners(surface_x)), frame)
    region = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(region, np.rint(uv).astype(np.int32), 1)
    v, u = np.nonzero(region)
    # Ray-plane intersection; ray z=1, depth is optical z rather than ray range.
    ray = np.c_[(u - w / 2) / focal, (v - h / 2) / focal, np.ones(len(u))]
    plane_point = points(camera_door, [surface_x, 0, 0])
    normal = camera_door[:3, 0]
    z = (plane_point @ normal) / (ray @ normal)
    rng = np.random.default_rng(seed)
    z += rng.normal(0, noise_m, len(z))
    z[rng.random(len(z)) < missing_fraction] = 0
    bad = rng.random(len(z)) < outlier_fraction
    z[bad] += 0.15
    frame["depth"][v, u] = np.rint(z * 1000).astype(np.uint16)
    frame["color"][v, u] = [32, 34, 36]
    # Natural inset patches challenge candidate rejection and depth RANSAC.
    for low, high in [
        ([surface_x, 0.46, 1.15], [surface_x, 0.69, 1.4]),
        ([surface_x, 0.15, 0.55], [surface_x, 0.4, 0.75]),
    ]:
        rectangle = np.array(
            [low, [surface_x, high[1], low[2]], high, [surface_x, low[1], high[2]]]
        )
        image = project(points(camera_door, rectangle), frame)
        cv2.fillConvexPoly(frame["color"], np.rint(image).astype(np.int32), (100, 120, 130))
    return frame, uv


def render_latch(model, door_pose, angle, *, noise=False):
    pivot = points(door_pose, model.latch_pivot)
    # Side observation; the D455 depth is intentionally absent at this close range.
    eye = pivot + door_pose[:3, :3] @ np.array([0.15, 0.43, 0.04])
    base_camera = look_at(eye, pivot)
    frame = dict(
        color=np.full((480, 640, 3), 170, np.uint8),
        depth=np.zeros((480, 640), np.uint16),
        depth_scale=0.001,
        intrinsics=dict(fx=620.0, fy=620.0, cx=320.0, cy=240.0, model="none"),
        extrinsics=base_camera.tolist(),
        camera_mount="static",
        timestamp=time.time(),
        tcp_posture=[0] * 6,
    )
    xyz = points(
        np.linalg.inv(base_camera) @ door_pose @ model.latch_transform(angle), model.latch_face
    )
    uv = project(xyz, frame)
    cv2.fillConvexPoly(frame["color"], np.rint(uv).astype(np.int32), (20, 20, 20))
    if noise:
        rng = np.random.default_rng(42)
        frame["color"] = np.clip(
            frame["color"].astype(float) + rng.normal(0, 2, frame["color"].shape), 0, 255
        ).astype(np.uint8)
    return frame


class DemoBackend:
    """Controller demo uses real image detectors; geometry tests use this stand-in."""

    simulation = True

    def __init__(
        self,
        model,
        *,
        pop_angle_deg=15.0,
        seat_angle_deg=95.0,
        switch_fault=False,
        slip=False,
        lose_retention=False,
        use_images=True,
    ):
        self.model = model
        # Synthetic robot base from the task's front-right placement, at pedestal top.
        self.machine = transform(translation=[-1.30, -0.60, -0.68])
        self.q = np.array([-1.57, -1.57, 1.57, -1.57, -1.57, 0.0])
        self.door_angle = self.latch_angle = 0.0
        self.pop_angle = -np.radians(pop_angle_deg)
        self.seat_angle = -np.radians(seat_angle_deg)
        self.switch_fault, self.slip = switch_fault, slip
        self.lose_retention, self.use_images = lose_retention, use_images
        self.unloaded = self.stopped = self.closed = self.contact = False
        self.motions = []
        self.detector, self.latch_detector = DoorDetector(model), LatchDetector(model)
        self.tracker = HingeTracker(model)
        self._used_plans = set()

    def machine_from_observation(self, initial):
        return initial.pose @ np.linalg.inv(self.model.door_transform(0))

    def prepare_step(self, request):
        from .demo_review import prepare

        return prepare(self, request)

    def review_health(self):
        if self.switch_state() == "UNKNOWN" or self.stopped:
            raise RuntimeError("simulation stopped or switch UNKNOWN during review")

    def validate_prepared(self, plan):
        from .demo_review import validate

        if plan.token in self._used_plans:
            raise RuntimeError("prepared action was already consumed")
        validate(self, plan)

    def execute_prepared(self, plan):
        from .review import dispatch

        self.validate_prepared(plan)
        self._used_plans.add(plan.token)
        result = dispatch(self, plan.request)
        self.q = np.asarray(plan.frames[-1]["joints"])
        return result

    def require_capabilities(self):
        pass

    def view(self, name):
        pass

    def set_machine_pose(self, pose):
        # Perception's recovered pose is held by the controller; physical fixture
        # stays fixed at identity and must not be changed by a noisy estimate.
        self.estimated_machine = pose.copy()

    def close_gripper(self):
        self.closed = True

    def observe_door(self, prior=None):
        from .perception import DoorEstimate

        if not self.use_images:
            return DoorEstimate(
                self.machine @ self.model.door_transform(self.door_angle), np.empty((0, 2)), 0, 0, 1
            )
        frame, _ = render_door(self.model, self.machine, self.door_angle, inner=self.contact)
        if self.contact:
            return self.tracker.track(frame, self.estimated_machine, prior)
        return self.detector.detect(frame, prior=prior)

    def observe_latch(self, door_pose, expected=None, refine_pivot=False):
        from .latch import LatchEstimate

        if not self.use_images:
            return LatchEstimate(self.latch_angle, 0.0, 1.0)
        frame = render_latch(
            self.model, self.machine @ self.model.door_transform(self.door_angle), self.latch_angle
        )
        return self.latch_detector.detect(
            frame, door_pose, expected=expected, refine_pivot=refine_pivot
        )

    def switch_state(self):
        if self.switch_fault:
            return "UNKNOWN"
        if self.unloaded and self.lose_retention:
            return "RELEASED"
        return "SEATED" if self.door_angle <= self.seat_angle else "RELEASED"

    def move(self, motion):
        if not self.closed:
            raise RuntimeError("contact attempted without closed gripper")
        self.motions.append(motion)
        if motion.phase == "latch_push" and not self.slip:
            self.latch_angle = motion.object_angle
        if motion.phase == "door_contact":
            self.contact = True
        if motion.phase == "door_swing" and not self.slip:
            self.door_angle = motion.object_angle

    def release_latch(self):
        if self.latch_angle >= np.radians(80):
            self.door_angle = self.pop_angle

    def unload(self, motion):
        self.motions.append(motion)
        self.unloaded = True
        self.contact = False

    def stop(self):
        self.stopped = True
