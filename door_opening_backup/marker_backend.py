"""Marker localization variants share the same controller and review gate."""

import cv2
import numpy as np

from .geometry import points, project
from .hardware import HardwareBackend
from .markers import MarkerDetector, aruco_api, door_estimate
from .perception import PerceptionError
from .synthetic import DemoBackend, look_at


class MarkerHardwareBackend(HardwareBackend):
    def __init__(self, hw, model, settings, layout, **kwargs):
        super().__init__(hw, model, settings, **kwargs)
        self.marker_detector = MarkerDetector(layout)
        self.localized_machine_pose = None

    def machine_from_observation(self, initial):
        if self.localized_machine_pose is None:
            raise PerceptionError("fixed cabinet board was not localized")
        return self.localized_machine_pose.copy()

    def observe_door(self, prior=None):
        frame = self.frame()
        return marker_observation(self, frame, prior)


def marker_observation(backend, frame, prior):
    detector = backend.marker_detector
    found = detector.image_corners(frame)
    if backend.localized_machine_pose is None:
        fixed = detector.estimate_closed_machine(frame, backend.model, detected=found)
        backend.localized_machine_pose = fixed.pose
    elif len(set(found) & set(detector.layout.groups["fixed"])) >= 2:
        from .geometry import camera_to_base

        camera_machine = np.linalg.inv(camera_to_base(frame)) @ backend.localized_machine_pose
        errors = []
        for i in set(found) & set(detector.layout.groups["fixed"]):
            uv = project(points(camera_machine, detector.layout.groups["fixed"][i]), frame)
            errors.extend(np.linalg.norm(uv - found[i], axis=1))
        if np.sqrt(np.mean(np.asarray(errors) ** 2)) > 2.5:
            raise PerceptionError("fixed cabinet board moved relative to robot base")
    group = "inner_door" if backend.in_contact else "door"
    estimate = detector.estimate_hinged(
        frame, group, backend.localized_machine_pose, backend.model, detected=found, prior=prior
    )
    return door_estimate(estimate)


def render_markers(model, layout, machine_pose, door_angle, *, inner=False):
    door = machine_pose @ model.door_transform(door_angle)
    if inner:
        center = points(door, [0.0, 0.37, 1.15])
        eye = center + door[:3, :3] @ np.array([-1.15, 0.12, 0.15])
    else:
        center = points(machine_pose, [0.05, 0.1, 1.35])
        eye = points(machine_pose, [1.10, 1.20, 1.55])
        if abs(door_angle) > 0.001:
            center = points(door, [0.02, 0.37, 1.25])
            eye = center + door[:3, :3] @ np.array([1.3, 0.8, 0.2])
    base_camera = look_at(eye, center)
    frame = dict(
        color=np.full((960, 1280, 3), 205, np.uint8),
        depth=np.zeros((960, 1280), np.uint16),
        depth_scale=0.001,
        intrinsics=dict(fx=1300.0, fy=1300.0, cx=640.0, cy=480.0, model="none"),
        camera_mount="static",
        extrinsics=base_camera.tolist(),
    )
    aruco, dictionary = aruco_api(layout.dictionary)
    for group in ["inner_door"] if inner else ["fixed", "door"]:
        reference = machine_pose if group == "fixed" else door
        for marker_id, corners in layout.groups[group].items():
            xyz = points(np.linalg.inv(base_camera) @ reference, corners)
            normal = np.cross(xyz[3] - xyz[0], xyz[1] - xyz[0])
            if normal @ -xyz.mean(axis=0) <= 0 or np.any(xyz[:, 2] <= 0):
                continue
            image = (
                aruco.generateImageMarker(dictionary, marker_id, 240)
                if hasattr(aruco, "generateImageMarker")
                else aruco.drawMarker(dictionary, marker_id, 240)
            )
            # White quiet zone preserves the configured black-square metric corners.
            image = cv2.copyMakeBorder(image, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
            uv = project(xyz, frame).astype(np.float32)
            # Configured corners describe black-square EDGES, not corner pixel centers.
            source = np.array(
                [[59.5, 59.5], [299.5, 59.5], [299.5, 299.5], [59.5, 299.5]], np.float32
            )
            warp = cv2.getPerspectiveTransform(source, uv)
            projected = cv2.warpPerspective(
                image, warp, (1280, 960), flags=cv2.INTER_LINEAR, borderValue=255
            )
            region = cv2.warpPerspective(
                np.full_like(image, 255), warp, (1280, 960), flags=cv2.INTER_NEAREST
            )
            frame["color"][region > 0] = projected[region > 0, None]
    return frame


class MarkerDemoBackend(DemoBackend):
    def __init__(self, model, layout, **kwargs):
        super().__init__(model, **kwargs)
        self.marker_detector = MarkerDetector(layout)
        self.localized_machine_pose = None
        self.in_contact = False

    def machine_from_observation(self, initial):
        return self.localized_machine_pose.copy()

    def observe_door(self, prior=None):
        self.in_contact = self.contact
        frame = render_markers(
            self.model,
            self.marker_detector.layout,
            self.machine,
            self.door_angle,
            inner=self.in_contact,
        )
        return marker_observation(self, frame, prior)
