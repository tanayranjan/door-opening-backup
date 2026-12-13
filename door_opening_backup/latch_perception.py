"""One latch perception entry point for dataset evaluation and autonomous simulation.

Image detection lives exclusively in latch_image.py. Environment-dependent
offsets/transforms live in profiles, never in separate detector implementations.
"""

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .geometry import camera_to_base, checked_transform, from_posture, points, rays
from .latch_image import LatchImageDetector
from .perception import PerceptionError


@dataclass
class LatchCalibration:
    name: str = "uncalibrated"
    contact_offset_px: list = field(default_factory=lambda: [0., 0.])
    contact_offset_base_m: list = field(default_factory=lambda: [0., 0., 0.])
    T_flange_camera: list | None = None
    finger_contact_flange_m: list | None = None
    # Optional calibrated latch motion plane, expressed in robot base coordinates.
    plane_point_base_m: list | None = None
    plane_normal_base: list | None = None
    pivot_base_m: list | None = None
    opening_axis_base: list | None = None
    closed_contact_vector_base_m: list | None = None
    radius_tolerance_m: float = .015
    depth_min_m: float = .45
    depth_max_m: float = 6.

    def __post_init__(self):
        for name, size in (
            ("contact_offset_px", 2), ("contact_offset_base_m", 3),
            ("finger_contact_flange_m", 3), ("plane_point_base_m", 3),
            ("plane_normal_base", 3), ("pivot_base_m", 3),
            ("opening_axis_base", 3), ("closed_contact_vector_base_m", 3),
        ):
            value = getattr(self, name)
            if value is not None:
                a = np.asarray(value, float)
                if a.shape != (size,) or not np.isfinite(a).all():
                    raise ValueError(f"invalid calibration field: {name}")
        for name in ("plane_normal_base", "opening_axis_base"):
            if getattr(self, name) is not None and np.linalg.norm(getattr(self, name)) < 1e-8:
                raise ValueError(f"zero calibration axis: {name}")
        if (self.plane_point_base_m is None) != (self.plane_normal_base is None):
            raise ValueError("supply both plane point and normal")
        angular = [self.pivot_base_m, self.opening_axis_base, self.closed_contact_vector_base_m]
        if any(v is not None for v in angular) and not all(v is not None for v in angular):
            raise ValueError("angle estimation needs pivot, opening axis and closed vector")
        if self.T_flange_camera is not None:
            checked_transform(self.T_flange_camera)
        if (not np.isfinite([self.radius_tolerance_m, self.depth_min_m, self.depth_max_m]).all()
                or self.radius_tolerance_m <= 0 or not 0 < self.depth_min_m < self.depth_max_m):
            raise ValueError("invalid calibration depth/radius bounds")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


@dataclass
class LatchObservation:
    image: object
    raw_contact_uv: list
    contact_base_m: list | None
    angle_rad: float | None
    metric_error: str | None
    profile: str

    def report(self):
        return dict(image=self.image.report(), raw_contact_uv=self.raw_contact_uv,
                    contact_base_m=self.contact_base_m, angle_rad=self.angle_rad,
                    metric_error=self.metric_error, profile=self.profile)


class LatchPerception:
    def __init__(self, detector, calibration=None):
        self.detector = detector
        self.calibration = calibration or LatchCalibration()

    @classmethod
    def load(cls, model, calibration=None):
        return cls(LatchImageDetector.load(model),
                   LatchCalibration.load(calibration) if calibration else None)

    @classmethod
    def from_examples(cls, examples, calibration=None):
        # Training and model selection are centralized here too. A replacement
        # detector/model loader must not be selected independently by callers.
        return cls(LatchImageDetector.from_examples(examples), calibration)

    def save(self, path):
        self.detector.save(path)

    def observe(self, frame, *, require_metric=False):
        # Every consumer, including annotation preview, invokes this exact method.
        estimate = self.detector.detect(frame)
        raw = list(estimate.points["contact"])
        corrected = (np.asarray(raw) + self.calibration.contact_offset_px).tolist()
        estimate = copy.deepcopy(estimate)
        estimate.points["contact"] = corrected
        contact, angle, error = None, None, None
        try:
            contact = self._contact_base(frame, corrected)
            angle = self._angle(contact)
        except (ValueError, KeyError) as failure:
            error = str(failure)
            if require_metric:
                raise PerceptionError(f"metric latch localization unavailable: {error}") from failure
        return LatchObservation(estimate, raw, None if contact is None else contact.tolist(),
                                angle, error, self.calibration.name)

    def _contact_base(self, frame, uv):
        c = self.calibration
        height, width = frame["color"].shape[:2]
        if not 0 <= uv[0] < width or not 0 <= uv[1] < height:
            raise ValueError("corrected contact outside image")
        calibrated = dict(frame)
        if c.T_flange_camera is not None:
            calibrated.update(camera_mount="wrist", extrinsics=c.T_flange_camera)
        base_camera = camera_to_base(calibrated)
        ray_camera = rays([uv], frame)[0]
        if c.plane_point_base_m is not None:
            # A calibrated plane supports close-range RGB when stereo depth fails.
            normal = np.asarray(c.plane_normal_base, float)
            direction = base_camera[:3, :3] @ ray_camera
            denominator = float(normal @ direction)
            if abs(denominator) < 1e-5:
                raise ValueError("camera ray parallel to calibrated latch plane")
            distance = float(normal @ (np.asarray(c.plane_point_base_m) - base_camera[:3, 3])) / denominator
            if distance <= 0 or distance > c.depth_max_m:
                raise ValueError("calibrated latch plane intersection outside camera range")
            target = base_camera[:3, 3] + distance * direction
        else:
            depth = np.asarray(frame["depth"], float) * frame["depth_scale"]
            u, v = np.rint(uv).astype(int)
            if not 0 <= u < depth.shape[1] or not 0 <= v < depth.shape[0]:
                raise ValueError("corrected contact outside depth image")
            # Require the centre itself to be valid; do not borrow background
            # depth across a missing tiny latch. A small consistent patch denoises.
            z = depth[v, u]
            if not np.isfinite(z) or not c.depth_min_m <= z <= c.depth_max_m:
                raise ValueError("no valid depth at predicted contact; calibrate a latch plane")
            patch = depth[max(0, v-1):v+2, max(0, u-1):u+2]
            usable = patch[np.isfinite(patch) & (np.abs(patch-z) < .01)]
            target = points(base_camera, ray_camera * float(np.median(usable)))
        return target + np.asarray(c.contact_offset_base_m)

    def _angle(self, contact):
        c = self.calibration
        if c.pivot_base_m is None:
            return None
        axis = np.asarray(c.opening_axis_base, float)
        axis /= np.linalg.norm(axis)
        reference = np.asarray(c.closed_contact_vector_base_m, float)
        reference = reference - axis * (axis @ reference)
        vector = contact - c.pivot_base_m
        vector -= axis * (axis @ vector)
        radius = np.linalg.norm(reference)
        if radius < .005 or abs(np.linalg.norm(vector)-radius) > c.radius_tolerance_m:
            raise ValueError("predicted point inconsistent with calibrated latch radius")
        return float(np.arctan2(axis @ np.cross(reference, vector), reference @ vector))

    def finger_reference(self, frame):
        """Recorded physical contact reference, only when its offset is supplied."""
        offset = self.calibration.finger_contact_flange_m
        return None if offset is None else points(from_posture(frame["flange_posture"]), offset)

    def profile_report(self):
        return asdict(self.calibration)
