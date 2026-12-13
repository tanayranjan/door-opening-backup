"""Image-derived closed-door registration before the shared latch detector.

A closed, completely visible model-sized door is the machine reference. This
does not infer in-plane position from an infinite plane or simulator body poses.
"""

import copy
from dataclasses import dataclass

import numpy as np

from .geometry import camera_to_base, checked_transform, points, rotation, transform
from .perception import DoorDetector, PerceptionError


@dataclass
class MachineAlignmentSettings:
    nominal_door_base: list
    general_observation_joints: list | None = None
    use_current_general_view: bool = False
    roi: list | None = None
    latch_view_distance_m: float = .55
    latch_view_lateral_offset_m: float = .10
    max_yaw_deg: float = 17.  # ±15 degree challenge range plus measurement margin
    max_hinge_shift_m: float = .22
    max_tilt_deg: float = 3.
    reference_corners_door: list | None = None
    reference_plane_offset_m: float = 0.

    def __post_init__(self):
        checked_transform(self.nominal_door_base)
        if not np.isfinite(self.reference_plane_offset_m) or abs(self.reference_plane_offset_m) > .05:
            raise ValueError("invalid reference plane offset")
        if self.reference_corners_door is not None:
            corners = np.asarray(self.reference_corners_door, float)
            if (corners.shape != (4, 3) or not np.isfinite(corners).all()
                    or not np.allclose(corners[:, 0], corners[0, 0])
                    or not np.allclose(corners[0]+corners[2], corners[1]+corners[3])
                    or not np.allclose(corners[0, 1], corners[3, 1])
                    or not np.allclose(corners[0, 2], corners[1, 2])
                    or corners[1, 1]-corners[0, 1] < .1 or corners[0, 2]-corners[3, 2] < .1):
                raise ValueError("expected upright TL/TR/BR/BL reference rectangle in nominal door coordinates")
        if type(self.use_current_general_view) is not bool:
            raise ValueError("use_current_general_view must be boolean")
        if (not np.isfinite(self.latch_view_lateral_offset_m)
                or abs(self.latch_view_lateral_offset_m) > .2):
            raise ValueError("invalid lateral camera offset")
        values = [self.latch_view_distance_m, self.max_yaw_deg,
                  self.max_hinge_shift_m, self.max_tilt_deg]
        if (not np.isfinite(values).all() or min(values) <= 0
                or not .45 <= self.latch_view_distance_m <= 1.
                or self.max_yaw_deg > 20 or self.max_tilt_deg > 5):
            raise ValueError("invalid machine alignment limits")
        if self.general_observation_joints is not None:
            a = np.asarray(self.general_observation_joints, float)
            if a.shape != (6,) or not np.isfinite(a).all():
                raise ValueError("invalid general observation joints")
        if self.roi is not None:
            if (len(self.roi) != 4 or any(type(v) is not int for v in self.roi)
                    or min(self.roi) < 0 or self.roi[2] <= self.roi[0] or self.roi[3] <= self.roi[1]):
                raise ValueError("invalid machine image ROI")


class MachineAlignment:
    def __init__(self, model, settings):
        self.settings = settings
        if settings.reference_corners_door is not None:
            from types import SimpleNamespace

            model = SimpleNamespace(corners=lambda: np.asarray(settings.reference_corners_door))
        self.detector = DoorDetector(model, roi=settings.roi, boundary_hulls=True,
                                     plane_offset_m=settings.reference_plane_offset_m)

    def estimate(self, frame):
        # Do not use DoorDetector's tighter 25 mm tracking prior for initial registration.
        estimate = self.detector.detect(frame)
        nominal = np.asarray(self.settings.nominal_door_base)
        relative = estimate.pose[:3, :3] @ nominal[:3, :3].T
        yaw = float(np.arctan2(relative[1, 0], relative[0, 0]))
        residual = rotation([0, 0, 1], -yaw) @ relative
        tilt = float(np.arccos(np.clip((np.trace(residual)-1)/2, -1, 1)))
        shift = float(np.linalg.norm(estimate.pose[:3, 3]-nominal[:3, 3]))
        if (abs(yaw) > np.radians(self.settings.max_yaw_deg)
                or tilt > np.radians(self.settings.max_tilt_deg)
                or shift > self.settings.max_hinge_shift_m):
            raise PerceptionError("machine registration outside configured yaw/tilt/position limits")
        return estimate, estimate.pose @ np.linalg.inv(nominal), dict(
            yaw_deg=float(np.degrees(yaw)), hinge_shift_m=shift,
            tilt_deg=float(np.degrees(tilt)), door=estimate.report(),
            assumption="Door initially closed; observed door is the machine reference",
        )

    @staticmethod
    def register(calibration, motion, delta):
        """Move machine geometry and approach orientation; keep tool/hand-eye offsets local."""
        c, s = copy.deepcopy(calibration), copy.deepcopy(motion)
        for field in ("pivot_base_m", "plane_point_base_m"):
            if getattr(c, field) is not None:
                setattr(c, field, points(delta, getattr(c, field)).tolist())
        for field in ("plane_normal_base", "opening_axis_base", "closed_contact_vector_base_m",
                      "contact_offset_base_m"):
            if getattr(c, field) is not None:
                setattr(c, field, (delta[:3, :3] @ getattr(c, field)).tolist())
        s.contact_rotation_base = (delta[:3, :3] @ np.asarray(s.contact_rotation_base)).tolist()
        s.approach_direction_base = (delta[:3, :3] @ s.approach_direction_base).tolist()
        c.name += "_image_registered"
        return c, s

    def latch_view(self, frame, calibration, estimate, contact_rotation_base):
        base_camera = camera_to_base(frame)
        # Resolve the current hand-eye from actual calibrated camera + robot poses.
        from .geometry import from_posture

        flange_camera = np.linalg.inv(from_posture(frame["flange_posture"])) @ base_camera
        contact = np.asarray(calibration.pivot_base_m)+calibration.closed_contact_vector_base_m
        outward = estimate.pose[:3, 0]
        # Choose optical roll from the contact tool orientation, so the lower
        # finger stays down when moving from observation into the guarded approach.
        camera_rotation = np.asarray(contact_rotation_base) @ flange_camera[:3, :3]
        if camera_rotation[:, 2] @ -outward < np.cos(np.radians(3)):
            raise PerceptionError("camera mounting/contact orientation cannot face machine normally with vertical fingers")
        camera = transform(camera_rotation,
                           contact+self.settings.latch_view_distance_m*outward
                           +self.settings.latch_view_lateral_offset_m*estimate.pose[:3, 1])
        return camera @ np.linalg.inv(flange_camera)
