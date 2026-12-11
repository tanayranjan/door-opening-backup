"""Local RGB model matching of the existing latch; no close-range depth requirement."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import camera_to_base, points, project
from .perception import PerceptionError


@dataclass
class LatchEstimate:
    angle: float
    edge_error_px: float
    edge_support: float
    pivot_correction_door: np.ndarray = field(default_factory=lambda: np.zeros(3))


def boundary_samples(corners, count=20):
    return np.concatenate(
        [
            a + np.linspace(0, 1, count)[:, None] * (b - a)
            for a, b in zip(corners, np.roll(corners, -1, axis=0))
        ]
    )


class LatchDetector:
    """Search the known x-z grip face over its physical pivot angle.

    Requires a view from the latch side (+door y) with the grip face visible and
    >=20px long. A front-only view cannot establish this latch's rotation reliably.
    Initial refinement can correct pivot x/z within +/-6mm in the door frame;
    pivot y remains constrained by CAD and the RGB-D anchor. Missing/occluded
    or ambiguous edges reject instead of assuming unlocked.
    """

    def __init__(self, model, max_error_px=2.0, minimum_support=0.75):
        self.model = model
        self.max_error_px, self.minimum_support = max_error_px, minimum_support

    def detect(self, frame, door_pose, *, expected=None, refine_pivot=False):
        camera_door = np.linalg.inv(camera_to_base(frame)) @ door_pose
        gray = cv2.cvtColor(frame["color"], cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 35, 100)
        distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
        h, w = gray.shape
        candidates = []
        shifts = (
            np.array(
                [
                    [x, 0.0, z]
                    for x in np.linspace(-0.006, 0.006, 13)
                    for z in np.linspace(-0.006, 0.006, 13)
                ]
            )
            if refine_pivot
            else np.zeros((1, 3))
        )
        angles = np.radians(np.arange(0.0, 90.01, 0.5))
        for angle in angles:
            if expected is not None and abs(angle - expected) > np.radians(15):
                continue
            xyz = points(camera_door @ self.model.latch_transform(angle), self.model.latch_face)
            normal = (camera_door @ self.model.latch_transform(angle))[:3, 1]
            if normal @ -xyz.mean(axis=0) / np.linalg.norm(xyz.mean(axis=0)) < 0.25:
                continue  # grip face is occluded or too oblique
            shifted = xyz[None, :, :] + (shifts @ camera_door[:3, :3].T)[:, None, :]
            try:
                projected = project(shifted.reshape(-1, 3), frame).reshape(-1, 4, 2)
            except ValueError:
                continue
            for uv, shift in zip(projected, shifts):
                if np.linalg.norm(uv[0] - uv[3]) < 20:
                    continue
                samples = boundary_samples(uv)
                if (
                    np.any(samples < 2)
                    or np.any(samples[:, 0] >= w - 2)
                    or np.any(samples[:, 1] >= h - 2)
                ):
                    continue
                xy = np.rint(samples).astype(int)
                distances = distance[xy[:, 1], xy[:, 0]]
                candidates.append(
                    (
                        float(np.mean(distances)),
                        angle,
                        float(np.mean(distances < 2.5)),
                        shift[0],
                        shift[2],
                    )
                )
        if not candidates:
            raise PerceptionError("latch face too small, occluded or outside side-view camera")
        candidates.sort()
        error, angle, support, dx, dz = candidates[0]
        alternatives = [v for v in candidates if abs(v[1] - angle) > np.radians(12)]
        if error > self.max_error_px or support < self.minimum_support:
            raise PerceptionError("latch model does not agree with image edges")
        if alternatives and alternatives[0][0] < error + 0.35:
            raise PerceptionError("latch angle ambiguous in RGB; change viewpoint")
        if refine_pivot and max(abs(dx), abs(dz)) >= 0.00599:
            raise PerceptionError(
                "latch pivot refinement reached search boundary; re-localize door"
            )
        return LatchEstimate(float(angle), error, support, np.array([dx, 0.0, dz]))
