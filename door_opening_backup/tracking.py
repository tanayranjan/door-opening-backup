"""Track one hinge DOF from a local depth patch once the machine is anchored.

Unlike global detection, this does not need the entire door in the close camera.
It does need a sufficiently large, valid planar depth patch. No available patch
means abort; a commanded angle is never returned as if it were a measurement.
"""

import numpy as np

from .geometry import camera_to_base, points, rays
from .perception import DoorEstimate, PerceptionError


class HingeTracker:
    def __init__(self, model, *, surface_x=0.0, min_depth=0.45, max_depth=3.0, seed=43):
        self.model, self.surface_x = model, surface_x
        self.min_depth, self.max_depth, self.seed = min_depth, max_depth, seed

    def track(self, frame, machine_pose, prediction):
        depth = frame["depth"].astype(float) * frame["depth_scale"]
        if depth.shape != frame["color"].shape[:2]:
            raise PerceptionError("unaligned depth/color")
        v, u = np.nonzero((depth >= self.min_depth) & (depth <= self.max_depth))
        if len(u) < 120:
            raise PerceptionError("no in-range local door depth patch; need a different wrist view")
        rng = np.random.default_rng(self.seed)
        if len(u) > 16000:
            index = rng.choice(len(u), 16000, replace=False)
            v, u = v[index], u[index]
        camera_points = rays(np.c_[u, v], frame) * depth[v, u, None]
        base_points = points(camera_to_base(frame), camera_points)
        door_points = points(np.linalg.inv(prediction), base_points)
        valid = (
            (np.abs(door_points[:, 0] - self.surface_x) < 0.035)
            & (door_points[:, 1] > 0.025)
            & (door_points[:, 1] < self.model.width - 0.025)
            & (door_points[:, 2] > 0.025)
            & (door_points[:, 2] < self.model.height - 0.025)
        )
        xyz = base_points[valid]
        if len(xyz) < 120:
            raise PerceptionError("no in-range local door depth patch; need a different wrist view")
        xyz = xyz[rng.choice(len(xyz), min(len(xyz), 2000), replace=False)]
        expected_normal = prediction[:3, 0]
        best = np.zeros(len(xyz), bool)
        for _ in range(100):
            a, b, c = xyz[rng.choice(len(xyz), 3, replace=False)]
            n = np.cross(b - a, c - a)
            if np.linalg.norm(n) < 1e-8:
                continue
            n /= np.linalg.norm(n)
            if abs(n @ expected_normal) < np.cos(np.radians(12)):
                continue
            inside = np.abs((xyz - a) @ n) < 0.005
            if inside.sum() > best.sum():
                best = inside
        if best.sum() < 120 or best.mean() < 0.6:
            raise PerceptionError("local depth does not support a door plane")
        patch = xyz[best]
        center = patch.mean(axis=0)
        _, spread, vt = np.linalg.svd(patch - center, full_matrices=False)
        if spread[1] / np.sqrt(len(patch)) < 0.035:
            raise PerceptionError("door patch too narrow for a precise plane normal")
        normal = vt[-1] * (1 if vt[-1] @ expected_normal > 0 else -1)
        local_normal = machine_pose[:3, :3].T @ normal
        if abs(local_normal[2]) > 0.025:
            raise PerceptionError("observed plane is not parallel to the vertical hinge")
        angle = float(np.arctan2(local_normal[1], local_normal[0]))
        if not self.model.door_range[0] - 0.01 <= angle <= 0.01:
            raise PerceptionError("observed door angle outside mechanical range")
        pose = machine_pose @ self.model.door_transform(min(angle, 0.0))
        predicted_plane_point = points(pose, [self.surface_x, 0, 0])
        if abs((center - predicted_plane_point) @ normal) > 0.01:
            raise PerceptionError("door patch offset disagrees with known hinge/surface")
        rmse = float(np.sqrt(np.mean(((patch - center) @ normal) ** 2)))
        return DoorEstimate(pose, np.empty((0, 2)), rmse, 0.0, float(best.mean()))
