"""Natural door boundary + RANSAC depth plane + metric rectangle pose.

An optional external instance mask proposes the SAME geometry fit; no trained weights
or segmentation labels are needed. Rejections are intentional: planar depth alone
cannot determine a door's in-plane translation or distinguish it from another panel.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import camera_to_base, points, rays, rigid_fit, rotation_error


class PerceptionError(RuntimeError):
    pass


@dataclass
class DoorEstimate:
    pose: np.ndarray  # T_base_door (origin at hinge, rotates with door)
    corners_uv: np.ndarray
    plane_rmse_m: float | None
    rectangle_rmse_m: float | None
    depth_inlier_ratio: float | None

    def report(self):
        return dict(
            pose=self.pose.tolist(),
            corners_uv=self.corners_uv.tolist(),
            plane_rmse_m=self.plane_rmse_m,
            rectangle_rmse_m=self.rectangle_rmse_m,
            depth_inlier_ratio=self.depth_inlier_ratio,
        )


class DoorDetector:
    def __init__(
        self,
        model,
        *,
        roi=None,
        plane_threshold=0.006,
        rectangle_threshold=0.012,
        min_depth=0.45,
        max_depth=3.0,
        seed=42,
        boundary_hulls=False,
        plane_offset_m=0.,
    ):
        self.model, self.roi = model, roi
        self.plane_threshold, self.rectangle_threshold = plane_threshold, rectangle_threshold
        self.min_depth, self.max_depth, self.seed = min_depth, max_depth, seed
        self.boundary_hulls = boundary_hulls
        self.plane_offset_m = plane_offset_m

    def candidates(self, frame, mask=None):
        gray = cv2.cvtColor(frame["color"], cv2.COLOR_RGB2GRAY)
        if mask is None:
            edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 100)
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        else:
            if mask.shape != gray.shape:
                raise PerceptionError("instance mask must align to the color image")
            edges = (mask > 0).astype(np.uint8) * 255
        if self.roi is not None:
            x0, y0, x1, y1 = self.roi
            allowed = np.zeros_like(edges)
            allowed[y0:y1, x0:x1] = 1
            edges *= allowed
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        h, w = gray.shape
        for contour in contours:
            if cv2.contourArea(contour) < 0.02 * w * h:
                continue
            # Optional proposal for panels with inset openings/handle notches.
            # This changes proposals only: metric rectangle/depth gates still apply.
            if self.boundary_hulls:
                contour = cv2.convexHull(contour)
            epsilon = .025 if self.boundary_hulls else .015
            poly = cv2.approxPolyDP(contour, epsilon * cv2.arcLength(contour, True), True)
            if len(poly) != 4 or not cv2.isContourConvex(poly):
                continue
            uv = poly[:, 0].astype(float)
            # Assumption: upright view (<45deg roll), TL/TR above BL/BR.
            upper = uv[np.argsort(uv[:, 1])[:2]]
            lower = uv[np.argsort(uv[:, 1])[2:]]
            upper, lower = upper[np.argsort(upper[:, 0])], lower[np.argsort(lower[:, 0])]
            uv = np.array([upper[0], upper[1], lower[1], lower[0]])
            if np.min(uv) < 3 or np.max(uv[:, 0]) >= w - 3 or np.max(uv[:, 1]) >= h - 3:
                continue  # clipped door cannot establish metric extent
            if mask is None:
                uv = (
                    cv2.cornerSubPix(
                        gray,
                        uv.astype(np.float32).reshape(-1, 1, 2),
                        (4, 4),
                        (-1, -1),
                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 25, 0.02),
                    )
                    .reshape(4, 2)
                    .astype(float)
                )
            candidates.append(uv)
        return candidates

    def fit(self, frame, uv):
        depth = np.asarray(frame["depth"])
        if depth.shape != frame["color"].shape[:2]:
            raise PerceptionError("depth must be aligned to color")
        scale = float(frame["depth_scale"])
        if not np.isfinite(scale) or scale <= 0:
            raise PerceptionError("invalid depth scale")
        uv = np.asarray(uv, float)
        if uv.shape != (4, 2) or not np.isfinite(uv).all():
            raise PerceptionError("expected four finite door corners")
        region = np.zeros(depth.shape, np.uint8)
        cv2.fillConvexPoly(region, uv.astype(np.int32), 1)
        region = cv2.erode(region, np.ones((7, 7), np.uint8))
        z = depth.astype(float) * scale
        v, u = np.nonzero(region & (z >= self.min_depth) & (z <= self.max_depth))
        if len(u) < 100:
            raise PerceptionError("insufficient in-range depth on door; move camera back")
        rng = np.random.default_rng(self.seed)
        choose = rng.choice(len(u), min(2500, len(u)), replace=False)
        xyz = rays(np.c_[u[choose], v[choose]], frame) * z[v[choose], u[choose], None]
        best = np.zeros(len(xyz), dtype=bool)
        for _ in range(160):
            a, b, c = xyz[rng.choice(len(xyz), 3, replace=False)]
            normal = np.cross(b - a, c - a)
            norm = np.linalg.norm(normal)
            if norm < 1e-8:
                continue
            normal /= norm
            inliers = np.abs((xyz - a) @ normal) < self.plane_threshold
            if inliers.sum() > best.sum():
                best = inliers
        ratio = float(best.mean())
        if best.sum() < 100 or ratio < 0.45:
            raise PerceptionError("door plane has too little depth support")
        cloud = xyz[best]
        center = cloud.mean(axis=0)
        _, _, vt = np.linalg.svd(cloud - center, full_matrices=False)
        normal = vt[-1]
        residual = float(np.sqrt(np.mean(((cloud - center) @ normal) ** 2)))
        if self.plane_offset_m:
            # A calibrated reference boundary can sit behind the dominant panel
            # surface (e.g. the cabinet frame around a protruding closed door).
            if normal @ -center < 0:
                normal = -normal
            center = center+normal*self.plane_offset_m
        ray = rays(uv, frame)
        denominator = ray @ normal
        if np.any(np.abs(denominator) < 0.1):
            raise PerceptionError("door viewed too obliquely for reliable depth")
        distances = center @ normal / denominator
        if np.any(distances < self.min_depth) or np.any(distances > self.max_depth):
            raise PerceptionError("invalid corner-plane intersection")
        xyz_corners = ray * distances[:, None]
        camera_door = rigid_fit(self.model.corners(), xyz_corners)
        error = float(
            np.sqrt(
                np.mean(
                    np.sum((points(camera_door, self.model.corners()) - xyz_corners) ** 2, axis=1)
                )
            )
        )
        if error > self.rectangle_threshold:
            raise PerceptionError(f"boundary dimensions disagree with door model: {error:.4f} m")
        # Outer normal +door x must face camera, otherwise rectangle is flipped.
        if camera_door[:3, 0] @ -xyz_corners.mean(axis=0) <= 0:
            raise PerceptionError("back-facing door rectangle")
        pose = camera_to_base(frame) @ camera_door
        if pose[2, 2] < np.cos(np.radians(12)):
            raise PerceptionError("door vertical axis disagrees with robot-base gravity")
        return DoorEstimate(pose, uv, residual, error, ratio)

    def detect(self, frame, *, prior=None, mask=None):
        accepted = []
        for uv in self.candidates(frame, mask):
            try:
                estimate = self.fit(frame, uv)
            except PerceptionError:
                continue
            if prior is not None:
                # Prior is a current prediction, not a fixed closed-door pose.
                if np.linalg.norm(estimate.pose[:3, 3] - prior[:3, 3]) > 0.025 or rotation_error(
                    estimate.pose, prior
                ) > np.radians(18):
                    continue
            if any(
                np.linalg.norm(e.pose[:3, 3] - estimate.pose[:3, 3]) < 0.02
                and rotation_error(e.pose, estimate.pose) < 0.04
                for e in accepted
            ):
                continue  # inner/outer Canny boundaries describe the same door
            accepted.append(estimate)
        if not accepted:
            raise PerceptionError("no complete, model-sized door found; adjust view/ROI or mask")
        if len(accepted) > 1:
            raise PerceptionError("ambiguous door rectangles; narrow ROI or supply instance mask")
        return accepted[0]
