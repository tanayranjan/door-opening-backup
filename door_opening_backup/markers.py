"""Optional measured AprilTag/ArUco layouts; separate fixed cabinet and moving door frames."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .geometry import (
    camera_model,
    camera_to_base,
    checked_transform,
    points,
    project,
    rotation_error,
    transform,
)
from .perception import DoorEstimate, PerceptionError


def aruco_api(dictionary_name):
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("marker mode requires OpenCV aruco; install the markers extra")
    aruco = cv2.aruco
    if not hasattr(aruco, dictionary_name):
        raise ValueError(f"unknown marker dictionary: {dictionary_name}")
    return aruco, aruco.getPredefinedDictionary(getattr(aruco, dictionary_name))


class MarkerLayout:
    def __init__(self, value, *, allow_example=False):
        if isinstance(value, (str, Path)):
            value = json.loads(Path(value).read_text())
        if value.get("calibrated") is not True and not allow_example:
            raise ValueError(
                "marker layout is an example; measure mount positions and set calibrated=true"
            )
        self.dictionary = value.get("dictionary", "DICT_APRILTAG_36h11")
        self.groups, self.ids = {}, set()
        for group in ("fixed", "door", "inner_door"):
            self.groups[group] = {}
            for entry in value.get(group, []):
                marker_id = entry["id"]
                corners = np.asarray(entry["corners"], float)
                if (
                    type(marker_id) is not int
                    or marker_id < 0
                    or marker_id in self.ids
                    or corners.shape != (4, 3)
                    or not np.isfinite(corners).all()
                ):
                    raise ValueError("marker IDs must be unique and corners finite 4x3 arrays")
                edges = np.roll(corners, -1, axis=0) - corners
                lengths = np.linalg.norm(edges, axis=1)
                if (
                    lengths.min() < 0.015
                    or lengths.max() > 0.3
                    or np.ptp(lengths) > 0.0001
                    or abs(edges[0] @ edges[1]) > 1e-5
                    or not np.allclose(corners[0] + corners[2], corners[1] + corners[3], atol=1e-5)
                ):
                    raise ValueError(
                        "marker corners must form a measured metric square in TL/TR/BR/BL order"
                    )
                self.ids.add(marker_id)
                self.groups[group][marker_id] = corners
        if min(len(self.groups["fixed"]), len(self.groups["door"])) < 2:
            raise ValueError("use at least two measured markers on each of fixed cabinet and door")


@dataclass
class MarkerEstimate:
    pose: np.ndarray
    marker_ids: list
    reprojection_rmse_px: float
    inlier_count: int

    def report(self):
        return dict(
            pose=self.pose.tolist(),
            marker_ids=self.marker_ids,
            reprojection_rmse_px=self.reprojection_rmse_px,
            inlier_count=self.inlier_count,
        )


class MarkerDetector:
    def __init__(self, layout):
        self.layout = layout
        self.aruco, self.dictionary = aruco_api(layout.dictionary)

    def image_corners(self, frame):
        gray = cv2.cvtColor(frame["color"], cv2.COLOR_RGB2GRAY)
        if hasattr(self.aruco, "ArucoDetector"):
            params = self.aruco.DetectorParameters()
            params.cornerRefinementMethod = self.aruco.CORNER_REFINE_SUBPIX
            corners, ids, _ = self.aruco.ArucoDetector(self.dictionary, params).detectMarkers(gray)
        else:
            params = self.aruco.DetectorParameters_create()
            params.cornerRefinementMethod = self.aruco.CORNER_REFINE_SUBPIX
            corners, ids, _ = self.aruco.detectMarkers(gray, self.dictionary, parameters=params)
        if ids is None:
            raise PerceptionError("no markers detected")
        if len(set(ids.ravel().tolist())) != len(ids):
            raise PerceptionError(
                "duplicate marker ID in image; layout is not uniquely identifiable"
            )
        return {int(i): c.reshape(4, 2).astype(float) for i, c in zip(ids.ravel(), corners)}

    def estimate(self, frame, group, *, detected=None, prior=None, object_points=None):
        detected = self.image_corners(frame) if detected is None else detected
        known = self.layout.groups[group] if object_points is None else object_points
        ids = sorted(set(detected) & set(known))
        if len(ids) < 2:
            raise PerceptionError(f"need at least two visible measured markers for {group}")
        obj = np.concatenate([known[i] for i in ids])
        uv = np.concatenate([detected[i] for i in ids])
        k, distortion = camera_model(frame)
        ok, _, _, inliers = cv2.solvePnPRansac(
            obj,
            uv,
            k,
            distortion,
            iterationsCount=200,
            reprojectionError=2.0,
            flags=cv2.SOLVEPNP_AP3P,
        )
        if not ok or inliers is None or len(inliers) < 6:
            raise PerceptionError("marker pose has insufficient reprojection inliers")
        inliers = inliers.ravel()
        supported_ids = sorted({ids[int(i) // 4] for i in inliers})
        if len(supported_ids) < 2:
            raise PerceptionError("marker pose is supported by only one marker")
        source, pixels = obj[inliers], uv[inliers]
        _, spread, _ = np.linalg.svd(source - source.mean(axis=0), full_matrices=False)
        flag = cv2.SOLVEPNP_IPPE if spread[-1] < 1e-5 else cv2.SOLVEPNP_SQPNP
        solutions = cv2.solvePnPGeneric(source, pixels, k, distortion, flags=flag)
        candidates = []
        base_camera = camera_to_base(frame)
        for rv, tv in zip(solutions[1], solutions[2]):
            rv, tv = cv2.solvePnPRefineLM(source, pixels, k, distortion, rv.copy(), tv.copy())
            camera_object = transform(cv2.Rodrigues(rv)[0], tv.ravel())
            xyz = points(camera_object, source)
            if np.any(xyz[:, 2] < 0.05):
                continue
            error = float(np.sqrt(np.mean(np.sum((project(xyz, frame) - pixels) ** 2, axis=1))))
            pose = base_camera @ camera_object
            if prior is not None and (
                np.linalg.norm(pose[:3, 3] - prior[:3, 3]) > 0.03
                or rotation_error(pose, prior) > np.radians(15)
            ):
                continue
            # Aligned metric depth is an independent scale/pose check when available.
            errors = []
            for marker_id in supported_ids:
                center_uv = np.rint(detected[marker_id].mean(axis=0)).astype(int)
                u, v = center_uv
                h, w = frame["depth"].shape
                if not 3 <= u < w - 3 or not 3 <= v < h - 3:
                    continue
                patch = (
                    frame["depth"][v - 2 : v + 3, u - 2 : u + 3].astype(float)
                    * frame["depth_scale"]
                )
                valid = patch[(patch >= 0.45) & (patch < 3.0)]
                if len(valid) >= 5:
                    expected_z = points(camera_object, known[marker_id].mean(axis=0))[2]
                    errors.append(abs(np.median(valid) - expected_z))
            if errors and max(errors) > 0.015:
                continue
            candidates.append((error, pose))
        if not candidates:
            raise PerceptionError("marker pose disagrees with depth, prior or camera visibility")
        candidates.sort(key=lambda c: c[0])
        error, pose = candidates[0]
        if error > 1.5:
            raise PerceptionError("marker reprojection error exceeds 1.5px")
        if len(candidates) > 1 and candidates[1][0] < error + 0.15:
            other = candidates[1][1]
            if np.linalg.norm(other[:3, 3] - pose[:3, 3]) > 0.005 or rotation_error(
                other, pose
            ) > np.radians(2):
                raise PerceptionError("planar marker pose ambiguous; change view or use a 3D board")
        return MarkerEstimate(checked_transform(pose), supported_ids, error, len(inliers))

    def estimate_closed_machine(self, frame, model, *, detected=None):
        """Use both measured boards while the door is mechanically verified closed.

        Cabinet-side and door-front landmarks reduce planar tilt uncertainty in
        the initial cabinet anchor. The fixed anchor is then held during opening.
        """
        found = self.image_corners(frame) if detected is None else detected
        for group in ("fixed", "door"):
            if len(set(found) & set(self.layout.groups[group])) < 2:
                raise PerceptionError(f"initial closed localization needs two {group} markers")
        combined = dict(self.layout.groups["fixed"])
        combined.update(
            {i: points(model.door_transform(0), c) for i, c in self.layout.groups["door"].items()}
        )
        estimate = self.estimate(frame, "closed_machine", detected=found, object_points=combined)
        for group in ("fixed", "door"):
            if len(set(estimate.marker_ids) & set(self.layout.groups[group])) < 2:
                raise PerceptionError("closed-board fit rejected a board; check closed door/layout")
        return estimate

    def estimate_hinged(self, frame, group, machine_pose, model, *, detected=None, prior=None):
        """Once the cabinet is fixed, estimate the actual one-DOF door motion.

        A planar board's small tilt error otherwise becomes a large hinge-origin
        error when extrapolating from markers far above the hinge origin.
        """
        found = self.image_corners(frame) if detected is None else detected
        known = self.layout.groups[group]
        ids = sorted(set(found) & set(known))
        if len(ids) < 2:
            raise PerceptionError(f"need at least two visible measured markers for {group}")
        obj = np.concatenate([known[i] for i in ids])
        pixels = np.concatenate([found[i] for i in ids])
        camera_machine = np.linalg.inv(camera_to_base(frame)) @ machine_pose
        low, high = model.door_range
        if prior is not None:
            angle = model.angle_from_door(machine_pose, prior)
            low, high = max(low, angle - np.radians(15)), min(high, angle + np.radians(15))

        def score(angle):
            pose = camera_machine @ model.door_transform(angle)
            try:
                error = project(points(pose, obj), frame) - pixels
                return float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
            except ValueError:
                return float("inf")

        coarse = np.linspace(low, high, max(2, int(np.degrees(high - low)) + 1))
        best = min(coarse, key=score)
        fine = np.linspace(max(low, best - np.radians(1)), min(high, best + np.radians(1)), 101)
        best = float(min(fine, key=score))
        error = score(best)
        if error > 2.5:
            raise PerceptionError("door markers disagree with measured cabinet/hinge geometry")
        return MarkerEstimate(machine_pose @ model.door_transform(best), ids, error, len(obj))


def door_estimate(estimate):
    return DoorEstimate(estimate.pose, np.empty((0, 2)), None, None, None)


def print_markers(layout, output_dir):
    aruco, dictionary = aruco_api(layout.dictionary)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for group, markers in layout.groups.items():
        for marker_id, corners in markers.items():
            if hasattr(aruco, "generateImageMarker"):
                image = aruco.generateImageMarker(dictionary, marker_id, 400)
            else:
                image = aruco.drawMarker(dictionary, marker_id, 400)
            image = cv2.copyMakeBorder(image, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255)
            filename = f"{group}_{marker_id}.png"
            cv2.imwrite(str(output_dir / filename), image)
            size_mm = float(np.linalg.norm(corners[1] - corners[0]) * 1000)
            manifest.append(
                dict(
                    file=filename,
                    id=marker_id,
                    black_square_mm=size_mm,
                    entire_image_mm=size_mm * 1.25,
                    group=group,
                )
            )
    (output_dir / "print_sizes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
