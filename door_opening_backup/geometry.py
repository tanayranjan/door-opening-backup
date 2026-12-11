"""Metres, radians; T_A_B maps points expressed in B into A."""

import cv2
import numpy as np


def transform(rotation=None, translation=None):
    result = np.eye(4)
    if rotation is not None:
        result[:3, :3] = rotation
    if translation is not None:
        result[:3, 3] = translation
    return result


def checked_transform(value):
    t = np.asarray(value, dtype=float)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1])
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-5)
    ):
        raise ValueError("expected a finite rigid 4x4 transform")
    return t


def rotation(axis, angle):
    axis = np.asarray(axis, float)
    return cv2.Rodrigues(axis / np.linalg.norm(axis) * angle)[0]


def points(t, xyz):
    return np.asarray(xyz) @ t[:3, :3].T + t[:3, 3]


def posture(t):
    return np.r_[t[:3, 3], cv2.Rodrigues(t[:3, :3])[0].ravel()].tolist()


def from_posture(p):
    p = np.asarray(p, float)
    if p.shape != (6,) or not np.isfinite(p).all():
        raise ValueError("invalid robot posture")
    return transform(cv2.Rodrigues(p[3:])[0], p[:3])


def camera_to_base(frame):
    if frame.get("extrinsics") is None:
        raise ValueError("camera hand-eye calibration is missing")
    t = checked_transform(frame["extrinsics"])
    if frame["camera_mount"] == "wrist":
        return from_posture(frame["flange_posture"]) @ t
    if frame["camera_mount"] != "static":
        raise ValueError("unknown camera mount")
    return t


def camera_model(frame):
    k = frame["intrinsics"]
    # RealSense enum strings vary by export. Inverse Brown/fisheye are not OpenCV Brown.
    model = str(k.get("model", "none")).lower().split(".")[-1]
    coefficients = k.get("distortion", k.get("coeffs", [0] * 5))
    if model in ("none", "0"):
        coefficients = np.zeros(5)
    elif model not in ("brown_conrady", "modified_brown_conrady", "plumb_bob"):
        raise ValueError(f"rectify unsupported camera distortion model first: {model}")
    matrix = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]])
    if not np.isfinite(matrix).all() or min(k["fx"], k["fy"]) <= 0:
        raise ValueError("invalid camera intrinsics")
    return matrix, np.asarray(coefficients, dtype=float)


def rays(uv, frame):
    k, distortion = camera_model(frame)
    normalized = cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), k, distortion)
    return np.c_[normalized.reshape(-1, 2), np.ones(len(normalized))]


def project(xyz_camera, frame):
    xyz_camera = np.asarray(xyz_camera, float)
    if np.any(xyz_camera[:, 2] <= 0):
        raise ValueError("target is behind camera")
    k, distortion = camera_model(frame)
    return cv2.projectPoints(xyz_camera, np.zeros(3), np.zeros(3), k, distortion)[0][:, 0]


def rigid_fit(source, target):
    source, target = np.asarray(source), np.asarray(target)
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(vt.T @ u.T)
    r = vt.T @ correction @ u.T
    return transform(r, b - r @ a)


def rotation_error(a, b):
    return float(np.linalg.norm(cv2.Rodrigues(a[:3, :3].T @ b[:3, :3])[0]))
