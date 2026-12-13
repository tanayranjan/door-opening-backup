"""Rectified, colour-aligned RGB-D configuration and approximate stereo noise.

Defaults are illustrative, not a measured D455 calibration. Optical axes are
right/down/forward. Depth is optical Z, in metres; zero denotes missing data.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class CameraConfig:
    width: int = 640
    height: int = 480
    fx: float = 460.0
    fy: float = 460.0
    cx: float = 319.5
    cy: float = 239.5
    parent_body: str = "arm_2fg7_base"
    # Optical +Z follows gripper +Z; offset avoids looking through the housing.
    T_parent_camera: list = field(default_factory=lambda: [
        [1, 0, 0, -.07], [0, 1, 0, .08], [0, 0, 1, .10], [0, 0, 0, 1],
    ])
    near_m: float = .05
    far_m: float = 10.0

    def __post_init__(self):
        if any(type(x) is not int or not 1 <= x <= 4096 for x in (self.width, self.height)):
            raise ValueError("camera dimensions must be integers in 1..4096")
        values = [self.fx, self.fy, self.cx, self.cy, self.near_m, self.far_m]
        if not np.isfinite(values).all() or min(self.fx, self.fy, self.near_m) <= 0:
            raise ValueError("invalid camera intrinsics/clipping")
        if not 0 <= self.cx < self.width or not 0 <= self.cy < self.height:
            raise ValueError("principal point must be inside image")
        if self.far_m <= self.near_m or not self.parent_body:
            raise ValueError("invalid camera range or parent")
        t = np.asarray(self.T_parent_camera, dtype=float)
        if (t.shape != (4, 4) or not np.isfinite(t).all()
                or not np.allclose(t[3], [0, 0, 0, 1])
                or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(t[:3, :3]), 1)):
            raise ValueError("T_parent_camera must be a rigid 4x4 transform")

    @property
    def intrinsics(self):
        return {k: getattr(self, k) for k in ("width", "height", "fx", "fy", "cx", "cy")} | {
            "model": "none", "distortion": [0.] * 5,
        }


@dataclass
class NoiseConfig:
    enabled: bool = True
    seed: int = 7
    stereo_baseline_m: float = .095
    disparity_sigma_px: float = .15
    min_depth_m: float = .45
    max_depth_m: float = 6.0
    depth_scale: float = .001
    dropout_probability: float = .01
    edge_threshold_m: float = .03
    edge_dropout_probability: float = .5
    rgb_sigma: float = 2.0
    rgb_shot_sigma: float = .2
    exposure_gain: float = 1.0
    latency_s: float = 0.0

    def __post_init__(self):
        numeric = [v for k, v in asdict(self).items() if k not in ("enabled", "seed")]
        if not np.isfinite(numeric).all() or min(numeric) < 0:
            raise ValueError("noise parameters must be finite and nonnegative")
        if type(self.enabled) is not bool or type(self.seed) is not int or self.seed < 0:
            raise ValueError("enabled must be boolean and seed a nonnegative integer")
        if min(self.stereo_baseline_m, self.depth_scale, self.exposure_gain) <= 0:
            raise ValueError("baseline, scale and gain must be positive")
        if self.max_depth_m <= self.min_depth_m:
            raise ValueError("invalid sensor depth range")
        if max(self.dropout_probability, self.edge_dropout_probability) > 1:
            raise ValueError("dropout probabilities must be in 0..1")
        if self.max_depth_m / self.depth_scale > 65535:
            raise ValueError("depth range does not fit uint16 at this scale")


def load_config(path=None):
    data = json.loads(Path(path).read_text()) if path else {}
    unknown = set(data) - {"camera", "noise"}
    if unknown:
        raise ValueError(f"unknown sensor settings: {sorted(unknown)}")
    return CameraConfig(**data.get("camera", {})), NoiseConfig(**data.get("noise", {}))


def sensor_images(color, depth_m, camera, noise, frame_id):
    """Return RGB uint8 and aligned uint16 depth. Seeded independently per frame.

    Disparity perturbation produces increasing depth error with range. Edge
    dropout approximates stereo failures; this does not implement IR matching,
    projector physics, or measured material-dependent D455 response.
    """
    color, z = np.asarray(color), np.asarray(depth_m, dtype=np.float64)
    shape = (camera.height, camera.width)
    if color.shape != (*shape, 3) or color.dtype != np.uint8 or z.shape != shape:
        raise ValueError("renderer returned an unexpected RGB/depth layout")
    rng = np.random.default_rng(np.random.SeedSequence([noise.seed, frame_id]))
    valid = np.isfinite(z) & (z > 0) & (z >= noise.min_depth_m) & (z <= noise.max_depth_m)
    out = np.zeros_like(z)
    out[valid] = z[valid]
    rgb = color.astype(np.float64)
    if noise.enabled:
        disparity = np.zeros_like(z)
        fb = camera.fx * noise.stereo_baseline_m
        disparity[valid] = fb / z[valid] + rng.normal(0, noise.disparity_sigma_px, valid.sum())
        valid &= disparity > 0
        out[valid] = fb / disparity[valid]
        edges = np.zeros(shape, dtype=bool)
        # Mark both sides of discontinuities and missing-data boundaries.
        for axis in (0, 1):
            a, b = [slice(None)] * 2, [slice(None)] * 2
            a[axis], b[axis] = slice(None, -1), slice(1, None)
            a, b = tuple(a), tuple(b)
            pair = valid[a] & valid[b]
            difference = np.abs(out[a] - out[b])
            jump = (pair & (difference > noise.edge_threshold_m)) | (valid[a] != valid[b])
            edges[a] |= jump
            edges[b] |= jump
        valid &= rng.random(shape) >= noise.dropout_probability
        valid &= ~(edges & (rng.random(shape) < noise.edge_dropout_probability))
        rgb *= noise.exposure_gain
        sigma = np.sqrt(noise.rgb_sigma ** 2 + noise.rgb_shot_sigma ** 2 * rgb)
        rgb += rng.normal(size=rgb.shape) * sigma
    valid &= (out >= noise.min_depth_m) & (out <= noise.max_depth_m) & (out > 0)
    quantized = np.zeros(shape, dtype=np.uint16)
    quantized[valid] = np.rint(out[valid] / noise.depth_scale).clip(1, 65535).astype(np.uint16)
    return np.rint(rgb).clip(0, 255).astype(np.uint8), quantized
