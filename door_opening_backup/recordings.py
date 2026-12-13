"""Read-only adapters for recorder image files and portable processed RGB-D frames."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def frame_key(episode, frame):
    return f"{int(episode):06d}:{int(frame):06d}"


def save_frame(path, frame):
    meta = {k: v for k, v in frame.items() if k not in ("color", "depth")}
    np.savez_compressed(path, color=frame["color"], depth=frame["depth"],
                        meta=json.dumps(meta, allow_nan=False))


def load_processed_frame(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"].item()))
        meta.update(color=data["color"].copy(), depth=data["depth"].copy())
    return meta


class Recording:
    """Use frame-owned metadata, not later robot readbacks. Never writes to source."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        metadata = self.path / "capture_metadata.jsonl"
        self.fingerprint = hashlib.sha256(metadata.read_bytes()).hexdigest()
        self.rows = {}
        for line in metadata.read_text().splitlines():
            row = json.loads(line)
            key = frame_key(row["episode_index"], row["frame_index"])
            if key in self.rows:
                raise ValueError(f"duplicate episode/frame: {key}")
            if min(int(row["episode_index"]), int(row["frame_index"])) < 0:
                raise ValueError("negative episode/frame index")
            self.rows[key] = row
        if not self.rows:
            raise ValueError("recording has no frames")
        self.keys = sorted(self.rows)
        self.episodes = sorted({int(r["episode_index"]) for r in self.rows.values()})

    def image_path(self, key, depth=False):
        row = self.rows[key]
        modality = "depth" if depth else "rgb"
        folder = self.path / f"images/observation.images.{modality}" / (
            f"episode-{row['episode_index']:06d}"
        )
        stem = f"frame-{row['frame_index']:06d}"
        for suffix in ((".tiff", ".tif", ".png") if depth else (".png", ".jpg")):
            path = folder / (stem + suffix)
            if path.is_file():
                return path
        raise FileNotFoundError(f"missing {modality} image for {key} in {folder}")

    def frame(self, key):
        row = self.rows[key]
        color = cv2.imread(str(self.image_path(key)), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(self.image_path(key, depth=True)), cv2.IMREAD_UNCHANGED)
        if color is None or depth is None:
            raise ValueError(f"cannot decode images for {key}")
        if depth.ndim != 2 or color.shape[:2] != depth.shape:
            raise ValueError(f"RGB and aligned depth dimensions differ at {key}")
        intrinsics = row["intrinsics"]
        if color.shape[:2] != (intrinsics["height"], intrinsics["width"]):
            raise ValueError(f"image dimensions disagree with intrinsics at {key}")
        # LeRobot float TIFFs have ALREADY been converted to metres by recorder.
        if np.issubdtype(depth.dtype, np.floating):
            depth_m = depth.astype(np.float32)
        elif depth.dtype == np.uint16:
            scale = float(row["depth_scale"])
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("invalid recorded depth scale")
            depth_m = depth.astype(np.float32) * scale
        else:
            raise ValueError(f"unsupported depth dtype: {depth.dtype}")
        depth_m[~np.isfinite(depth_m) | (depth_m <= 0)] = 0
        meta = {k: row[k] for k in (
            "timestamp", "intrinsics", "joints", "tcp_posture", "flange_posture",
            "camera_mount", "extrinsics", "episode_index", "frame_index",
        ) if k in row}
        state = row.get("readbacks", {}).get("state", {}).get("data", {}) or {}
        meta.update(
            depth_scale=1.0, source_depth_scale=row.get("depth_scale"),
            source_key=key, recording_fingerprint=self.fingerprint,
            tcp_force=state.get("tcp_force"), joint_velocities=state.get("joint_velocities"),
            robot_tcp_offset=state.get("robot_tcp_offset"),
            gripper_state=row.get("readbacks", {}).get("gripper_state", {}).get("data"),
        )
        meta.update(color=cv2.cvtColor(color, cv2.COLOR_BGR2RGB), depth=depth_m)
        return meta
