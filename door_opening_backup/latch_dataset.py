"""Annotation persistence, portable export and held-out image perception evaluation."""

import copy
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .latch_image import iou
from .latch_perception import LatchCalibration, LatchPerception
from .perception import PerceptionError
from .recordings import load_processed_frame, save_frame

EVENTS = ("first_touch", "push_start", "latch_released", "door_open_start", "door_open", "withdrawal")
PHASES = ("unlabelled", "approach", "touching", "pushing", "released", "door_opening",
          "door_open", "withdrawal", "other")
VISIBILITY = ("unknown", "visible", "partial", "occluded", "absent")
POINTS = ("pivot", "contact", "finger_contact", "door_edge")


def empty_label():
    return dict(reviewed=False, phase="unlabelled", events=[], visibility="unknown",
                bbox=None, points={k: None for k in POINTS}, template=False,
                finger_surface="", notes="")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class AnnotationStore:
    def __init__(self, recording, output):
        self.recording, self.output = recording, Path(output).resolve()
        if self.output == recording.path or self.output.is_relative_to(recording.path):
            raise ValueError("annotation output must be outside the original recording")
        self.output.mkdir(parents=True, exist_ok=True)
        self.path = self.output / "annotations.json"
        self.lock = threading.RLock()
        self.data = dict(
            version=1, recording=str(recording.path), fingerprint=recording.fingerprint,
            revision=0, splits={str(ep): ("test" if len(recording.episodes) > 1
                                        and ep == recording.episodes[-1] else "train")
                                for ep in recording.episodes}, frames={},
        )
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            if self.data.get("version") != 1 or self.data.get("fingerprint") != recording.fingerprint:
                raise ValueError("annotation file belongs to a different recording/version")
            if set(self.data["splits"]) != {str(ep) for ep in recording.episodes}:
                raise ValueError("annotation episode split mismatch")
            if any(s not in ("train", "test", "ignore") for s in self.data["splits"].values()):
                raise ValueError("invalid saved split")
            for key, label in self.data["frames"].items():
                self.validate_label(key, label)
        else:
            atomic_json(self.path, self.data)

    def label(self, key):
        with self.lock:
            return copy.deepcopy(self.data["frames"].get(key, empty_label()))

    def validate_label(self, key, label):
        if key not in self.recording.rows:
            raise ValueError("unknown frame")
        if set(label) != set(empty_label()):
            raise ValueError("invalid annotation fields")
        if any(type(label[k]) is not bool for k in ("reviewed", "template")):
            raise ValueError("reviewed/template must be boolean")
        if label["phase"] not in PHASES or label["visibility"] not in VISIBILITY:
            raise ValueError("invalid phase/visibility")
        if (not isinstance(label["events"], list) or len(set(label["events"])) != len(label["events"])
                or any(e not in EVENTS for e in label["events"])):
            raise ValueError("invalid task events")
        if set(label["points"]) != set(POINTS):
            raise ValueError("invalid keypoint fields")
        k = self.recording.rows[key]["intrinsics"]
        width, height = k["width"], k["height"]
        for value in label["points"].values():
            if value is not None:
                p = np.asarray(value, float)
                if (p.shape != (2,) or not np.isfinite(p).all()
                        or not 0 <= p[0] < width or not 0 <= p[1] < height):
                    raise ValueError("keypoint outside raw image")
        if label["bbox"] is not None:
            b = np.asarray(label["bbox"], float)
            if (b.shape != (4,) or not np.isfinite(b).all()
                    or not 0 <= b[0] < b[2] <= width or not 0 <= b[1] < b[3] <= height):
                raise ValueError("invalid raw-image bounding box")
        for name in ("notes", "finger_surface"):
            if not isinstance(label[name], str) or len(label[name]) > 4000:
                raise ValueError(f"invalid {name}")
        episode = str(self.recording.rows[key]["episode_index"])
        if label["template"] and (
            self.data["splits"][episode] != "train" or label["bbox"] is None
            or label["points"]["contact"] is None or label["visibility"] != "visible"
            or not label["reviewed"]
        ):
            raise ValueError("template needs TRAIN split, reviewed + visible, box and contact point")

    def _check_revision(self, revision):
        if type(revision) is not int or revision != self.data["revision"]:
            raise ValueError("annotations changed in another tab; reload before saving")

    def save_label(self, key, label, revision):
        with self.lock:
            self._check_revision(revision)
            self.validate_label(key, label)
            self.data["frames"][key] = copy.deepcopy(label)
            self.data["revision"] += 1
            atomic_json(self.path, self.data)
            return self.data["revision"]

    def set_split(self, episode, split, revision):
        with self.lock:
            self._check_revision(revision)
            if str(episode) not in self.data["splits"] or split not in ("train", "test", "ignore"):
                raise ValueError("invalid episode split")
            if split != "train" and any(
                label["template"] and str(self.recording.rows[key]["episode_index"]) == str(episode)
                for key, label in self.data["frames"].items()
            ):
                raise ValueError("uncheck this episode's training templates before changing its split")
            self.data["splits"][str(episode)] = split
            self.data["revision"] += 1
            atomic_json(self.path, self.data)
            return self.data["revision"]

    def build_detector(self):
        with self.lock:
            labels = copy.deepcopy(self.data["frames"])
            splits = self.data["splits"].copy()
        examples = []
        for key, label in labels.items():
            ep = str(self.recording.rows[key]["episode_index"])
            if label["template"]:
                if splits[ep] != "train":
                    raise ValueError("test/ignored episode cannot supply templates")
                examples.append((key, self.recording.frame(key), label))
        return LatchPerception.from_examples(examples).detector

    def export(self):
        with self.lock:
            snapshot = copy.deepcopy(self.data)
        labels = {key: label for key, label in snapshot["frames"].items() if label["reviewed"]}
        if not labels:
            raise ValueError("mark some frames reviewed before exporting")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        folder = self.output / "exports" / stamp
        folder.mkdir(parents=True)
        entries = []
        # Manifest is written last: an interrupted export is never a complete dataset.
        for key in sorted(labels):
            row, label = self.recording.rows[key], labels[key]
            relative = Path("frames") / f"{row['episode_index']:06d}" / f"{row['frame_index']:06d}.npz"
            (folder / relative).parent.mkdir(parents=True, exist_ok=True)
            save_frame(folder / relative, self.recording.frame(key))
            entries.append(dict(key=key, episode=row["episode_index"], frame=row["frame_index"],
                                split=snapshot["splits"][str(row["episode_index"])],
                                path=relative.as_posix(), annotation=label))
        manifest = dict(version=1, source_recording=str(self.recording.path),
                        fingerprint=self.recording.fingerprint, revision=snapshot["revision"],
                        coordinate_system="raw image pixels, origin top-left, x right, y down",
                        depth_unit="metres", frames=entries,
                        trajectory_path="robot_trajectory.jsonl",
                        robot_pose_note="Recorded TCP may equal flange; not fingertip/contact point")
        # Preserve the full low-rate demonstration trajectory even though only
        # reviewed image frames are copied into the supervised dataset.
        with (folder / "robot_trajectory.jsonl").open("w") as stream:
            for key, row in sorted(self.recording.rows.items()):
                state = row.get("readbacks", {}).get("state", {}).get("data", {}) or {}
                sample = {name: row.get(name) for name in (
                    "episode_index", "frame_index", "timestamp", "joints",
                    "flange_posture", "tcp_posture",
                )}
                sample.update(key=key, tcp_force=state.get("tcp_force"),
                              robot_tcp_offset=state.get("robot_tcp_offset"),
                              gripper_state=row.get("readbacks", {}).get("gripper_state", {}).get("data"))
                stream.write(json.dumps(sample, allow_nan=False) + "\n")
        atomic_json(folder / "annotations.json", snapshot)
        atomic_json(folder / "manifest.json", manifest)
        return folder


def train_processed(dataset, model_path):
    dataset = Path(dataset)
    manifest = json.loads((dataset / "manifest.json").read_text())
    examples = []
    for entry in manifest["frames"]:
        if entry["annotation"]["template"]:
            if entry["split"] != "train":
                raise ValueError("template leakage from a non-training episode")
            examples.append((entry["key"], load_processed_frame(dataset / entry["path"]),
                             entry["annotation"]))
    pipeline = LatchPerception.from_examples(examples)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    pipeline.save(model_path)
    return pipeline.detector


def evaluate_processed(dataset, detector, *, split="test", tolerance_px=10, calibration=None):
    dataset = Path(dataset)
    manifest = json.loads((dataset / "manifest.json").read_text())
    if split not in ("train", "test") or not np.isfinite(tolerance_px) or tolerance_px <= 0:
        raise ValueError("invalid evaluation split/tolerance")
    entries = [e for e in manifest["frames"] if e["split"] == split]
    if not entries:
        raise ValueError(f"no reviewed {split} frames exported")
    pipeline = detector if isinstance(detector, LatchPerception) else LatchPerception(
        detector, calibration or LatchCalibration(name="dataset")
    )
    detector = pipeline.detector
    # Prevent same-episode tuning leakage even if different frames were selected.
    trained_episodes = {str(t["key"]).split(":")[0] for t in detector.templates}
    if split == "test" and any(f"{e['episode']:06d}" in trained_episodes for e in entries):
        raise ValueError("held-out test episode supplied training templates")
    rows = []
    for entry in entries:
        label = entry["annotation"]
        result = dict(key=entry["key"], phase=label["phase"], events=label["events"],
                      visibility=label["visibility"], prediction=None, rejection=None,
                      contact_error_px=None, raw_contact_error_px=None,
                      finger_contact_error_px=None, bbox_iou=None,
                      contact_base_m=None, finger_reference_base_m=None,
                      finger_reference_error_m=None, metric_error=None)
        try:
            frame = load_processed_frame(dataset / entry["path"])
            observation = pipeline.observe(frame)
            prediction = observation.image
            result["prediction"] = prediction.report()
            result.update(contact_base_m=observation.contact_base_m,
                          metric_error=observation.metric_error)
            reference = pipeline.finger_reference(frame)
            if reference is not None and label["phase"] in ("touching", "pushing"):
                result["finger_reference_base_m"] = reference.tolist()
                if observation.contact_base_m is not None and observation.metric_error is None:
                    result["finger_reference_error_m"] = float(np.linalg.norm(
                        reference - observation.contact_base_m
                    ))
            if label["visibility"] in ("visible", "partial"):
                if label["points"]["contact"] is not None:
                    result["raw_contact_error_px"] = float(np.linalg.norm(
                        np.asarray(observation.raw_contact_uv) - label["points"]["contact"]
                    ))
                    result["contact_error_px"] = float(np.linalg.norm(
                        np.asarray(prediction.points["contact"]) - label["points"]["contact"]
                    ))
                if label["bbox"] is not None:
                    result["bbox_iou"] = iou(prediction.bbox, label["bbox"])
                if (label["points"]["finger_contact"] is not None
                        and label["phase"] in ("touching", "pushing")):
                    result["finger_contact_error_px"] = float(np.linalg.norm(
                        np.asarray(prediction.points["contact"]) - label["points"]["finger_contact"]
                    ))
        except PerceptionError as error:
            result["rejection"] = str(error)
        rows.append(result)
    point_rows = [(e, r) for e, r in zip(entries, rows)
                  if e["annotation"]["visibility"] in ("visible", "partial")
                  and e["annotation"]["points"]["contact"] is not None]
    errors = [r["contact_error_px"] for _, r in point_rows if r["contact_error_px"] is not None]
    positives = [r for r in rows if r["visibility"] in ("visible", "partial")]
    negatives = [r for r in rows if r["visibility"] == "absent"]
    finger_errors = [r["finger_contact_error_px"] for r in rows
                     if r["finger_contact_error_px"] is not None]
    summary = dict(
        split=split, frames=len(rows), visible_or_partial=len(positives),
        detections_on_visible=sum(r["prediction"] is not None for r in positives),
        labelled_absent=len(negatives), false_positives=sum(r["prediction"] is not None for r in negatives),
        contact_evaluable_frames=len(point_rows), contact_detected_frames=len(errors),
        contact_within_tolerance=sum(e <= tolerance_px for e in errors), tolerance_px=tolerance_px,
        contact_success_rate=(sum(e <= tolerance_px for e in errors) / len(point_rows)
                              if point_rows else None),
        contact_median_error_px=float(np.median(errors)) if errors else None,
        contact_p90_error_px=float(np.percentile(errors, 90)) if errors else None,
        visible_finger_contact_comparisons=len(finger_errors),
        finger_contact_median_error_px=float(np.median(finger_errors)) if finger_errors else None,
        note=("Pixel errors only. Error percentiles are conditional on detection; success rate "
              "includes misses. Unknown/occluded excluded. No robot-space accuracy claimed."),
    )
    return dict(summary=summary, calibration=pipeline.profile_report(), frames=rows)
