"""Phase/event-only unscrewing annotations with repeated engage/turn/reset cycles."""

import copy
import json
from pathlib import Path

from .latch_dataset import AnnotationStore, atomic_json

PHASES = (
    "unlabelled", "approach", "engaged_hold", "engaged_ccw_turn", "rotation_limit_hold",
    "retract_detach", "detached_hold", "detached_rotation_reset", "reengage", "finished", "other",
)
EVENTS = (
    "tool_engaged", "ccw_start", "ccw_stop", "rotation_limit", "detach_start", "tool_disengaged",
    "reset_start", "reset_stop", "reengage_start", "unscrewing_finished",
)
VISIBILITY = ("unknown", "visible", "partial", "occluded", "absent")
ENGAGEMENT = ("unknown", "engaged", "disengaged")


def empty_label():
    return dict(reviewed=False, phase="unlabelled", engagement="unknown", events=[],
                cycle_id=None, nut_visibility="unknown", detection_frame=False,
                phase_source="manual", notes="")


class UnscrewingStore(AnnotationStore):
    def __init__(self, recording, output):
        path = Path(output).resolve() / "annotations.json"
        if path.exists() and json.loads(path.read_text()).get("task") != "unscrewing":
            raise ValueError("choose a separate output directory for unscrewing annotations")
        super().__init__(recording, output)
        if self.data.get("task") != "unscrewing":
            self.data["task"] = "unscrewing"
            self.data["rotation_convention"] = "CCW as viewed from the tool/socket side toward the nut"
            atomic_json(self.path, self.data)

    def label(self, key):
        if key not in self.recording.rows:
            raise ValueError("unknown frame")
        with self.lock:
            return copy.deepcopy(self.data["frames"].get(key, empty_label()))

    def validate_label(self, key, label):
        if key not in self.recording.rows or not isinstance(label, dict) or set(label) != set(empty_label()):
            raise ValueError("invalid unscrewing frame/annotation fields")
        if any(type(label[k]) is not bool for k in ("reviewed", "detection_frame")):
            raise ValueError("reviewed/detection_frame must be boolean")
        if label["phase"] not in PHASES or label["engagement"] not in ENGAGEMENT:
            raise ValueError("invalid phase or engagement")
        if label["nut_visibility"] not in VISIBILITY or label["phase_source"] not in ("manual", "range"):
            raise ValueError("invalid visibility or label source")
        if (not isinstance(label["events"], list)
                or any(not isinstance(e, str) or e not in EVENTS for e in label["events"])
                or len(set(label["events"])) != len(label["events"])):
            raise ValueError("invalid unscrewing events")
        cycle = label["cycle_id"]
        if cycle is not None and (type(cycle) is not int or cycle < 1):
            raise ValueError("cycle number must be a positive integer or blank")
        if label["phase"] == "engaged_ccw_turn" and label["engagement"] != "engaged":
            raise ValueError("attached CCW turning requires engaged status")
        if label["phase"] == "detached_rotation_reset" and label["engagement"] != "disengaged":
            raise ValueError("rotation reset must be marked disengaged from the nut")
        if label["detection_frame"] and (label["nut_visibility"] != "visible" or not label["reviewed"]):
            raise ValueError("nut detection frame requires visible + reviewed; no box is needed")
        if not isinstance(label["notes"], str) or len(label["notes"]) > 4000:
            raise ValueError("invalid notes")

    def set_split(self, episode, split, revision):
        with self.lock:
            self._check_revision(revision)
            if str(episode) not in self.data["splits"] or split not in ("train", "test", "ignore"):
                raise ValueError("invalid episode split")
            self.data["splits"][str(episode)] = split
            self.data["revision"] += 1
            atomic_json(self.path, self.data)
            return self.data["revision"]

    def label_turn_range(self, episode, start, stop, cycle, revision):
        """Explicit human interval, inclusive endpoints; never infer engagement from poses."""
        if (any(type(v) is not int for v in (episode, start, stop, cycle))
                or min(episode, start, stop) < 0 or cycle < 1 or stop < start):
            raise ValueError("invalid episode/start/stop/cycle interval")
        with self.lock:
            self._check_revision(revision)
            keys = [k for k, r in sorted(self.recording.rows.items())
                    if r["episode_index"] == episode and start <= r["frame_index"] <= stop]
            if (not keys or self.recording.rows[keys[0]]["frame_index"] != start
                    or self.recording.rows[keys[-1]]["frame_index"] != stop):
                raise ValueError("both interval endpoints must exist in the selected episode")
            for key, label in self.data["frames"].items():
                row = self.recording.rows[key]
                if (row["episode_index"] == episode and label["cycle_id"] == cycle and key not in keys
                        and any(e in ("ccw_start", "ccw_stop") for e in label["events"])):
                    raise ValueError("this cycle has a turn boundary outside the requested interval; clear it first")
            changed = {}
            for key in keys:
                label = self.label(key)
                if label["cycle_id"] not in (None, cycle):
                    raise ValueError(f"interval overlaps another cycle at {key}; adjust boundaries")
                if label["phase"] not in ("unlabelled", "engaged_ccw_turn"):
                    raise ValueError(f"interval overlaps phase {label['phase']} at {key}; adjust boundaries")
                if any(e not in ("ccw_start", "ccw_stop", "tool_engaged", "rotation_limit")
                       for e in label["events"]):
                    raise ValueError(f"interval contains a detach/reset event at {key}; adjust boundaries")
                label.update(reviewed=True, phase="engaged_ccw_turn", engagement="engaged",
                             cycle_id=cycle, phase_source="range")
                label["events"] = [e for e in label["events"] if e not in ("ccw_start", "ccw_stop")]
                if key == keys[0]:
                    label["events"].append("ccw_start")
                if key == keys[-1]:
                    label["events"].append("ccw_stop")
                self.validate_label(key, label)
                changed[key] = label
            # Validate the whole interval before modifying any saved annotation.
            self.data["frames"].update(changed)
            self.data["revision"] += 1
            atomic_json(self.path, self.data)
            return dict(revision=self.data["revision"], frames=len(keys))

    def cycle_summary(self, snapshot=None):
        if snapshot is None:
            with self.lock:
                snapshot = copy.deepcopy(self.data)
        groups, unassigned = {}, []
        for key, label in snapshot["frames"].items():
            if not label["reviewed"]:
                continue
            row = self.recording.rows[key]
            cycle = label["cycle_id"]
            if cycle is None:
                if label["events"] or label["phase"] in ("engaged_ccw_turn", "detached_rotation_reset"):
                    unassigned.append(key)
                continue
            groups.setdefault((row["episode_index"], cycle), []).append((key, row, label))
        summaries = []
        for (episode, cycle), items in sorted(groups.items()):
            items.sort(key=lambda i: i[1]["frame_index"])
            events = {e: [dict(key=k, frame=r["frame_index"], timestamp=r["timestamp"])
                          for k, r, a in items if e in a["events"]] for e in EVENTS}
            start, stop = events["ccw_start"], events["ccw_stop"]
            warnings = []
            if len(start) != 1:
                warnings.append("need exactly one CCW start")
            if len(stop) != 1:
                warnings.append("need exactly one CCW stop")
            complete = len(start) == len(stop) == 1 and start[0]["frame"] <= stop[0]["frame"]
            if len(start) == len(stop) == 1 and not complete:
                warnings.append("CCW stop is before start")
            if complete:
                if any(a["engagement"] == "disengaged" and start[0]["frame"] <= r["frame_index"] <= stop[0]["frame"]
                       for _, r, a in items):
                    warnings.append("disengaged frame inside marked CCW interval")
            summaries.append(dict(episode=episode, cycle_id=cycle, events=events,
                                  reviewed_frames=len(items), ccw_bounds_complete=complete,
                                  start_frame=start[0]["frame"] if len(start) == 1 else None,
                                  stop_frame=stop[0]["frame"] if len(stop) == 1 else None,
                                  warnings=warnings))
        return dict(cycles=summaries, unassigned_event_frames=sorted(unassigned),
                    note="Human phase/interval labels, not measured nut angle or proof of socket engagement")

    def remove_turn(self, episode, cycle, revision):
        """Remove a mistaken turn while retaining clear-nut selections and other labels."""
        if (type(episode) is not int or episode not in self.recording.episodes
                or (cycle is not None and (type(cycle) is not int or cycle < 1))):
            raise ValueError("invalid episode/turn")
        with self.lock:
            self._check_revision(revision)
            changed = {}
            for key, saved in self.data["frames"].items():
                if self.recording.rows[key]["episode_index"] != episode or saved["cycle_id"] != cycle:
                    continue
                if (saved["phase"] != "engaged_ccw_turn"
                        and not any(e in ("ccw_start", "ccw_stop") for e in saved["events"])):
                    continue
                label = copy.deepcopy(saved)
                label["events"] = [e for e in label["events"] if e not in ("ccw_start", "ccw_stop")]
                if label["phase"] == "engaged_ccw_turn":
                    label.update(phase="unlabelled", engagement="unknown", phase_source="manual")
                if not label["events"] and label["phase"] == "unlabelled":
                    label["cycle_id"] = None
                    label["reviewed"] = bool(label["detection_frame"] or label["notes"]
                                              or label["nut_visibility"] != "unknown")
                self.validate_label(key, label)
                changed[key] = label
            if not changed:
                raise ValueError("turn not found")
            self.data["frames"].update(changed)
            self.data["revision"] += 1
            atomic_json(self.path, self.data)
            return dict(revision=self.data["revision"])

    def export(self):
        # Hold the store lock so copied labels, cycles and detection selection
        # belong to exactly the same revision even if another tab tries to save.
        with self.lock:
            snapshot = copy.deepcopy(self.data)
            cycles = self.cycle_summary(snapshot)
            folder = super().export()
            manifest_path = folder / "manifest.json"
            pending = folder / "manifest.pending.json"
            manifest_path.rename(pending)
            manifest = json.loads(pending.read_text())
            candidates = [dict(key=e["key"], episode=e["episode"], frame=e["frame"],
                               path=e["path"], split=e["split"])
                          for e in manifest["frames"] if e["annotation"]["detection_frame"]]
            atomic_json(folder / "cycles.json", cycles)
            atomic_json(folder / "nut_detection_frames.json", dict(
                frames=candidates, note="Operator-selected clear views; no automatic nut detection performed",
            ))
            with (folder / "motion_readbacks.jsonl").open("w") as stream:
                for key, row in sorted(self.recording.rows.items()):
                    readbacks = row.get("readbacks", {})
                    sample = dict(key=key, timestamp=row["timestamp"],
                                  motion=readbacks.get("motion"), state=readbacks.get("state"))
                    stream.write(json.dumps(sample, allow_nan=False)+"\n")
            manifest.update(task="unscrewing", cycles_path="cycles.json",
                            nut_detection_frames_path="nut_detection_frames.json",
                            motion_readbacks_path="motion_readbacks.jsonl",
                            rotation_convention=snapshot["rotation_convention"],
                            robot_pose_note="Recorded flange/TCP is not automatically the socket mouth or nut pose")
            atomic_json(manifest_path, manifest)
            pending.unlink()
            return folder
