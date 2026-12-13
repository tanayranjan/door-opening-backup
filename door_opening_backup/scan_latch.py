"""Run shared perception on every source frame, independently of annotation visibility.

This is a diagnostic scan, not an accuracy benchmark without independent labels.
Unknown/unlabelled visibility is never converted to 'absent' or 'occluded'.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

from .latch_dataset import atomic_json
from .latch_perception import LatchPerception
from .perception import PerceptionError
from .recordings import Recording


def scan_recording(recording, perception, output, annotations=None):
    output = Path(output).resolve()
    if output == recording.path or output.is_relative_to(recording.path):
        raise ValueError("scan output must be outside original recording")
    labels = {}
    if annotations:
        manifest = json.loads((Path(annotations) / "manifest.json").read_text())
        if manifest["fingerprint"] != recording.fingerprint:
            raise ValueError("annotations belong to a different source recording")
        labels = {e["key"]: e["annotation"] for e in manifest["frames"]}
    output.mkdir(parents=True, exist_ok=True)
    counts, by_visibility, episodes = Counter(), {}, {}
    temporary = output / "predictions.jsonl.tmp"
    with temporary.open("w") as stream:
        for number, key in enumerate(recording.keys, 1):
            source = recording.rows[key]
            label = labels.get(key)
            visibility = label["visibility"] if label else "unlabelled"
            row = dict(key=key, episode=source["episode_index"], frame=source["frame_index"],
                       timestamp=source["timestamp"], annotation=label,
                       visibility_label=visibility, observation=None, reason=None,
                       accuracy_scored=False)
            try:
                frame = recording.frame(key)
            except (ValueError, FileNotFoundError, cv2.error) as error:
                row.update(status="input_error", reason=str(error))
            else:
                try:
                    # Deliberately do not pass visibility, event labels, or a GT box.
                    observation = perception.observe(frame)
                    row.update(status="predicted", observation=observation.report())
                except PerceptionError as error:
                    row.update(status="rejected", reason=str(error))
            counts[row["status"]] += 1
            by_visibility.setdefault(visibility, Counter())[row["status"]] += 1
            episodes.setdefault(str(source["episode_index"]), Counter())[row["status"]] += 1
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            if number % 50 == 0:
                print(f"Scanned {number}/{len(recording.keys)} frames", flush=True)
    temporary.replace(output / "predictions.jsonl")
    summary = dict(
        status="completed", frames=len(recording.keys), counts=dict(counts),
        episodes={k: dict(v) for k, v in episodes.items()},
        by_visibility_label={k: dict(v) for k, v in by_visibility.items()},
        annotated_frames=len(labels), calibration=perception.profile_report(),
        fingerprint=recording.fingerprint,
        note=("Diagnostic predictions/rejections, not detection accuracy. Every source frame "
              "was attempted. Annotation visibility was not used to suppress inference. "
              "Unlabelled frames have unknown visibility; rejections do not prove occlusion. "
              "Predictions on labelled occluded frames require manual review."),
    )
    atomic_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--annotations-export", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output/latch-scan"))
    args = parser.parse_args(argv)
    report = scan_recording(Recording(args.recording),
                            LatchPerception.load(args.model, args.calibration),
                            args.output, args.annotations_export)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
