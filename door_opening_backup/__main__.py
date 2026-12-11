"""Offline analysis and simulation. Live inspection is strictly read-only."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from .controller import DoorOpeningTask
from .hardware import HardwareBackend
from .marker_backend import MarkerDemoBackend, MarkerHardwareBackend
from .markers import MarkerDetector, MarkerLayout, door_estimate, print_markers
from .model import DEFAULT_SCENE, MachineModel
from .perception import DoorDetector
from .planning import ArcPlanner, Settings
from .preview import PreviewServer
from .review import AutomaticSimulationReview, TerminalReview
from .synthetic import DemoBackend

DEFAULT_LAYOUT = Path(__file__).resolve().parents[1] / "markers/layout.example.json"


def load_frame(path):
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            frame = json.loads(str(data["meta"]))
            frame.update(color=data["color"].copy(), depth=data["depth"].copy())
        return frame
    prefix = str(path).removesuffix("_meta.json")
    frame = json.loads(Path(prefix + "_meta.json").read_text())
    color = cv2.imread(prefix + "_color.png", cv2.IMREAD_COLOR)
    depth = cv2.imread(prefix + "_depth.png", cv2.IMREAD_UNCHANGED)
    if color is None or depth is None:
        raise ValueError("recording needs PREFIX_color.png, PREFIX_depth.png and PREFIX_meta.json")
    frame.update(color=cv2.cvtColor(color, cv2.COLOR_BGR2RGB), depth=depth)
    return frame


def save_report(report, path):
    text = json.dumps(report, indent=2, allow_nan=False)
    if path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
        print(f"Report: {path}")
    else:
        print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--settings", type=Path, help="JSON overrides of Settings")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser(
        "demo", help="kinematic controller + synthetic RGB-D; no robot connection"
    )
    demo.add_argument(
        "--ideal-observations", action="store_true", help="skip synthetic image fitting"
    )
    demo.add_argument("--pop-angle", type=float, default=15.0)
    demo.add_argument("--seat-angle", type=float, default=95.0)
    demo.add_argument("--fault", choices=["switch", "slip", "retention"])
    demo.add_argument("--output", type=Path)
    demo.add_argument(
        "--auto", action="store_true", help="offline simulation only: bypass ENTER gates"
    )
    demo.add_argument(
        "--preview-port", type=int, default=8765, help="loopback viewer port; 0 chooses a free port"
    )
    detect = sub.add_parser("detect", help="estimate door from recorded RGB-D")
    detect.add_argument("frame", type=Path, help="NPZ or recording prefix")
    detect.add_argument("--roi", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"))
    detect.add_argument("--mask", type=Path, help="optional aligned instance mask PNG")
    detect.add_argument("--output", type=Path)
    detect.add_argument("--overlay", type=Path)
    inspect = sub.add_parser("inspect", help="read RGB-D from hardware; sends NO motion commands")
    inspect.add_argument("--url", default="http://localhost:8080")
    inspect.add_argument("--roi", nargs=4, type=int)
    inspect.add_argument("--output", type=Path)
    plan = sub.add_parser("plan", help="export geometric arc preview; no robot connection")
    plan.add_argument("--machine-pose", type=Path, help="JSON 4x4 T_base_machine; default identity")
    plan.add_argument("--entry-angle", type=float, default=15.0)
    plan.add_argument("--output", type=Path)
    marker_print = sub.add_parser(
        "markers-print", help="generate marker PNGs and physical print sizes"
    )
    marker_print.add_argument("--marker-layout", type=Path, default=DEFAULT_LAYOUT)
    marker_print.add_argument("--output-dir", type=Path, default=Path("output/markers"))
    for command in (demo, detect, inspect):
        command.add_argument(
            "--localization", choices=["marker-free", "markers"], default="marker-free"
        )
        command.add_argument("--marker-layout", type=Path, default=DEFAULT_LAYOUT)
    args = parser.parse_args(argv)
    model = MachineModel.from_mjcf(args.scene)
    settings = Settings(**(json.loads(args.settings.read_text()) if args.settings else {}))
    settings.validate(model)
    if args.command == "markers-print":
        layout = MarkerLayout(args.marker_layout, allow_example=True)
        save_report(print_markers(layout, args.output_dir), None)
        return 0
    if args.command == "demo":
        backend_class, options = DemoBackend, {}
        if args.localization == "markers":
            backend_class = MarkerDemoBackend
            options["layout"] = MarkerLayout(args.marker_layout, allow_example=True)
        backend = backend_class(
            model,
            pop_angle_deg=args.pop_angle,
            seat_angle_deg=args.seat_angle,
            switch_fault=args.fault == "switch",
            slip=args.fault == "slip",
            lose_retention=args.fault == "retention",
            use_images=not args.ideal_observations,
            **options,
        )
        with ExitStack() as stack:
            if args.auto:
                reviewer = AutomaticSimulationReview()
            else:
                preview = stack.enter_context(PreviewServer(model, args.scene, args.preview_port))
                reviewer = TerminalReview(preview)
                print(f"Open {preview.url} for the looping next-step rehearsal.", flush=True)
            task = DoorOpeningTask(model, backend, settings, reviewer=reviewer)
            try:
                report = task.run()
                code = 0
            except (Exception, KeyboardInterrupt) as exc:
                report = dict(status="aborted", reason=str(exc), events=task.events)
                code = 2
            report["review_audit"] = getattr(reviewer, "audit", [])
        report.update(
            simulation="kinematic stand-in; no contact physics/IK/collision validation",
            uses_synthetic_images=not args.ideal_observations,
            motion_count=len(backend.motions),
            stopped=backend.stopped,
            localization=args.localization,
            supervised=not args.auto,
        )
        save_report(report, args.output)
        print(f"Demo: {report['status']}; {len(backend.motions)} motion segments")
        return code
    if args.command == "plan":
        machine = np.asarray(
            json.loads(args.machine_pose.read_text()) if args.machine_pose else np.eye(4), float
        )
        planner = ArcPlanner(model, settings)
        entry_angle = -np.radians(args.entry_angle)
        entry = planner.entry_poses(machine, entry_angle)
        latch_angles = np.linspace(0, settings.unlock_angle_rad, 100)
        door_angles = np.linspace(entry_angle, -settings.max_door_angle_rad, 600)
        report = dict(
            units="metres/radians; T_base_TCP matrices",
            executable=False,
            latch=[planner.latch_pose(machine, 0, a).tolist() for a in latch_angles],
            entry=[t.tolist() for t in entry],
            door=[planner.door_pose(machine, a).tolist() for a in door_angles],
            note="Geometric preview only. Backend must plan full arm and guard contact.",
        )
        save_report(report, args.output)
        return 0
    if args.command == "inspect":
        # Reuse the unmodified organiser client; bootstrap sibling checkout if not installed.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "team-blue"))
        from team_solution.hw_client import HardwareClient

        backend_class, options = HardwareBackend, {}
        if args.localization == "markers":
            backend_class = MarkerHardwareBackend
            options["layout"] = MarkerLayout(args.marker_layout)
        backend = backend_class(HardwareClient(args.url), model, settings, roi=args.roi, **options)
        estimate = backend.observe_door()
        save_report(estimate.report(), args.output)
        return 0
    frame = load_frame(args.frame)
    mask = None
    if args.mask:
        mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError("could not read supplied instance mask")
    if args.localization == "markers":
        detector = MarkerDetector(MarkerLayout(args.marker_layout))
        found = detector.image_corners(frame)
        fixed = detector.estimate_closed_machine(frame, model, detected=found)
        door = detector.estimate_hinged(frame, "door", fixed.pose, model, detected=found)
        estimate = door_estimate(door)
        report = dict(
            machine=fixed.report(),
            door=door.report(),
            angle_rad=model.angle_from_door(fixed.pose, door.pose),
        )
    else:
        estimate = DoorDetector(model, roi=args.roi).detect(frame, mask=mask)
        report = estimate.report()
    save_report(report, args.output)
    if args.overlay:
        overlay = frame["color"].copy()
        if len(estimate.corners_uv):
            cv2.polylines(
                overlay, [np.rint(estimate.corners_uv).astype(np.int32)], True, (0, 255, 0), 2
            )
        if args.localization == "markers":
            for corners in found.values():
                cv2.polylines(overlay, [np.rint(corners).astype(np.int32)], True, (0, 255, 0), 2)
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.overlay), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)):
            raise OSError("could not write overlay")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
