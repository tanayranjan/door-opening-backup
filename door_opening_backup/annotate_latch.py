"""Local recording annotation tool. No robot connection or hardware commands."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .latch_dataset import (
    EVENTS, PHASES, POINTS, VISIBILITY, AnnotationStore, atomic_json,
    evaluate_processed, train_processed,
)
from .latch_perception import LatchCalibration, LatchPerception
from .perception import PerceptionError
from .recordings import Recording, load_processed_frame


class AnnotationApp:
    def __init__(self, recording, output, calibration=None, model=None):
        self.recording = Recording(recording)
        self.store = AnnotationStore(self.recording, output)
        self.detector = None
        self.model_revision = None
        self.calibration = calibration or LatchCalibration(name="dataset")
        self.perception = None
        self.model_path = str(Path(model).resolve()) if model else None
        if model:
            self.perception = LatchPerception.load(model)
            self.perception.calibration = self.calibration
            self.detector = self.perception.detector

    def index(self):
        with self.store.lock:
            return dict(
                recording=self.recording.path.name, output=str(self.store.output),
                revision=self.store.data["revision"], splits=self.store.data["splits"].copy(),
                events=EVENTS, phases=PHASES, points=POINTS, visibility=VISIBILITY,
                model_revision=self.model_revision,
                model_path=self.model_path, model_loaded=self.perception is not None,
                calibration=self.calibration.name,
                frames=[dict(key=key, episode=row["episode_index"], frame=row["frame_index"],
                             timestamp=row["timestamp"], annotation=self.store.label(key))
                        for key, row in sorted(self.recording.rows.items())],
            )

    def frame_info(self, key):
        frame = self.recording.frame(key)
        metadata = {k: v for k, v in frame.items() if k not in ("color", "depth")}
        return dict(label=self.store.label(key), metadata=metadata,
                    width=frame["color"].shape[1], height=frame["color"].shape[0])

    def image(self, key, depth=False):
        frame = self.recording.frame(key)
        if depth:
            z = frame["depth"]
            image = cv2.applyColorMap(np.uint8(np.clip(z / 3., 0, 1) * 255), cv2.COLORMAP_TURBO)
            image[z <= 0] = 0
        else:
            image = cv2.cvtColor(frame["color"], cv2.COLOR_RGB2BGR)
        success, buffer = cv2.imencode(".png", image)
        if not success:
            raise ValueError("could not encode frame image")
        return buffer.tobytes()

    def build(self):
        with self.store.lock:
            detector = self.store.build_detector()
            path = self.store.output / "latch_model.npz"
            detector.save(path)
            self.detector, self.model_revision = detector, self.store.data["revision"]
            self.perception = LatchPerception(detector, self.calibration)
            self.model_path = str(path)
        return dict(path=str(path), templates=len(detector.templates), revision=self.model_revision)

    def predict(self, key):
        if self.detector is None:
            raise ValueError("mark training templates and click Build detector first")
        try:
            observation = self.perception.observe(self.recording.frame(key))
            return dict(prediction=observation.image.report(), localization=observation.report())
        except PerceptionError as error:
            return dict(prediction=None, rejection=str(error))

    def evaluate(self):
        folder = self.store.export()
        detector = train_processed(folder, folder / "latch_model.npz")
        result = evaluate_processed(folder, detector, calibration=self.calibration)
        atomic_json(folder / "evaluation.json", result)
        return dict(path=str(folder / "evaluation.json"), summary=result["summary"],
                    calibration=result["calibration"])


def handler_for(app):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, content_type="application/json", status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def json(self, value, status=200):
            self.reply(json.dumps(value, allow_nan=False).encode(), status=status)

        def do_GET(self):
            try:
                url = urlparse(self.path)
                query = parse_qs(url.query)
                if url.path == "/":
                    self.reply(Path(__file__).with_name(
                        getattr(app, "page_name", "annotate_latch.html")
                    ).read_bytes(),
                               "text/html; charset=utf-8")
                elif url.path == "/api/index":
                    self.json(app.index())
                elif url.path == "/api/frame":
                    self.json(app.frame_info(query["key"][0]))
                elif url.path == "/api/image":
                    self.reply(app.image(query["key"][0], query.get("depth") == ["1"]), "image/png")
                else:
                    self.json({"error": "not found"}, 404)
            except (ValueError, KeyError, FileNotFoundError) as error:
                self.json({"error": str(error)}, 400)

        def do_POST(self):
            try:
                allowed = getattr(app, "allowed_actions", None)
                if allowed is not None and self.path not in allowed:
                    self.json({"error": "not found"}, 404)
                    return
                # Only this local application's browser origin may mutate labels.
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).netloc != self.headers.get("Host"):
                    raise ValueError("cross-origin annotation writes are not allowed")
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("expected application/json")
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 100_000:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(size))
                extra = getattr(app, "extra_actions", {})
                if self.path in extra:
                    self.json(extra[self.path](payload))
                elif self.path == "/api/save":
                    self.json(dict(revision=app.store.save_label(
                        payload["key"], payload["label"], payload["revision"],
                    )))
                elif self.path == "/api/split":
                    self.json(dict(revision=app.store.set_split(
                        payload["episode"], payload["split"], payload["revision"],
                    )))
                elif self.path == "/api/build":
                    self.json(app.build())
                elif self.path == "/api/predict":
                    self.json(app.predict(payload["key"]))
                elif self.path == "/api/export":
                    self.json(dict(path=str(app.store.export())))
                elif self.path == "/api/evaluate":
                    self.json(app.evaluate())
                else:
                    self.json({"error": "not found"}, 404)
            except (ValueError, KeyError, TypeError, FileNotFoundError) as error:
                self.json({"error": str(error)}, 400)
            except Exception as error:
                self.json({"error": f"operation failed: {error}"}, 500)

        def log_message(self, *_):
            pass

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="browse and annotate the original recording read-only")
    serve.add_argument("recording", type=Path)
    serve.add_argument("--output", type=Path, default=Path("output/latch-review"))
    serve.add_argument("--port", type=int, default=8770)
    serve.add_argument("--calibration", type=Path)
    serve.add_argument("--model", type=Path, help="load a saved detector for prediction without training")
    train = sub.add_parser("train", help="build image templates from processed training labels")
    train.add_argument("dataset", type=Path)
    train.add_argument("--model", type=Path, required=True)
    evaluate = sub.add_parser("evaluate", help="score held-out processed frames")
    evaluate.add_argument("dataset", type=Path)
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--tolerance-px", type=float, default=10.)
    evaluate.add_argument("--calibration", type=Path)
    predict = sub.add_parser("predict", help="same image detector on any recorded/Isaac NPZ frame")
    predict.add_argument("frame", type=Path)
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--calibration", type=Path)
    args = parser.parse_args(argv)
    if args.command == "serve":
        app = AnnotationApp(args.recording, args.output,
                            LatchCalibration.load(args.calibration) if args.calibration else None,
                            model=args.model)
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(app)) as server:
            print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
            print(f"Original recording stays read-only. Labels: {app.store.path}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    elif args.command == "train":
        detector = train_processed(args.dataset, args.model)
        print(f"Saved {len(detector.templates)} training templates to {args.model}")
    elif args.command == "evaluate":
        report = evaluate_processed(args.dataset, LatchPerception.load(args.model, args.calibration),
                                    tolerance_px=args.tolerance_px)
        atomic_json(args.output, report)
        print(json.dumps(report["summary"], indent=2))
    else:
        try:
            result = LatchPerception.load(args.model, args.calibration).observe(
                load_processed_frame(args.frame)
            )
            print(json.dumps(result.report(), indent=2))
        except PerceptionError as error:
            print(json.dumps({"prediction": None, "rejection": str(error)}))
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
