"""Browse unscrewing recordings and label attached CCW turns, resets and clear nut frames.

No drawing, detector training, robot connection or automatic browser launch.
"""

import argparse
from http.server import ThreadingHTTPServer
from pathlib import Path

from .annotate_latch import AnnotationApp, handler_for
from .recordings import Recording
from .unscrewing_dataset import EVENTS, PHASES, VISIBILITY, ENGAGEMENT, UnscrewingStore


class UnscrewingApp(AnnotationApp):
    # Reuse only the read-only RGB/depth/metadata viewer and HTTP infrastructure.
    page_name = "annotate_unscrewing.html"
    allowed_actions = {"/api/save", "/api/split", "/api/export", "/api/turn-range"}

    def __init__(self, recording, output):
        self.recording = Recording(recording)
        self.store = UnscrewingStore(self.recording, output)
        self.extra_actions = {"/api/turn-range": self.turn_range}

    def index(self):
        with self.store.lock:
            return dict(
                task="unscrewing", recording=self.recording.path.name, output=str(self.store.output),
                revision=self.store.data["revision"], splits=self.store.data["splits"].copy(),
                events=EVENTS, phases=PHASES, visibility=VISIBILITY, engagement=ENGAGEMENT,
                cycles=self.store.cycle_summary(),
                frames=[dict(key=key, episode=row["episode_index"], frame=row["frame_index"],
                             timestamp=row["timestamp"], annotation=self.store.label(key))
                        for key, row in sorted(self.recording.rows.items())],
            )

    def turn_range(self, payload):
        return self.store.label_turn_range(payload["episode"], payload["start"], payload["stop"],
                                           payload["cycle"], payload["revision"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("serve", "export"):
        sub = commands.add_parser(name)
        sub.add_argument("recording", type=Path)
        sub.add_argument("--output", type=Path,
                         help="annotation folder; defaults to output/unscrewing-review/RECORDING")
        if name == "serve":
            sub.add_argument("--port", type=int, default=8773)
    args = parser.parse_args(argv)
    output = args.output or Path("output/unscrewing-review") / args.recording.resolve().name
    app = UnscrewingApp(args.recording, output)
    if args.command == "export":
        print(app.store.export())
        return 0
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(app)) as server:
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        print(f"Autosaved labels: {app.store.path}", flush=True)
        print("No boxes needed. Cycle numbers restart independently within each episode.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
