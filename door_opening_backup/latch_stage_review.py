"""Read-only browser RGB/depth preview plus terminal ENTER gates for simulation."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .latch_dataset import atomic_json
from .recordings import save_frame


PAGE = b'''<!doctype html><meta charset="utf-8"><title>Latch simulation observation</title>
<style>body{background:#121923;color:#edf2f7;font:16px system-ui;margin:24px}h1{font-size:24px}.images{display:flex;gap:16px;flex-wrap:wrap}.images section{flex:1;min-width:320px}img{width:100%;border:1px solid #536078}pre{white-space:pre-wrap;background:#202c3b;padding:16px}.note{color:#ffd78a}</style>
<h1 id="title">Waiting for simulation stage</h1><p class="note">Images show the last captured observation, not live video. Review here; press ENTER in the terminal to continue. This page cannot command motion.</p>
<div class="images"><section><h2>RGB + predicted latch box</h2><img id="rgb"></section><section><h2>Depth + predicted latch box</h2><img id="depth"><p>Depth display 0-3 m; black means no reading. Unclipped metric depth is saved separately.</p></section></div>
<pre id="details"></pre><script>let version=-1;async function poll(){try{const r=await fetch('/stage');const s=await r.json();if(s.version!==version){version=s.version;document.getElementById('title').textContent=s.name;document.getElementById('details').textContent=JSON.stringify(s,null,2);for(const id of ['rgb','depth']){document.getElementById(id).hidden=!s.has_image;if(s.has_image)document.getElementById(id).src='/'+id+'.png?v='+version;}}}catch(e){document.getElementById('title').textContent='Preview disconnected: '+e.message}setTimeout(poll,750)}poll();</script>'''


class StagePreview:
    def __init__(self, output, port=8772):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.state = dict(version=0, name="Waiting", has_image=False)
        self.images = {}
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                url = urlparse(self.path)
                with parent.lock:
                    status, kind = 200, "application/json"
                    if url.path == "/":
                        payload, kind = PAGE, "text/html; charset=utf-8"
                    elif url.path == "/stage":
                        payload = json.dumps(parent.state).encode()
                    elif url.path in ("/rgb.png", "/depth.png"):
                        if parse_qs(url.query).get("v") != [str(parent.state["version"])]:
                            status, payload = 409, b'{"error":"stage changed; refresh preview"}'
                        else:
                            payload = parent.images.get(url.path)
                            kind = "image/png"
                            if payload is None:
                                status, kind, payload = 404, "application/json", b'{}'
                    else:
                        status, payload = 404, b'{}'
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def publish(self, name, plan, frame=None, observation=None):
        with self.lock:
            version = self.state["version"]+1
            directory = self.output / f"stage-{version:03d}"
            directory.mkdir()
            state = dict(version=version, name=name, plan=plan, has_image=frame is not None,
                         observation=observation.report() if observation else None,
                         note="MuJoCo physics remains paused while awaiting ENTER")
            images = {}
            if frame is not None:
                save_frame(directory / "observation.npz", frame)
                rgb = cv2.cvtColor(frame["color"], cv2.COLOR_RGB2BGR)
                depth = np.asarray(frame["depth"], float)*frame["depth_scale"]
                valid = np.isfinite(depth) & (depth > 0)
                scaled = np.zeros(depth.shape, np.uint8)
                scaled[valid] = np.uint8(np.clip(depth[valid]/3., 0, 1)*255)
                depth_image = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
                depth_image[~valid] = 0
                for key, image in (("rgb", rgb), ("depth", depth_image)):
                    if observation:
                        x0, y0, x1, y1 = map(int, observation.image.bbox)
                        cv2.rectangle(image, (x0, y0), (x1, y1), (0, 255, 255), 2)
                        uv = tuple(np.rint(observation.image.points["contact"]).astype(int))
                        cv2.drawMarker(image, uv, (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
                    success, buffer = cv2.imencode(".png", image)
                    if not success:
                        raise RuntimeError("could not encode observation preview")
                    data = buffer.tobytes()
                    (directory / (key+".png")).write_bytes(data)
                    images["/"+key+".png"] = data
            atomic_json(directory / "stage.json", state)
            self.state, self.images = state, images
            return version


class TerminalStageReview:
    def __init__(self, preview, *, automatic=False, read=input):
        self.preview, self.automatic, self.read = preview, automatic, read
        self.audit = []

    def perform(self, name, plan, execute, *, frame=None, observation=None):
        version = self.preview.publish(name, plan, frame, observation)
        print(f"\n{name}: {self.preview.url} — review stage {version}", flush=True)
        if not self.automatic:
            while True:
                try:
                    answer = self.read("ENTER to execute this stage; q then ENTER to abort: ")
                except EOFError as error:
                    raise RuntimeError("confirmation input closed; simulation aborted") from error
                if answer == "":
                    break
                if answer.strip().lower() in ("q", "stop", "abort"):
                    raise RuntimeError("simulation aborted by operator")
                print("Only a blank ENTER confirms.")
        self.audit.append(dict(stage=version, name=name, automatic=self.automatic))
        return execute()
