"""Dependency-free local 3D rehearsal viewer. GET-only; never commands hardware."""

import json
import threading
import time
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from .geometry import points, rotation, transform


def local_transform(element):
    t = transform(translation=np.fromstring(element.get("pos", "0 0 0"), sep=" "))
    if element.get("euler"):
        angles = np.radians(np.fromstring(element.get("euler"), sep=" "))
        t[:3, :3] = (
            rotation([1, 0, 0], angles[0])
            @ rotation([0, 1, 0], angles[1])
            @ rotation([0, 0, 1], angles[2])
        )
    if element.get("quat"):
        w, x, y, z = np.fromstring(element.get("quat"), sep=" ")
        t[:3, :3] = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
    return t


def scene_geometry(path, model):
    root = ET.parse(path).getroot()
    colors = {
        a.get("name"): [int(float(x) * 255) for x in a.get("rgba", ".4 .4 .4 1").split()[:3]]
        for a in root.findall("./asset/material")
    }
    result = []

    def visit(body, parent, group):
        name = body.get("name", "")
        if name == "robot_pedestal":
            return  # robot base is always the measured base-frame origin
        t = parent @ local_transform(body)
        if name == "door":
            t, group = np.eye(4), "door"
        elif name == "lock_handle":
            t, group = np.eye(4), "latch"
        elif name == "sensor_module":
            t = np.linalg.inv(model.door_transform(0)) @ t
            group = "door"
        for geom in body.findall("geom"):
            if geom.get("type", "sphere") != "box":
                continue
            local = t @ local_transform(geom)
            half = np.fromstring(geom.get("size"), sep=" ")
            vertices = np.array(
                [
                    [x, y, z]
                    for x in [-half[0], half[0]]
                    for y in [-half[1], half[1]]
                    for z in [-half[2], half[2]]
                ]
            )
            result.append(
                dict(
                    group=group,
                    vertices=points(local, vertices).tolist(),
                    color=colors.get(geom.get("material"), [100, 110, 125]),
                )
            )
        for child in body.findall("body"):
            visit(child, t, group)

    for body in root.findall("./worldbody/body"):
        visit(body, np.eye(4), "machine")
    return result


class PreviewServer:
    def __init__(self, model, scene_path, port=0):
        self.lock = threading.Lock()
        self._served_token = None
        self._served_at = 0.0
        self.state = dict(
            status="idle",
            plan=None,
            geometry=scene_geometry(scene_path, model),
            hinge=model.hinge.tolist(),
            latch_pivot=model.latch_pivot.tolist(),
            hinge_axis=model.hinge_axis.tolist(),
            latch_axis=model.latch_axis.tolist(),
        )
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    payload = Path(__file__).with_name("preview.html").read_bytes()
                    content_type = "text/html; charset=utf-8"
                elif self.path.startswith("/state"):
                    with parent.lock:
                        payload = json.dumps(parent.state, allow_nan=False).encode()
                        if parent.state["plan"] is not None:
                            parent._served_token = parent.state["plan"]["token"]
                            parent._served_at = time.monotonic()
                    content_type = "application/json"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def show(self, plan):
        with self.lock:
            self.state.update(status="waiting for ENTER in terminal", plan=plan.payload())
            self._served_token = None

    def was_viewed(self, token):
        with self.lock:
            return self._served_token == token and time.monotonic() - self._served_at < 10.0

    def status(self, value):
        with self.lock:
            self.state["status"] = value

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
