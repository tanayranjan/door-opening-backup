"""Run with Isaac Sim's Python (5.x Camera/Replicator API), not the MuJoCo venv.

    /path/to/isaac-sim/python.sh -m door_opening_backup.isaac_worker

    Headless by default. No PhysX objects, articulations or simulation stepping:
    all visible geom transforms are supplied by MuJoCo on each render request.
    Kit/USD/Replicator calls stay on the main thread, including HTTP handling.
"""

import argparse
import hashlib
import io
import json
import math
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from .rgbd_sensor import CameraConfig


def rigid_matrices(value, shape):
    array = np.asarray(value, dtype=float)
    if (array.shape != shape or not np.isfinite(array).all()
            or not np.allclose(array[..., 3, :], [0, 0, 0, 1])
            or not np.allclose(np.swapaxes(array[..., :3, :3], -1, -2)
                               @ array[..., :3, :3], np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(array[..., :3, :3]), 1, atol=1e-5)):
        raise ValueError("invalid scene/camera rigid transforms")
    return array


class RTXRenderer:
    def __init__(self, app, *, subframes=4, warmup_frames=2, materials=None, intensity=800):
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

        self.app, self.rep = app, rep
        self.Gf, self.Sdf, self.UsdGeom = Gf, Sdf, UsdGeom
        self.UsdShade, self.Vt = UsdShade, Vt
        omni.usd.get_context().new_stage()
        self.stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.stage.SetDefaultPrim(UsdGeom.Xform.Define(self.stage, "/World").GetPrim())
        dome = UsdLux.DomeLight.Define(self.stage, "/World/EnvironmentLight")
        dome.CreateIntensityAttr(float(intensity))
        sun = UsdLux.DistantLight.Define(self.stage, "/World/KeyLight")
        sun.CreateIntensityAttr(float(intensity) * .5)
        sun.AddRotateXYZOp().Set(Gf.Vec3f(25, -35, -20))
        self.subframes, self.warmup_frames = subframes, warmup_frames
        self.materials = materials or {}
        self.camera = None
        self.scene_id = None
        self.last_frame = -1
        self.ops = []

    def _material(self, path, item):
        S, G, sdf = self.UsdShade, self.Gf, self.Sdf
        overrides = self.materials.get(item["material"], {})
        material = S.Material.Define(self.stage, path)
        shader = S.Shader.Define(self.stage, path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        color = overrides.get("base_color", item["rgba"][:3])
        shader.CreateInput("diffuseColor", sdf.ValueTypeNames.Color3f).Set(G.Vec3f(*color))
        shader.CreateInput("roughness", sdf.ValueTypeNames.Float).Set(
            float(overrides.get("roughness", item["roughness"]))
        )
        shader.CreateInput("metallic", sdf.ValueTypeNames.Float).Set(
            float(overrides.get("metallic", item["metallic"]))
        )
        shader.CreateInput("opacity", sdf.ValueTypeNames.Float).Set(float(item["rgba"][3]))
        shader.CreateOutput("surface", sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material

    def load_scene(self, payload):
        with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
            meta = json.loads(str(arrays["meta"].item()))
            if meta["protocol"] != 1:
                raise ValueError("unsupported bridge protocol")
            config = CameraConfig(**meta["camera"])
            if self.camera is not None and meta["camera"] != self.camera_config:
                raise ValueError("restart worker to change camera calibration/resolution")
            self.scene_id = None
            self.stage.RemovePrim("/World/Scene")
            self.UsdGeom.Xform.Define(self.stage, "/World/Scene")
            self.ops = []
            ids = [g["id"] for g in meta["geoms"]]
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate geometry IDs")
            for index, item in enumerate(meta["geoms"]):
                path = f"/World/Scene/G{index}"
                xform = self.UsdGeom.Xform.Define(self.stage, path)
                xform.GetPrim().SetCustomDataByKey("mujoco_name", item["name"])
                xform.GetPrim().SetCustomDataByKey("mujoco_body", item["body"] or "world")
                self.ops.append(xform.AddTransformOp())
                self._geometry(path + "/Shape", item, arrays)
            if self.camera is None:
                self._create_camera(config)
                self.camera_config = meta["camera"]
        self.scene_id = uuid.uuid4().hex
        self.last_frame = -1
        return dict(protocol=1, scene_id=self.scene_id, digest=hashlib.sha256(payload).hexdigest())

    def _geometry(self, path, item, arrays):
        U, G = self.UsdGeom, self.Gf
        kind, size = item["kind"], item["size"]
        if kind in (0, 7):
            prim = U.Mesh.Define(self.stage, path)
            if kind == 7:
                mesh = item["mesh"]
                vertices = np.asarray(arrays[f"vertices_{mesh}"], dtype=np.float32)
                faces = np.asarray(arrays[f"faces_{mesh}"], dtype=np.int32)
                if (vertices.ndim != 2 or vertices.shape[1] != 3
                        or faces.ndim != 2 or faces.shape[1] != 3
                        or not np.isfinite(vertices).all()
                        or faces.min() < 0 or faces.max() >= len(vertices)):
                    raise ValueError("invalid mesh vertex/face buffers")
            else:
                x, y = size[0] or 8., size[1] or 8.
                vertices = np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]], np.float32)
                faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
            prim.CreatePointsAttr(self.Vt.Vec3fArray.FromNumpy(vertices))
            prim.CreateFaceVertexCountsAttr([3] * len(faces))
            prim.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
            prim.CreateSubdivisionSchemeAttr("none")
        elif kind == 6:
            prim = U.Cube.Define(self.stage, path)
            prim.CreateSizeAttr(2.)
            prim.AddScaleOp().Set(G.Vec3f(*size))
        elif kind in (2, 4):
            prim = U.Sphere.Define(self.stage, path)
            prim.CreateRadiusAttr(1.)
            prim.AddScaleOp().Set(G.Vec3f(*(size if kind == 4 else [size[0]] * 3)))
        elif kind in (3, 5):
            cls = U.Capsule if kind == 3 else U.Cylinder
            prim = cls.Define(self.stage, path)
            prim.CreateAxisAttr("Z")
            prim.CreateRadiusAttr(float(size[0]))
            prim.CreateHeightAttr(float(2 * size[1]))
        else:
            raise ValueError(f"unsupported geometry {kind}")
        prim.CreateDoubleSidedAttr(True)
        material = self._material(path + "/Material", item)
        self.UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(material)

    def _create_camera(self, config):
        from isaacsim.sensors.camera import Camera

        self.camera = Camera(prim_path="/World/RGBD", resolution=(config.width, config.height))
        self.camera.initialize()
        # Match NVIDIA's calibrated-camera API; zero distortion gives rectified
        # images. Separate apertures preserve fx/fy instead of approximating FOV.
        focal_m = .003 * (config.fx + config.fy) / 2 / 1000
        self.camera.set_focal_length(focal_m)
        self.camera.set_horizontal_aperture(focal_m * config.width / config.fx)
        self.camera.set_vertical_aperture(focal_m * config.height / config.fy)
        self.camera.set_lens_aperture(0.)
        self.camera.set_clipping_range(config.near_m, config.far_m)
        self.camera.set_opencv_pinhole_properties(
            fx=config.fx, fy=config.fy, cx=config.cx, cy=config.cy, pinhole=[0.] * 8,
        )
        xform = self.UsdGeom.Xformable(self.stage.GetPrimAtPath("/World/RGBD"))
        xform.ClearXformOpOrder()
        self.camera_op = xform.AddTransformOp()
        product = self.camera.get_render_product_path()
        self.rgb = self.rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.depth = self.rep.AnnotatorRegistry.get_annotator(
            "distance_to_image_plane", device="cpu"
        )
        self.rgb.attach([product])
        self.depth.attach([product])

    def render(self, request):
        if (request.get("protocol") != 1 or request.get("scene_id") != self.scene_id
                or not self.scene_id):
            raise ValueError("scene/session mismatch; reconnect the MuJoCo client")
        frame_id = request["frame_id"]
        simtime = request["simulation_time"]
        if type(frame_id) is not int or frame_id <= self.last_frame or not math.isfinite(simtime):
            raise ValueError("out-of-order frame or invalid simulation timestamp")
        poses = rigid_matrices(request["geom_poses"], (len(self.ops), 4, 4))
        camera = rigid_matrices(request["T_world_camera"], (4, 4)).copy()
        # Optical right/down/forward -> USD camera right/up/backward.
        camera[:3, :3] = camera[:3, :3] @ np.diag([1., -1., -1.])
        for op, pose in zip(self.ops, poses):
            op.Set(self.Gf.Matrix4d(*pose.T.ravel().tolist()))
        self.camera_op.Set(self.Gf.Matrix4d(*camera.T.ravel().tolist()))
        # Keep the supplied state frozen for settling and final RGB/depth read.
        for _ in range(self.warmup_frames + 1):
            self.rep.orchestrator.step(rt_subframes=self.subframes, pause_timeline=True)
        color, depth = np.array(self.rgb.get_data()), np.array(self.depth.get_data())
        h, w = self.camera_config["height"], self.camera_config["width"]
        if depth.shape == (h, w, 1):
            depth = depth[..., 0]
        if color.shape not in ((h, w, 3), (h, w, 4)) or depth.shape != (h, w):
            raise RuntimeError("RTX annotators not ready: invalid RGB/depth dimensions")
        self.last_frame = frame_id
        meta = {k: request[k] for k in ("scene_id", "frame_id", "simulation_time")}
        stream = io.BytesIO()
        np.savez_compressed(
            stream, color=color[..., :3].astype(np.uint8), depth=depth.astype(np.float32),
            meta=json.dumps(meta),
        )
        return stream.getvalue()


def serve(renderer, host, port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, content_type="application/json", status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                self.reply(b'{"error":"not found"}', status=404)
                return
            self.reply(json.dumps(dict(
                protocol=1, renderer="isaac_rtx", scene_id=renderer.scene_id,
            )).encode())

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 64 * 1024 * 1024:
                    raise ValueError("request body must be between 1 byte and 64 MiB")
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError("incomplete request body")
                if self.path == "/scene":
                    self.reply(json.dumps(renderer.load_scene(body)).encode())
                elif self.path == "/render":
                    self.reply(renderer.render(json.loads(body)), "application/octet-stream")
                else:
                    self.reply(b'{"error":"not found"}', status=404)
            except Exception as error:
                print(f"Renderer request failed: {type(error).__name__}: {error}", flush=True)
                self.reply(json.dumps({"error": str(error)}).encode(), status=500)

        def log_message(self, *_):
            pass

    with HTTPServer((host, port), Handler) as server:
        server.timeout = .1
        print(f"Isaac RGB-D renderer ready at http://{host}:{server.server_port}", flush=True)
        while renderer.app.is_running():
            server.handle_request()
            renderer.app.update()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--gui", action="store_true", help="show Isaac UI; default is headless")
    parser.add_argument("--subframes", type=int, default=4)
    parser.add_argument("--warmup-frames", type=int, default=2)
    parser.add_argument("--light-intensity", type=float, default=800)
    parser.add_argument("--materials", type=Path, help="JSON overrides by MuJoCo material name")
    args = parser.parse_args()
    if args.subframes < 1 or args.warmup_frames < 0:
        parser.error("subframes must be positive; warmup frames must be nonnegative")
    try:
        from isaacsim import SimulationApp
    except ImportError:
        parser.exit(2, "Run this module with Isaac Sim's Python, not .venv-physics/bin/python.\n")
    app = SimulationApp({"headless": not args.gui, "renderer": "RayTracedLighting"})
    try:
        from isaacsim.core.utils.extensions import enable_extension

        enable_extension("isaacsim.sensors.camera")
        renderer = RTXRenderer(
            app, subframes=args.subframes, warmup_frames=args.warmup_frames,
            materials=json.loads(args.materials.read_text()) if args.materials else None,
            intensity=args.light_intensity,
        )
        serve(renderer, "127.0.0.1", args.port)
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == "__main__":
    main()
