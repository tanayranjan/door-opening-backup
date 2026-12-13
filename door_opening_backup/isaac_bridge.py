"""Synchronous MuJoCo -> Isaac render-only bridge, with no Isaac imports here."""

import hashlib
import io
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict

import numpy as np

from .geometry import posture, transform
from .rgbd_sensor import CameraConfig, NoiseConfig, sensor_images

PROTOCOL_VERSION = 1


def pack_arrays(**arrays):
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def scene_bundle(world, camera, groups=(0, 1, 2)):
    """Export compiled geometry; compiled mesh vertices already include asset scale.

    Each geom gets its exact world pose at capture, including mesh compiler frame
    corrections. Hidden collision proxies and debug markers are excluded.
    """
    m = world.model
    geoms, arrays = [], {}
    for i in range(m.ngeom):
        if int(m.geom_group[i]) not in groups:
            continue
        mat = int(m.geom_matid[i])
        rgba = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[i]
        if rgba[3] <= 0:
            continue
        kind = int(m.geom_type[i])
        if kind not in (0, 2, 3, 4, 5, 6, 7):
            raise ValueError(f"unsupported render geometry type {kind}: {m.geom(i).name}")
        item = dict(
            id=i, name=m.geom(i).name or f"geom_{i}", body=m.body(m.geom_bodyid[i]).name,
            kind=kind, size=m.geom_size[i].tolist(), rgba=rgba.tolist(),
            material=m.material(mat).name if mat >= 0 else "",
            roughness=float(np.clip(1 - m.mat_shininess[mat], .05, 1)) if mat >= 0 else .7,
            metallic=float(np.clip(m.mat_reflectance[mat], 0, 1)) if mat >= 0 else 0.,
        )
        if kind == 7:
            mesh = int(m.geom_dataid[i])
            item["mesh"] = mesh
            if f"vertices_{mesh}" not in arrays:
                v, nv = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
                f, nf = int(m.mesh_faceadr[mesh]), int(m.mesh_facenum[mesh])
                arrays[f"vertices_{mesh}"] = m.mesh_vert[v:v + nv].copy()
                arrays[f"faces_{mesh}"] = m.mesh_face[f:f + nf].copy()
        geoms.append(item)
    metadata = dict(protocol=PROTOCOL_VERSION, camera=asdict(camera), geoms=geoms)
    payload = pack_arrays(meta=json.dumps(metadata), **arrays)
    return payload, [g["id"] for g in geoms]


def capture_state(world, camera, geom_ids, frame_id):
    # mj_step's derived positions can refer to the beginning of its final step.
    world.mj.mj_forward(world.model, world.data)
    m, d = world.model, world.data

    def body_pose(name):
        b = m.body(name).id
        return transform(d.xmat[b].reshape(3, 3), d.xpos[b])

    world_camera = body_pose(camera.parent_body) @ np.asarray(camera.T_parent_camera)
    world_base = body_pose("arm_base")
    base_flange = np.linalg.inv(world_base) @ body_pose("arm_wrist_3_link")
    flange_camera = np.linalg.inv(body_pose("arm_wrist_3_link")) @ world_camera
    tcp = m.site("arm_2fg7_tcp").id
    base_tcp = np.linalg.inv(world_base) @ transform(
        d.site_xmat[tcp].reshape(3, 3), d.site_xpos[tcp]
    )
    poses = np.tile(np.eye(4), (len(geom_ids), 1, 1))
    poses[:, :3, :3] = d.geom_xmat[geom_ids].reshape(-1, 3, 3)
    poses[:, :3, 3] = d.geom_xpos[geom_ids]
    request = dict(
        protocol=PROTOCOL_VERSION, frame_id=frame_id, simulation_time=float(d.time),
        geom_poses=poses.tolist(), T_world_camera=world_camera.tolist(),
    )
    meta = dict(
        frame_id=frame_id, simulation_time=float(d.time), timestamp=time.time(),
        camera_mount="wrist", extrinsics=flange_camera.tolist(),
        flange_posture=posture(base_flange), tcp_posture=posture(base_tcp),
        joints=d.qpos[world.qadr].tolist(), intrinsics=camera.intrinsics,
    )
    return request, meta


class IsaacRGBD:
    """Attach to PhysicsWorld(rgbd_source=...). Never silently falls back to MuJoCo.

    Call step/rgbd from one controller thread, or hold the same external world
    lock around both. The RPC blocks while the requested snapshot is rendered.
    One worker serves one scene/client; scene replacement invalidates old clients.
    """

    def __init__(self, url="http://127.0.0.1:8766", *, camera=None, noise=None, timeout_s=120):
        self.url = url.rstrip("/")
        self.camera, self.noise = camera or CameraConfig(), noise or NoiseConfig()
        self.timeout_s = timeout_s
        self._world = None
        self._scene_id = None
        self._geom_ids = None
        self._frame_id = 0
        self._lock = threading.Lock()

    def _post(self, path, body, content_type):
        request = urllib.request.Request(
            self.url + path, data=body, headers={"Content-Type": content_type}, method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"Isaac {path}: {error.read().decode(errors='replace')}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            raise RuntimeError(
                f"Isaac renderer unavailable at {self.url}; start the isaac_worker command first"
            ) from error

    def capture(self, world):
        with self._lock:
            if self._world is not world:
                payload, self._geom_ids = scene_bundle(world, self.camera)
                expected = hashlib.sha256(payload).hexdigest()
                reply = json.loads(self._post("/scene", payload, "application/octet-stream"))
                if reply.get("digest") != expected or reply.get("protocol") != PROTOCOL_VERSION:
                    raise RuntimeError("Isaac scene upload/protocol mismatch")
                self._scene_id, self._world = reply["scene_id"], world
            self._frame_id += 1
            request, meta = capture_state(world, self.camera, self._geom_ids, self._frame_id)
            request["scene_id"] = self._scene_id
            response = self._post("/render", json.dumps(request).encode(), "application/json")
            with np.load(io.BytesIO(response), allow_pickle=False) as arrays:
                reply = json.loads(str(arrays["meta"].item()))
                if (reply.get("scene_id") != self._scene_id
                        or reply.get("frame_id") != self._frame_id
                        or reply.get("simulation_time") != meta["simulation_time"]):
                    raise RuntimeError("Isaac returned a stale or mismatched state/frame")
                color, depth = sensor_images(
                    arrays["color"], arrays["depth"], self.camera, self.noise, self._frame_id,
                )
            if self.noise.latency_s:
                time.sleep(self.noise.latency_s)
            meta.update(
                color=color, depth=depth, depth_scale=self.noise.depth_scale,
                renderer="isaac_rtx", scene_id=self._scene_id,
                noise=asdict(self.noise), received_timestamp=time.time(),
            )
            return meta

    def close(self):
        # Worker lifetime belongs to the terminal that launched it.
        pass
