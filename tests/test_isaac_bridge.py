import io
import json

import numpy as np
import pytest

from door_opening_backup.geometry import camera_to_base, project, transform
from door_opening_backup.isaac_bridge import IsaacRGBD, capture_state, pack_arrays, scene_bundle
from door_opening_backup.isaac_worker import rigid_matrices
from door_opening_backup.rgbd_sensor import CameraConfig, NoiseConfig, load_config, sensor_images


def test_sensor_zero_noise_preserves_rgb_depth_and_invalid_pixels():
    camera = CameraConfig(width=4, height=2, fx=3, fy=3, cx=1.5, cy=.5)
    noise = NoiseConfig(enabled=False)
    color = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    z = np.array([[1., 2., np.inf, np.nan], [0., .1, 7., 1.234]])
    rgb, depth = sensor_images(color, z, camera, noise, 1)
    assert np.array_equal(rgb, color)
    assert np.array_equal(depth, [[1000, 2000, 0, 0], [0, 0, 0, 1234]])
    assert depth.dtype == np.uint16


def test_noise_repeatable_and_disparity_error_grows_with_distance():
    camera = CameraConfig(width=160, height=80, fx=140, fy=140, cx=79.5, cy=39.5)
    noise = NoiseConfig(dropout_probability=0, edge_dropout_probability=0)
    z = np.full((80, 160), 1.)
    z[:, 80:] = 3.
    color = np.full((80, 160, 3), 120, np.uint8)
    rgb, depth = sensor_images(color, z, camera, noise, 3)
    repeat = sensor_images(color, z, camera, noise, 3)
    other = sensor_images(color, z, camera, noise, 4)
    assert np.array_equal(depth, repeat[1]) and np.array_equal(rgb, repeat[0])
    assert not np.array_equal(depth, other[1])
    residual = depth * noise.depth_scale - z
    assert residual[:, 80:].std() > 5 * residual[:, :80].std()


def test_full_dropout_never_creates_valid_depth():
    camera = CameraConfig(width=4, height=2, fx=3, fy=3, cx=1.5, cy=.5)
    noise = NoiseConfig(dropout_probability=1)
    _, depth = sensor_images(np.zeros((2, 4, 3), np.uint8), np.ones((2, 4)), camera, noise, 1)
    assert not depth.any()


@pytest.mark.parametrize("settings", [
    {"fx": 0}, {"cx": 9999}, {"height": 2.5}, {"near_m": 20},
    {"T_parent_camera": np.zeros((4, 4)).tolist()},
])
def test_invalid_camera_rejected(settings):
    with pytest.raises(ValueError):
        CameraConfig(**settings)


@pytest.mark.parametrize("settings", [
    {"depth_scale": 0}, {"max_depth_m": .1}, {"dropout_probability": 1.1},
    {"rgb_sigma": float("nan")}, {"seed": -1}, {"latency_s": -1},
])
def test_invalid_noise_rejected(settings):
    with pytest.raises(ValueError):
        NoiseConfig(**settings)


@pytest.fixture
def world():
    pytest.importorskip("mujoco")
    from door_opening_backup.physics import PhysicsWorld

    world = PhysicsWorld()
    yield world
    world.close()


def test_compiled_scene_meshes_and_visible_parts_match_mujoco(world):
    payload, ids = scene_bundle(world, CameraConfig())
    with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
        meta = json.loads(str(arrays["meta"].item()))
        bodies = {g["body"] for g in meta["geoms"]}
        assert {"sensor_module", "unscrew_nut", "pcb_harness", "ks_tools_10mm_extension"} <= bodies
        assert "arm_2fg7_finger_left" in bodies
        assert all(world.model.geom_group[i] in (0, 1, 2) for i in ids)
        for g in meta["geoms"]:
            if g["kind"] == 7:
                mesh = g["mesh"]
                adr, count = world.model.mesh_vertadr[mesh], world.model.mesh_vertnum[mesh]
                assert np.array_equal(arrays[f"vertices_{mesh}"], world.model.mesh_vert[adr:adr + count])
                assert arrays[f"faces_{mesh}"].max() < count


def test_camera_forward_direction_hand_eye_and_fresh_pose(world):
    camera = CameraConfig()
    _, ids = scene_bundle(world, camera)
    request, frame = capture_state(world, camera, ids, 1)
    t = np.asarray(request["T_world_camera"])
    body = world.model.body(camera.parent_body).id
    assert np.allclose(t[:3, 2], world.data.xmat[body].reshape(3, 3)[:, 2])
    base = world.model.body("arm_base").id
    world_base = transform(world.data.xmat[base].reshape(3, 3), world.data.xpos[base])
    assert np.allclose(world_base @ camera_to_base(frame), t)
    assert np.allclose(project([[0, 0, 1]], frame), [[camera.cx, camera.cy]])
    original = t.copy()
    world.data.qpos[world.qadr[0]] += .2
    request2, _ = capture_state(world, camera, ids, 2)
    assert not np.allclose(request2["T_world_camera"], original)
    world.reset("unlocked_open")
    request3, _ = capture_state(world, camera, ids, 3)
    module = next(j for j, i in enumerate(ids) if world.model.body(world.model.geom_bodyid[i]).name == "sensor_module")
    assert not np.allclose(request["geom_poses"][module], request3["geom_poses"][module])


def test_free_body_poses_follow_detached_module(world):
    _, ids = scene_bundle(world, CameraConfig())
    a, _ = capture_state(world, CameraConfig(), ids, 1)
    joint = world.model.joint("module_free")
    world.data.qpos[joint.qposadr[0]] += .15
    b, _ = capture_state(world, CameraConfig(), ids, 2)
    selected = [j for j, i in enumerate(ids) if world.model.body(world.model.geom_bodyid[i]).name == "sensor_module"]
    assert selected
    for j in selected:
        assert np.isclose(np.asarray(b["geom_poses"])[j, 0, 3] - np.asarray(a["geom_poses"])[j, 0, 3], .15)


class InMemoryRenderer(IsaacRGBD):
    """Protocol test double; does not claim to test RTX rendering."""

    def __init__(self, *, stale=False):
        super().__init__(camera=CameraConfig(width=4, height=2, fx=3, fy=3, cx=1.5, cy=.5),
                         noise=NoiseConfig(enabled=False))
        self.uploads, self.requests, self.stale = 0, [], stale

    def _post(self, path, body, content_type):
        if path == "/scene":
            import hashlib

            self.uploads += 1
            return json.dumps(dict(protocol=1, scene_id="test", digest=hashlib.sha256(body).hexdigest())).encode()
        request = json.loads(body)
        self.requests.append(request)
        reply = {k: request[k] for k in ("scene_id", "frame_id", "simulation_time")}
        if self.stale:
            reply["frame_id"] -= 1
        return pack_arrays(meta=json.dumps(reply), color=np.zeros((2, 4, 3), np.uint8), depth=np.ones((2, 4)))


def test_world_rgbd_routes_through_renderer_and_keeps_state_identity(world):
    source = InMemoryRenderer()
    world.rgbd_source = source
    first = world.rgbd()
    world.step(.004)
    second = world.rgbd()
    assert source.uploads == 1
    assert first["frame_id"] + 1 == second["frame_id"]
    assert second["simulation_time"] > first["simulation_time"]
    assert second["renderer"] == "isaac_rtx" and second["camera_mount"] == "wrist"
    assert np.allclose(second["depth"] * second["depth_scale"], 1.)
    assert source.requests[-1]["simulation_time"] == second["simulation_time"]


def test_stale_frame_rejected_without_fallback(world):
    world.rgbd_source = InMemoryRenderer(stale=True)
    with pytest.raises(RuntimeError, match="stale or mismatched"):
        world.rgbd()


def test_worker_rejects_non_rigid_or_nonfinite_transforms():
    assert rigid_matrices(np.eye(4), (4, 4)).shape == (4, 4)
    for matrix in (np.zeros((4, 4)), np.full((4, 4), np.nan), np.eye(3)):
        with pytest.raises(ValueError):
            rigid_matrices(matrix, (4, 4))


def test_example_calibration_loads():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "config.rgbd.example.json"
    camera, noise = load_config(path)
    assert camera.parent_body == "arm_2fg7_base"
    assert noise.stereo_baseline_m == .095
