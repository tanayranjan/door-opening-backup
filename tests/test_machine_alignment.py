import copy
from types import SimpleNamespace

import numpy as np
import pytest

from door_opening_backup.autonomous_latch import AutonomousLatch
from door_opening_backup.geometry import points, rotation, transform
from door_opening_backup.machine_alignment import MachineAlignment, MachineAlignmentSettings
from door_opening_backup.perception import PerceptionError
from door_opening_backup.synthetic import render_door
from test_shared_latch import FakeArm, ScriptedPerception, frame, settings


@pytest.mark.parametrize("yaw", [-15., 0., 15.])
def test_rgbd_registers_yaw_and_translation_not_just_plane_normal(model, yaw):
    nominal = model.door_transform(0)
    observed_door = transform(rotation([0, 0, 1], np.radians(yaw)),
                              nominal[:3, 3]+[.025, -.03, 0])
    machine = observed_door @ np.linalg.inv(nominal)
    f, _ = render_door(model, machine, noise_m=.0015, missing_fraction=.2, outlier_fraction=.15)
    alignment = MachineAlignment(model, MachineAlignmentSettings(nominal.tolist()))
    estimate, delta, report = alignment.estimate(f)
    assert abs(report["yaw_deg"]-yaw) < .5
    assert np.linalg.norm(estimate.pose[:3, 3]-observed_door[:3, 3]) < .004
    assert np.allclose(points(delta, nominal[:3, 3]), estimate.pose[:3, 3])


@pytest.mark.parametrize("yaw,shift", [(22., .0), (0., .3)])
def test_outside_placement_limits_rejected(model, yaw, shift):
    nominal = model.door_transform(0)
    observed = transform(rotation([0, 0, 1], np.radians(yaw)), nominal[:3, 3]+[shift, 0, 0])
    f, _ = render_door(model, observed @ np.linalg.inv(nominal))
    with pytest.raises(PerceptionError, match="outside"):
        MachineAlignment(model, MachineAlignmentSettings(nominal.tolist())).estimate(f)


def test_blank_or_missing_depth_does_not_invent_alignment(model):
    f, _ = render_door(model)
    f["depth"][:] = 0
    alignment = MachineAlignment(model, MachineAlignmentSettings(model.door_transform(0).tolist()))
    with pytest.raises(PerceptionError):
        alignment.estimate(f)


def test_registration_transforms_all_machine_geometry_but_not_tool_offsets(model):
    perception = ScriptedPerception([0])
    c, s = perception.calibration, settings()
    original = copy.deepcopy(c)
    delta = transform(rotation([0, 0, 1], .2), [.02, .03, 0])
    updated, motion = MachineAlignment.register(c, s, delta)
    assert np.allclose(updated.pivot_base_m, points(delta, c.pivot_base_m))
    assert np.allclose(updated.plane_point_base_m, points(delta, c.plane_point_base_m))
    assert np.allclose(updated.opening_axis_base, delta[:3, :3] @ c.opening_axis_base)
    assert np.allclose(updated.closed_contact_vector_base_m, delta[:3, :3] @ c.closed_contact_vector_base_m)
    assert np.allclose(motion.contact_rotation_base, delta[:3, :3])
    assert np.allclose(motion.approach_direction_base, delta[:3, :3] @ s.approach_direction_base)
    assert updated.finger_contact_flange_m == c.finger_contact_flange_m
    assert c == original


def test_camera_faces_surface_compensates_hand_eye_and_preserves_contact_orientation(model):
    alignment = MachineAlignment(model, MachineAlignmentSettings(np.eye(4).tolist()))
    f = frame()
    hand_eye = transform(rotation([0, 0, 1], .4), [.07, .03, .1])
    f["extrinsics"] = hand_eye.tolist()
    c = ScriptedPerception([0]).calibration
    door = SimpleNamespace(pose=transform(rotation([0, 0, 1], .2)))
    forward = -door.pose[:3, 0]
    right = np.cross(forward, [0, 0, 1])
    camera_rotation = np.column_stack((right, np.cross(forward, right), forward))
    contact_rotation = camera_rotation @ hand_eye[:3, :3].T
    flange = alignment.latch_view(f, c, door, contact_rotation)
    camera = flange @ hand_eye
    assert np.allclose(camera[:3, 2], -door.pose[:3, 0])
    assert np.allclose(camera[:3, 1], [0, 0, -1])
    assert np.allclose(flange[:3, :3], contact_rotation)
    contact = np.array(c.pivot_base_m)+c.closed_contact_vector_base_m
    assert np.allclose(camera[:3, 3], contact+.55*door.pose[:3, 0]+.10*door.pose[:3, 1])


class AlignmentArm(FakeArm):
    def __init__(self):
        super().__init__()
        self.views = []
        self.frames = 0
    def rgbd(self):
        self.frames += 1
        return frame()
    def move_observation_flange(self, pose):
        self.views.append(pose.copy())
    def move_joints(self, joints):
        self.moves.append(("general_joints", joints))


def test_controller_general_view_then_shared_latch_and_returns_to_aligned_view(model):
    arm, perception = AlignmentArm(), ScriptedPerception([0, 6])
    alignment = MachineAlignment(model, MachineAlignmentSettings(
        np.eye(4).tolist(), general_observation_joints=[0]*6))
    called = []
    alignment.estimate = lambda f: (SimpleNamespace(pose=np.eye(4)), np.eye(4), {"yaw_deg": 0.})
    expected = transform(translation=[0, 0, .4])
    alignment.latch_view = lambda *args: expected.copy()
    original = perception.observe
    def observe(f):
        called.append(arm.frames)
        return original(f)
    perception.observe = observe
    s = settings()
    s.observation_mode = "precontact_and_after"
    result = AutonomousLatch(arm, perception, s, machine_alignment=alignment).run()
    assert result["status"] == "observed_latch_rotation_reached"
    assert arm.frames == 3 and called == [2, 3]
    assert len(arm.views) == 2 and all(np.allclose(v, expected) for v in arm.views)
    assert not arm.stopped


def test_alignment_failure_prevents_contact_and_latch_detection(model):
    arm, perception = AlignmentArm(), ScriptedPerception([])
    alignment = MachineAlignment(model, MachineAlignmentSettings(np.eye(4).tolist(),
                                                               use_current_general_view=True))
    def reject(f):
        raise PerceptionError("no complete machine")
    alignment.estimate = reject
    with pytest.raises(PerceptionError, match="no complete"):
        AutonomousLatch(arm, perception, settings(), machine_alignment=alignment).run()
    assert arm.stopped and not arm.moves and not arm.views


def test_actual_scene_outer_frame_registration_offscreen(tmp_path):
    pytest.importorskip("mujoco")
    import json

    from door_opening_backup.physics import PhysicsWorld
    from door_opening_backup.prepare_latch_sim import prepare
    from door_opening_backup.rgbd_sensor import CameraConfig, NoiseConfig
    from door_opening_backup.isaac_bridge import capture_state
    from door_opening_backup.model import MachineModel
    from door_opening_backup.autonomous_latch import LatchRunSettings
    from door_opening_backup.latch_perception import LatchCalibration
    from door_opening_backup.sim_arm import SimArm

    world = PhysicsWorld()
    try:
        camera = CameraConfig()
        report = prepare(world, camera, NoiseConfig(), tmp_path)
        assert report["reachability"]["general_machine_view"]["ik"]
        profile = MachineAlignmentSettings(**json.loads((tmp_path / "machine_alignment.json").read_text()))
        # FK fixture only: check image geometry, not trajectory feasibility.
        world.data.qpos[world.qadr] = profile.general_observation_joints
        _, metadata = capture_state(world, camera, [], 1)
        hand_eye = np.asarray(metadata["extrinsics"])
        cid = world.model.camera("wrist_rgbd").id
        # Match the configured Isaac optical mount using MuJoCo's offscreen camera.
        world.model.cam_pos[cid] = hand_eye[:3, 3]
        world.mj.mju_mat2Quat(world.model.cam_quat[cid],
            (hand_eye[:3, :3] @ np.diag([1., -1., -1.])).flatten())
        world.model.cam_fovy[cid] = np.degrees(2*np.arctan(camera.height/(2*camera.fy)))
        world.mj.mj_forward(world.model, world.data)
        alignment = MachineAlignment(MachineModel.from_mjcf(world.scene), profile)
        rendered = world.rgbd()
        rendered["flange_posture"] = metadata["flange_posture"]
        estimate, delta, result = alignment.estimate(rendered)
        assert result["hinge_shift_m"] < .006
        assert abs(result["yaw_deg"]) < .6
        assert result["door"]["rectangle_rmse_m"] < .006
        calibration = LatchCalibration.load(tmp_path / "calibration.json")
        motion = LatchRunSettings(**json.loads((tmp_path / "motion.json").read_text()))
        calibration, motion = alignment.register(calibration, motion, delta)
        close_view = alignment.latch_view(rendered, calibration, estimate, motion.contact_rotation_base)
        assert np.allclose(close_view[:3, :3], motion.contact_rotation_base)
        SimArm(world).solve_flange(close_view)
    finally:
        world.close()
