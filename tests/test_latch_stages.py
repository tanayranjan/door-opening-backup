import json
import threading

import cv2
import numpy as np
import pytest

from door_opening_backup.autonomous_latch import AutonomousLatch
from door_opening_backup.latch_stage_review import StagePreview, TerminalStageReview
from test_shared_latch import FakeArm, ScriptedPerception, frame, settings


class PreviewStub:
    url = "http://example.invalid"
    def __init__(self):
        self.names = []
    def publish(self, name, *args):
        self.names.append(name)
        return len(self.names)


def test_enter_gates_execution_and_abort_never_executes():
    preview, executions = PreviewStub(), []
    answers = iter(["not enter", "", "q"])
    review = TerminalStageReview(preview, read=lambda _: next(answers))
    review.perform("APPROACH", {}, lambda: executions.append("approach"))
    with pytest.raises(RuntimeError, match="aborted"):
        review.perform("CONTACT", {}, lambda: executions.append("contact"))
    assert executions == ["approach"]
    assert preview.names == ["APPROACH", "CONTACT"]


def test_precontact_mode_observes_before_and_after_not_through_occlusion():
    arm, perception = FakeArm(), ScriptedPerception([0, 6])
    config = settings()
    config.observation_mode = "precontact_and_after"
    preview = PreviewStub()
    reviewer = TerminalStageReview(preview, read=lambda _: "")
    result = AutonomousLatch(arm, perception, config, reviewer=reviewer).run()
    assert result["status"] == "observed_latch_rotation_reached"
    assert sum(e["kind"] == "observation" for e in result["events"]) == 2
    assert "PUSH_BOUNDED_PATH_FIXED_TOOL_ORIENTATION" in preview.names
    assert "MAKE_LOWER_FINGER_CONTACT" in preview.names
    poses = [entry[0] for entry in arm.moves if isinstance(entry[0], np.ndarray)]
    assert all(np.allclose(p[:3, :3], np.eye(3)) for p in poses)


def test_unconfirmed_final_angle_is_not_reported_as_success():
    config = settings()
    config.observation_mode = "precontact_and_after"
    result = AutonomousLatch(FakeArm(), ScriptedPerception([0, 0]), config).run()
    assert result["status"] == "push_executed_unverified"


def test_preview_saves_rgb_depth_and_original_calibrated_frame(tmp_path):
    # Exercise the actual image publisher without binding a server socket.
    preview = StagePreview.__new__(StagePreview)
    preview.output, preview.lock = tmp_path, threading.Lock()
    preview.state, preview.images = {"version": 0}, {}
    observation = ScriptedPerception([0]).observe(frame())
    assert preview.publish("APPROACH", {"test": True}, frame(), observation) == 1
    for name in ("rgb", "depth"):
        image = cv2.imread(str(tmp_path / "stage-001" / (name+".png")))
        assert image.shape == (100, 100, 3)
        assert (image[40, 40] == [0, 255, 255]).all()
    with np.load(tmp_path / "stage-001/observation.npz", allow_pickle=False) as arrays:
        assert np.allclose(arrays["depth"], 1.)
    assert json.loads((tmp_path / "stage-001/stage.json").read_text())["name"] == "APPROACH"


def test_vertical_jaws_lower_contact_patch_and_setup_are_reachable(tmp_path):
    pytest.importorskip("mujoco")
    from door_opening_backup.physics import PhysicsWorld
    from door_opening_backup.prepare_latch_sim import prepare
    from door_opening_backup.rgbd_sensor import CameraConfig, NoiseConfig
    from door_opening_backup.latch_tool_geometry import finger_geometry, verify_contact_patch

    world = PhysicsWorld()
    try:
        result = prepare(world, CameraConfig(), NoiseConfig(), tmp_path)
        assert result["vertical_alignment"] > np.cos(np.radians(5))
        assert result["lower_finger"] == "right"
        assert result["reachability"]["nominal_contact"]["ik"]
        motion = json.loads((tmp_path / "motion.json").read_text())
        cal = json.loads((tmp_path / "calibration.json").read_text())
        info = verify_contact_patch(world, np.array(motion["contact_rotation_base"]), 38.,
                                    -np.array(motion["approach_direction_base"]),
                                    cal["finger_contact_flange_m"], "right")
        assert info["collision_geom"].startswith("arm_2fg7_finger_right")
        with pytest.raises(ValueError, match="vertically"):
            finger_geometry(world, np.eye(3), 38., [0, 1, 0])
        with pytest.raises(ValueError, match="lower"):
            verify_contact_patch(world, np.array(motion["contact_rotation_base"]), 38.,
                                 -np.array(motion["approach_direction_base"]),
                                 cal["finger_contact_flange_m"], "left")
    finally:
        world.close()


def test_physical_upper_latch_force_rotates_passive_joint_with_resistance():
    pytest.importorskip("mujoco")
    from door_opening_backup.physics import PhysicsWorld

    angles = []
    for magnitude in (1., 25.):
        world = PhysicsWorld()
        try:
            m, d, mj = world.model, world.data, world.mj
            body = m.body("lock_handle").id
            joint = m.joint("lock_turn")
            assert m.dof_frictionloss[joint.dofadr[0]] == .3
            assert m.dof_damping[joint.dofadr[0]] == 2.
            assert m.jnt_stiffness[joint.id] == 0.
            for _ in range(1500):
                mj.mj_forward(m, d)
                rot = d.xmat[body].reshape(3, 3)
                point = d.xpos[body]+rot @ np.array([0, .02, .045])
                d.qfrc_applied[:] = 0
                # This is a dynamics test, not the controller: a point force
                # verifies torque response without any latch drive actuator.
                mj.mj_applyFT(m, d, rot @ np.array([-magnitude, 0, 0]), np.zeros(3),
                              point, body, d.qfrc_applied)
                mj.mj_step(m, d)
            angles.append(float(d.joint("lock_turn").qpos[0]))
        finally:
            world.close()
    assert angles[0] < np.radians(2)
    assert angles[1] > np.radians(30)


def test_actual_pose_alignment_guard_rejects_horizontal_home_pose(tmp_path):
    pytest.importorskip("mujoco")
    from door_opening_backup.autonomous_latch import LatchRunSettings, MuJoCoLatchBackend
    from door_opening_backup.latch_perception import LatchCalibration
    from door_opening_backup.physics import PhysicsWorld
    from door_opening_backup.prepare_latch_sim import prepare
    from door_opening_backup.rgbd_sensor import CameraConfig, NoiseConfig

    world = PhysicsWorld()
    try:
        prepare(world, CameraConfig(), NoiseConfig(), tmp_path)
        backend = MuJoCoLatchBackend(world)
        settings = LatchRunSettings(**json.loads((tmp_path / "motion.json").read_text()))
        backend.validate_contact_setup(settings, LatchCalibration.load(tmp_path / "calibration.json"))
        backend.arm.vertical_guard_active = True
        with pytest.raises(RuntimeError, match="alignment"):
            backend.arm._health(False)
        # FK-only test fixture for the configured observation orientation.
        world.data.qpos[world.qadr] = settings.observation_joints
        world.mj.mj_forward(world.model, world.data)
        backend.arm._health(False)
        assert backend.arm.intended_latch_finger == "arm_2fg7_finger_right"
    finally:
        world.close()
