import json

import numpy as np
import pytest

from door_opening_backup.autonomous_latch import AutonomousLatch
from door_opening_backup.geometry import rotation, transform
from door_opening_backup.latch_stage_review import TerminalStageReview
from door_opening_backup.manual_offsets import ManualOffsetBackend, parse_offset
from door_opening_backup.perception import PerceptionError
from test_latch_stages import PreviewStub
from test_shared_latch import FakeArm, ScriptedPerception, frame, settings


class PoseBackend(FakeArm):
    def __init__(self):
        super().__init__()
        self.pose = transform(translation=[.1, .2, .3])
        self.frames = 0
        self.reject = False
        self.fail_motion = False

    def flange_pose(self):
        return self.pose.copy()

    def flange_pose_for_joints(self, joints):
        return transform(translation=np.asarray(joints)[:3])

    def rgbd(self):
        self.frames += 1
        return dict(frame(), frame_id=self.frames)

    def validate_manual_offset_pose(self, target, **kwargs):
        if self.reject:
            raise ValueError("unreachable offset")

    def move_flange(self, pose, **options):
        if self.fail_motion:
            raise RuntimeError("contact force exceeded")
        self.pose = pose.copy()
        self.moves.append((pose.copy(), options))

    def move_observation_flange(self, pose):
        self.move_flange(pose, observation=True)

    def move_manual_flange(self, pose, *, allow_latch_contact=False):
        if allow_latch_contact:
            self.move_flange(pose, allow_latch_contact=True)
        else:
            self.move_observation_flange(pose)


@pytest.mark.parametrize("command,expected", [
    ("5 0 -2 0 0 1", [5, 0, -2, 0, 0, 1]),
    ("offset 5,0,-2,0,0,1", [5, 0, -2, 0, 0, 1]),
    ("x=5 z=-2 rz=1", [5, 0, -2, 0, 0, 1]),
    ("offset RY=-.5", [0, 0, 0, 0, -.5, 0]),
])
def test_six_axis_and_named_increments(command, expected):
    assert parse_offset(command) == expected


@pytest.mark.parametrize("command", ["", "offset", "1 2 3", "x=nan", "rz=inf",
                                          "x=1 x=2", "dx=1", "x=1 2", "1 2 3 4 5 6 7"])
def test_bad_commands_cannot_become_moves(command):
    with pytest.raises(ValueError):
        parse_offset(command)


def test_jogs_are_base_mm_and_degrees_and_correct_future_targets_without_double_retreat():
    raw = PoseBackend()
    backend = ManualOffsetBackend(raw)
    before = raw.pose.copy()
    backend.apply_manual_offset([5, -2, 1, 0, 0, 90])
    assert np.allclose(raw.pose[:3, 3], before[:3, 3]+[.005, -.002, .001])
    assert np.allclose(raw.pose[:3, :3], rotation([0, 0, 1], np.pi/2))
    backend.apply_manual_offset([2, 0, -1, 30, 0, 0])
    assert np.allclose(backend.translation, [.007, -.002, 0])
    assert np.allclose(backend.rotation, rotation([1, 0, 0], np.pi/6) @ rotation([0, 0, 1], np.pi/2))
    assert np.allclose(backend.flange_pose(), before)
    retreat = backend.flange_pose()
    retreat[:3, 3] += [0, 0, .03]
    actual_before = raw.pose.copy()
    backend.move_flange(retreat, allow_latch_contact=True)
    assert np.allclose(raw.pose[:3, 3], actual_before[:3, 3]+[0, 0, .03])
    backend.move_joints([.4, .5, .6, 0, 0, 0])
    assert np.allclose(raw.pose[:3, 3], [.407, .498, .6])
    restored = ManualOffsetBackend(raw, json.loads(json.dumps(backend.profile())))
    assert np.allclose(restored.corrected(np.eye(4)), backend.corrected(np.eye(4)))


def test_rejected_goal_does_not_move_or_change_correction():
    raw = PoseBackend()
    backend = ManualOffsetBackend(raw)
    raw.reject = True
    before = raw.pose.copy()
    with pytest.raises(ValueError, match="unreachable"):
        backend.apply_manual_offset([5, 0, 0, 0, 0, 0])
    assert np.array_equal(raw.pose, before) and not backend.history
    raw.reject, raw.fail_motion = False, True
    with pytest.raises(RuntimeError, match="contact force"):
        backend.apply_manual_offset([5, 0, 0, 0, 0, 0], allow_latch_contact=True)
    assert not backend.history


def test_terminal_repeats_until_blank_and_refreshes_after_each_jog():
    calls = []
    class PlanPreview(PreviewStub):
        def __init__(self):
            super().__init__()
            self.plans = []
        def publish(self, name, plan, *args):
            self.plans.append(plan)
            return super().publish(name, plan, *args)
    preview = PlanPreview()
    answers = iter(["bad", "?", "x=5", "0 0 -2 0 0 1", ""])
    def adjust(values):
        calls.append(("offset", values))
        return dict(frame=None, observation=None, details={"manual_offsets": values})
    review = TerminalStageReview(preview, read=lambda _: next(answers))
    review.perform("APPROACH", {"door": {"corners_uv": [[1, 2]]}, "visually_verified": True},
                   lambda: calls.append(("execute", None)), adjust=adjust)
    assert [c[0] for c in calls] == ["offset", "offset", "execute"]
    assert len(preview.names) == 3
    assert len(review.audit) == 3
    assert "door" not in preview.plans[1]
    assert preview.plans[1]["pre_adjustment_machine_reference"]["corners_uv"] == [[1, 2]]
    assert preview.plans[1]["visually_verified"] is None


def test_abort_after_offset_never_executes_planned_stage():
    calls = []
    answers = iter(["x=1", "q"])
    def adjust(values):
        calls.append("jog")
        return dict(frame=None, observation=None, details={})
    review = TerminalStageReview(PreviewStub(), read=lambda _: next(answers))
    with pytest.raises(RuntimeError, match="aborted"):
        review.perform("CONTACT", {}, lambda: calls.append("stage"), adjust=adjust)
    assert calls == ["jog"]


def test_shared_controller_persists_correction_and_fresh_images(tmp_path):
    raw = PoseBackend()
    backend = ManualOffsetBackend(raw)
    perception = ScriptedPerception([0, 0, 6])  # initial, jog preview, post-withdrawal
    config = settings()
    config.observation_mode = "precontact_and_after"
    answers = iter(["", "x=5", "", "", "", "", ""])
    reviewer = TerminalStageReview(PreviewStub(), read=lambda _: next(answers))
    controller = AutonomousLatch(backend, perception, config, reviewer=reviewer)
    controller.manual_offset_file = tmp_path / "manual_offsets.json"
    result = controller.run()
    assert result["status"] == "observed_latch_rotation_reached"
    assert raw.frames == 3
    assert json.loads(controller.manual_offset_file.read_text())["translation_mm"] == pytest.approx([5, 0, 0])
    approach = next(e for e in result["events"] if e.get("name") == "APPROACH_WITH_VERTICAL_FINGERS" and e["kind"] == "stage")
    planned = np.array(approach["plan"]["target_flange"])
    actual_approach = next(pose for pose, opts in raw.moves if isinstance(pose, np.ndarray)
                           and np.allclose(pose[:3, 3], planned[:3, 3]+[.005, 0, 0]))
    assert np.allclose(actual_approach[:3, 3], planned[:3, 3]+[.005, 0, 0])


def test_occluded_jog_preview_clears_old_detection_and_saves_before_capture_failure(tmp_path):
    raw = PoseBackend()
    backend = ManualOffsetBackend(raw)
    perception = ScriptedPerception([])
    def reject(f):
        raise PerceptionError("latch hidden")
    perception.observe = reject
    controller = AutonomousLatch(backend, perception, settings())
    controller.last_observation = object()
    controller.manual_offset_file = tmp_path / "manual_offsets.json"
    result = controller.manual_adjust("MAKE_LOWER_FINGER_CONTACT", [1, 0, 0, 0, 0, 0])
    assert result["observation"] is None
    assert result["details"]["manual_preview_rejection"] == "latch hidden"
    assert raw.moves[-1][1]["allow_latch_contact"] is True
    def capture_failure():
        raise ValueError("camera disconnected")
    raw.rgbd = capture_failure
    with pytest.raises(RuntimeError, match="Offset moved"):
        controller.manual_adjust("APPROACH_WITH_VERTICAL_FINGERS", [1, 0, 0, 0, 0, 0])
    assert json.loads(controller.manual_offset_file.read_text())["translation_mm"] == pytest.approx([2, 0, 0])


def test_final_review_adjustment_cannot_report_stale_visual_success():
    raw = PoseBackend()
    backend = ManualOffsetBackend(raw)
    perception = ScriptedPerception([0, 6, 0])  # initial, final success, jog preview no success
    config = settings()
    config.observation_mode = "precontact_and_after"
    answers = iter(["", "", "", "", "", "x=1", ""])
    review = TerminalStageReview(PreviewStub(), read=lambda _: next(answers))
    result = AutonomousLatch(backend, perception, config, reviewer=review).run()
    assert result["status"] == "push_executed_unverified"
    assert result["events"][-1]["kind"] == "post_adjustment_verification"


def test_actual_simulation_fk_and_vertical_preflight_preserve_world_state(tmp_path):
    pytest.importorskip("mujoco")
    from door_opening_backup.autonomous_latch import LatchRunSettings, MuJoCoLatchBackend
    from door_opening_backup.geometry import from_posture
    from door_opening_backup.isaac_bridge import capture_state
    from door_opening_backup.latch_perception import LatchCalibration
    from door_opening_backup.physics import PhysicsWorld
    from door_opening_backup.prepare_latch_sim import prepare
    from door_opening_backup.rgbd_sensor import CameraConfig, NoiseConfig

    world = PhysicsWorld()
    try:
        camera = CameraConfig()
        prepare(world, camera, NoiseConfig(), tmp_path)
        motion = LatchRunSettings(**json.loads((tmp_path / "motion.json").read_text()))
        calibration = LatchCalibration.load(tmp_path / "calibration.json")
        backend = MuJoCoLatchBackend(world)
        before = world.data.qpos.copy()
        nominal_view = backend.flange_pose_for_joints(motion.observation_joints)
        assert np.array_equal(world.data.qpos, before)
        world.data.qpos[world.qadr] = motion.observation_joints
        world.mj.mj_forward(world.model, world.data)
        assert np.allclose(nominal_view, backend.flange_pose())
        backend.validate_contact_setup(motion, calibration)
        contact_pose = transform(motion.contact_rotation_base,
            np.asarray(calibration.pivot_base_m)+calibration.closed_contact_vector_base_m
            -np.asarray(motion.contact_rotation_base) @ calibration.finger_contact_flange_m)
        before = world.data.qpos.copy()
        backend.validate_manual_offset_pose(contact_pose, allow_latch_contact=True)
        invalid = contact_pose.copy()
        invalid[:3, :3] = rotation([1, 0, 0], np.pi/2) @ invalid[:3, :3]
        with pytest.raises(ValueError, match="alignment"):
            backend.validate_manual_offset_pose(invalid, allow_latch_contact=True)
        assert np.array_equal(world.data.qpos, before)
        # Pose corrections never alter the flange pose exported for perception.
        wrapper = ManualOffsetBackend(backend)
        wrapper.translation[:] = [.005, 0, 0]
        _, metadata = capture_state(world, camera, [], 1)
        assert np.allclose(from_posture(metadata["flange_posture"]), backend.flange_pose())
        assert not np.allclose(from_posture(metadata["flange_posture"]), wrapper.flange_pose())
        # A real millimetre-scale jog must reach its requested Cartesian pose,
        # rather than accepting the ordinary coarse joint-servo tolerance.
        world.data.ctrl[backend.arm.actuators] = world.data.qpos[world.qadr]
        actual_before = backend.flange_pose()
        applied = wrapper.apply_manual_offset([2, 0, 0, 0, 0, .2])
        target = np.array(applied["adjustment"]["requested_flange"])
        actual_after = backend.flange_pose()
        assert np.linalg.norm(actual_after[:3, 3]-target[:3, 3]) < .0004
        assert actual_after[0, 3]-actual_before[0, 3] > .0015
    finally:
        world.close()
