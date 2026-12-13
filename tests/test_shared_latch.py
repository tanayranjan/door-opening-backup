import json
from types import SimpleNamespace

import numpy as np
import pytest

from door_opening_backup.autonomous_latch import AutonomousLatch, LatchRunSettings
from door_opening_backup.latch_dataset import empty_label, evaluate_processed
from door_opening_backup.latch_image import ImageLatchEstimate, LatchImageDetector
from door_opening_backup.latch_perception import LatchCalibration, LatchObservation, LatchPerception
from door_opening_backup.perception import PerceptionError
from door_opening_backup.recordings import save_frame


def frame():
    return dict(color=np.zeros((100, 100, 3), np.uint8), depth=np.ones((100, 100)),
                depth_scale=1., camera_mount="wrist", extrinsics=np.eye(4).tolist(),
                flange_posture=[0]*6, intrinsics=dict(fx=100, fy=100, cx=50, cy=50, model="none"))


def detector(monkeypatch, calls):
    def detect(self, frame):
        calls.append(frame)
        return ImageLatchEstimate([40, 40, 60, 60], {"contact": [50., 50.]}, .9, .2, "000000:000000")
    monkeypatch.setattr(LatchImageDetector, "detect", detect)
    return LatchImageDetector([dict(key="000000:000000")])


def plane_profile(**kwargs):
    return LatchCalibration(name="sim", plane_point_base_m=[0, 0, 1], plane_normal_base=[0, 0, 1],
                            pivot_base_m=[-.05, 0, 1], opening_axis_base=[0, 0, 1],
                            closed_contact_vector_base_m=[.05, 0, 0], **kwargs)


def test_evaluator_and_main_call_the_same_detector_entrypoint(monkeypatch, tmp_path):
    calls = []
    core = detector(monkeypatch, calls)
    f = frame()
    save_frame(tmp_path / "frame.npz", f)
    label = empty_label()
    label.update(reviewed=True, visibility="visible", phase="touching")
    label["points"]["contact"] = [50., 50.]
    (tmp_path / "manifest.json").write_text(json.dumps(dict(frames=[
        dict(key="000001:000000", episode=1, split="test", path="frame.npz", annotation=label),
    ])))
    calibration = plane_profile()
    report = evaluate_processed(tmp_path, core, calibration=calibration)
    main = AutonomousLatch(SimpleNamespace(rgbd=lambda: f), LatchPerception(core, calibration))
    observed = main.observe()
    assert len(calls) == 2
    assert report["frames"][0]["prediction"] == observed.image.report()
    assert np.allclose(report["frames"][0]["contact_base_m"], observed.contact_base_m)
    assert observed.angle_rad == 0


def test_profiles_change_offsets_not_shared_raw_detection(monkeypatch):
    core = detector(monkeypatch, [])
    a = LatchPerception(core, LatchCalibration(name="dataset", contact_offset_px=[5, 0]))
    b = LatchPerception(core, LatchCalibration(name="sim", contact_offset_px=[-3, 0]))
    first, second = a.observe(frame()), b.observe(frame())
    assert first.raw_contact_uv == second.raw_contact_uv == [50, 50]
    assert first.image.points["contact"] == [55, 50]
    assert second.image.points["contact"] == [47, 50]
    assert np.allclose(first.contact_base_m, [.05, 0, 1])
    assert np.allclose(second.contact_base_m, [-.03, 0, 1])


def test_missing_dataset_calibration_keeps_pixel_evaluation_available(monkeypatch):
    pipeline = LatchPerception(detector(monkeypatch, []))
    f = frame()
    f["extrinsics"] = None
    result = pipeline.observe(f)
    assert result.image.points["contact"] == [50, 50]
    assert result.contact_base_m is None and "missing" in result.metric_error
    with pytest.raises(PerceptionError, match="metric"):
        pipeline.observe(f, require_metric=True)


def test_missing_depth_does_not_borrow_background(monkeypatch):
    pipeline = LatchPerception(detector(monkeypatch, []))
    f = frame()
    f["depth"][50, 50] = 0
    assert "no valid depth" in pipeline.observe(f).metric_error
    calibrated_plane = LatchPerception(pipeline.detector, plane_profile())
    assert np.allclose(calibrated_plane.observe(f).contact_base_m, [0, 0, 1])


def test_robot_reference_requires_explicit_finger_offset(monkeypatch):
    p = LatchPerception(detector(monkeypatch, []))
    assert p.finger_reference(frame()) is None
    p.calibration = LatchCalibration(finger_contact_flange_m=[.01, 0, .15])
    assert np.allclose(p.finger_reference(frame()), [.01, 0, .15])


class FakeArm:
    def __init__(self):
        self.stopped, self.moves = False, []
    def rgbd(self):
        return frame()
    def close_gripper(self):
        self.moves.append("close")
    def set_gripper_gap(self, gap):
        self.moves.append(("jaw_gap", gap))
    def validate_contact_setup(self, settings, calibration):
        return dict(lower_finger=settings.lower_finger, vertical_alignment=1.)
    def flange_pose(self):
        return np.eye(4)
    def move_flange(self, pose, **options):
        self.moves.append((pose, options))
    def stop(self):
        self.stopped = True


class ScriptedPerception:
    def __init__(self, angles):
        self.angles = iter(angles)
        self.calibration = plane_profile(finger_contact_flange_m=[0, 0, .1])
    def observe(self, frame, **options):
        angle = np.radians(next(self.angles))
        point = [-.05+.05*np.cos(angle), .05*np.sin(angle), 1.]
        image = ImageLatchEstimate([40, 40, 60, 60], {"contact": [50, 50]}, .9, .2, "test")
        return LatchObservation(image, [50, 50], point, angle, None, "sim")


def settings():
    return LatchRunSettings(contact_rotation_base=np.eye(3).tolist(),
                            approach_direction_base=[1, 0, 0], goal_angle_deg=6,
                            observation_mode="continuous")


def test_controller_uses_observations_and_verifies_after_withdrawal():
    arm = FakeArm()
    controller = AutonomousLatch(arm, ScriptedPerception([0, 0, 2, 4, 6, 6]), settings())
    result = controller.run()
    assert result["status"] == "observed_latch_rotation_reached"
    assert sum(e["kind"] == "observation" for e in result["events"]) == 6
    assert not arm.stopped


def test_controller_stops_on_no_progress_and_missing_configuration():
    arm = FakeArm()
    controller = AutonomousLatch(arm, ScriptedPerception([0, 0, 0]), settings())
    with pytest.raises(RuntimeError, match="progress"):
        controller.run()
    assert arm.stopped
    arm = FakeArm()
    p = ScriptedPerception([])
    p.calibration.finger_contact_flange_m = None
    with pytest.raises(ValueError, match="calibration"):
        AutonomousLatch(arm, p, settings()).run()
    assert arm.stopped and not arm.moves


def test_compiled_model_ik_does_not_teleport_physics_world():
    pytest.importorskip("mujoco")
    from door_opening_backup.physics import PhysicsWorld
    from door_opening_backup.sim_arm import SimArm

    world = PhysicsWorld()
    try:
        arm = SimArm(world)
        original = world.data.qpos.copy()
        target = arm.flange_pose()
        target[0, 3] += .003
        q = arm.solve_flange(target)
        assert np.isfinite(q).all()
        assert np.array_equal(world.data.qpos, original)
        arm.move_joints(q)
        assert np.linalg.norm(arm.flange_pose()[:3, 3]-target[:3, 3]) < .002
    finally:
        world.close()


def test_nominal_calibration_does_not_use_live_latch_angle():
    pytest.importorskip("mujoco")
    from door_opening_backup.autonomous_latch import nominal_sim_calibration
    from door_opening_backup.physics import PhysicsWorld

    world = PhysicsWorld()
    try:
        before = nominal_sim_calibration(world)
        world.data.joint("lock_turn").qpos[0] = 1.
        world.mj.mj_forward(world.model, world.data)
        after = nominal_sim_calibration(world)
        assert before == after
        assert before.finger_contact_flange_m is None
    finally:
        world.close()
