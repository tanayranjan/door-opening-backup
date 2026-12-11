import json

import cv2
import numpy as np
import pytest

from door_opening_backup.__main__ import load_frame, main
from door_opening_backup.geometry import camera_to_base, rotation, rotation_error, transform
from door_opening_backup.latch import LatchDetector
from door_opening_backup.perception import DoorDetector, PerceptionError
from door_opening_backup.synthetic import render_door, render_latch
from door_opening_backup.tracking import HingeTracker


@pytest.mark.parametrize("yaw", [0.0, 0.4, -0.6])
def test_rgbd_recovers_metric_pose_with_noise_holes_and_outliers(model, yaw):
    machine = transform(rotation([0, 0, 1], yaw), [0.3, -0.2, 0.08])
    frame, _ = render_door(
        model, machine, noise_m=0.0015, missing_fraction=0.2, outlier_fraction=0.15
    )
    estimate = DoorDetector(model).detect(frame)
    expected = machine @ model.door_transform(0)
    assert np.linalg.norm(estimate.pose[:3, 3] - expected[:3, 3]) < 0.004
    assert rotation_error(estimate.pose, expected) < np.radians(0.4)
    assert estimate.depth_inlier_ratio > 0.7
    assert estimate.plane_rmse_m < 0.002


def test_rejects_wrong_rectangle_size_even_on_good_plane(model):
    frame, uv = render_door(model)
    uv[[1, 2], 0] -= 50
    with pytest.raises(PerceptionError, match="dimensions"):
        DoorDetector(model).fit(frame, uv)


@pytest.mark.parametrize("failure", ["zero_depth", "wrong_scale", "no_calibration"])
def test_invalid_depth_or_calibration_cannot_produce_pose(model, failure):
    frame, _ = render_door(model)
    if failure == "zero_depth":
        frame["depth"][:] = 0
    elif failure == "wrong_scale":
        frame["depth_scale"] *= 2
    else:
        frame["extrinsics"] = None
    with pytest.raises((PerceptionError, ValueError)):
        DoorDetector(model).detect(frame)


def test_wrong_prior_rejects_similar_rectangle(model):
    frame, _ = render_door(model)
    prior = model.door_transform(0)
    prior[0, 3] += 0.2
    with pytest.raises(PerceptionError):
        DoorDetector(model).detect(frame, prior=prior)


def test_external_instance_mask_uses_same_metric_geometry_gate(model):
    frame, uv = render_door(model)
    mask = np.zeros_like(frame["depth"], np.uint8)
    cv2.fillConvexPoly(mask, np.rint(uv).astype(np.int32), 255)
    result = DoorDetector(model).detect(frame, mask=mask)
    assert np.linalg.norm(result.pose[:3, 3] - model.hinge) < 0.004


def test_wrist_transform_uses_flange_not_tcp(model):
    frame, _ = render_door(model)
    expected = camera_to_base(frame)
    from door_opening_backup.geometry import from_posture

    frame["camera_mount"] = "wrist"
    frame["flange_posture"] = [0.4, 0.3, 0.7, 0.2, -0.3, 1.0]
    frame["tcp_posture"] = [9.0, 9.0, 9.0, 0, 0, 0]  # must not enter this transform
    flange = from_posture(frame["flange_posture"])
    frame["extrinsics"] = (np.linalg.inv(flange) @ expected).tolist()
    assert np.allclose(camera_to_base(frame), expected)
    result = DoorDetector(model).detect(frame)
    assert np.linalg.norm(result.pose[:3, 3] - model.hinge) < 0.004


@pytest.mark.parametrize("angle_deg", [0, 30, 80, 90])
def test_local_latch_rgb_without_any_depth(model, angle_deg):
    door = model.door_transform(0)
    frame = render_latch(model, door, np.radians(angle_deg), noise=True)
    result = LatchDetector(model).detect(frame, door)
    assert abs(np.degrees(result.angle) - angle_deg) < 2.0
    assert result.edge_support > 0.8
    assert not frame["depth"].any()


def test_blank_image_never_reports_latch_unlocked(model):
    door = model.door_transform(0)
    frame = render_latch(model, door, 0)
    frame["color"][:] = 100
    with pytest.raises(PerceptionError):
        LatchDetector(model).detect(frame, door)


def test_local_latch_refines_pivot_in_door_plane(model):
    door = model.door_transform(0)
    correction = np.array([0.004, 0.0, -0.003])
    frame = render_latch(model, door @ transform(translation=correction), 0, noise=True)
    result = LatchDetector(model).detect(frame, door, expected=0, refine_pivot=True)
    assert np.linalg.norm(result.pivot_correction_door - correction) < 0.0015
    assert result.pivot_correction_door[1] == 0  # depth along pivot axis is not invented


@pytest.mark.parametrize("angle_deg", [15, 60, 100])
def test_hinge_tracking_from_only_local_inner_door_patch(model, angle_deg):
    angle = -np.radians(angle_deg)
    frame, _ = render_door(model, angle=angle, inner=True)
    # Corners and almost all silhouette are deliberately unavailable in depth.
    depth = frame["depth"].copy()
    frame["depth"][:] = 0
    frame["depth"][210:490, 380:580] = depth[210:490, 380:580]
    prior = model.door_transform(angle - np.radians(0.3))
    result = HingeTracker(model).track(frame, np.eye(4), prior)
    measured = model.angle_from_door(np.eye(4), result.pose)
    assert abs(measured - angle) < np.radians(0.25)


def test_tracker_rejects_door_plane_shifted_off_hinge(model):
    frame, _ = render_door(model, angle=-0.5, inner=True)
    frame["depth"][frame["depth"] > 0] += 25  # a few cm, within association gate
    with pytest.raises(PerceptionError):
        HingeTracker(model).track(frame, np.eye(4), model.door_transform(-0.5))


def test_replay_npz_and_cli_overlay(model, tmp_path):
    frame, _ = render_door(model)
    recording = tmp_path / "frame.npz"
    meta = {k: v for k, v in frame.items() if k not in ("color", "depth")}
    np.savez_compressed(
        recording, meta=json.dumps(meta), color=frame["color"], depth=frame["depth"]
    )
    loaded = load_frame(recording)
    assert np.array_equal(loaded["depth"], frame["depth"])
    report, overlay = tmp_path / "pose.json", tmp_path / "overlay.png"
    assert main(["detect", str(recording), "--output", str(report), "--overlay", str(overlay)]) == 0
    assert json.loads(report.read_text())["rectangle_rmse_m"] < 0.005
    assert cv2.imread(str(overlay)) is not None


def test_camera_distortion_not_silently_ignored(model):
    from door_opening_backup.geometry import rays

    frame, _ = render_door(model)
    frame["intrinsics"].update(model="inverse_brown_conrady", coeffs=[0.1, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="rectify"):
        rays([[100, 100]], frame)


def test_projected_contact_is_not_used_as_a_fake_measurement(model):
    # A missing depth patch must abort even when the predicted hinge pose is valid.
    frame, _ = render_door(model, angle=-0.7, inner=True)
    frame["depth"][:] = 0
    with pytest.raises(PerceptionError):
        HingeTracker(model).track(frame, np.eye(4), model.door_transform(-0.7))
