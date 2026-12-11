import json
from pathlib import Path

import numpy as np
import pytest

from door_opening_backup.geometry import rotation_error
from door_opening_backup.marker_backend import MarkerDemoBackend, render_markers
from door_opening_backup.markers import MarkerDetector, MarkerLayout, print_markers
from door_opening_backup.perception import PerceptionError
from door_opening_backup.synthetic import DemoBackend

LAYOUT = Path(__file__).resolve().parents[1] / "markers/layout.example.json"


def test_unmeasured_marker_layout_is_not_accepted_for_hardware():
    with pytest.raises(ValueError, match="example"):
        MarkerLayout(LAYOUT)


def test_repeated_marker_id_rejected():
    data = json.loads(LAYOUT.read_text())
    data["door"][0]["id"] = data["fixed"][0]["id"]
    with pytest.raises(ValueError, match="unique"):
        MarkerLayout(data, allow_example=True)


def test_multiple_marker_boards_recover_closed_machine_pose(model):
    layout = MarkerLayout(LAYOUT, allow_example=True)
    backend = DemoBackend(model, use_images=False)
    frame = render_markers(model, layout, backend.machine, 0.0)
    detector = MarkerDetector(layout)
    pose = detector.estimate_closed_machine(frame, model)
    assert len(pose.marker_ids) == 4
    assert np.linalg.norm(pose.pose[:3, 3] - backend.machine[:3, 3]) < 0.005
    assert rotation_error(pose.pose, backend.machine) < np.radians(0.4)
    assert pose.reprojection_rmse_px < 0.8


@pytest.mark.parametrize("angle_deg,inner", [(0, False), (15, False), (60, True), (100, True)])
def test_markers_track_known_hinge_from_front_and_inner_faces(model, angle_deg, inner):
    layout = MarkerLayout(LAYOUT, allow_example=True)
    detector = MarkerDetector(layout)
    backend = DemoBackend(model, use_images=False)
    angle = -np.radians(angle_deg)
    frame = render_markers(model, layout, backend.machine, angle, inner=inner)
    result = detector.estimate_hinged(
        frame, "inner_door" if inner else "door", backend.machine, model
    )
    measured = model.angle_from_door(backend.machine, result.pose)
    assert abs(measured - angle) < np.radians(0.15)


def test_single_visible_marker_cannot_establish_board_pose(model):
    layout = MarkerLayout(LAYOUT, allow_example=True)
    detector = MarkerDetector(layout)
    backend = DemoBackend(model, use_images=False)
    frame = render_markers(model, layout, backend.machine, 0.0)
    found = detector.image_corners(frame)
    with pytest.raises(PerceptionError, match="two"):
        detector.estimate(frame, "fixed", detected={0: found[0]})


def test_print_output_includes_actual_black_square_size(tmp_path):
    layout = MarkerLayout(LAYOUT, allow_example=True)
    manifest = print_markers(layout, tmp_path)
    assert len(manifest) == 6
    assert all(np.isclose(entry["black_square_mm"], 80.0) for entry in manifest)
    assert all((tmp_path / entry["file"]).exists() for entry in manifest)


def test_marker_variant_uses_the_same_supervised_controller(model):
    from door_opening_backup.controller import DoorOpeningTask
    from door_opening_backup.review import AutomaticSimulationReview

    layout = MarkerLayout(LAYOUT, allow_example=True)
    backend = MarkerDemoBackend(model, layout, use_images=False)
    task = DoorOpeningTask(model, backend, reviewer=AutomaticSimulationReview())
    assert task.run()["status"] == "complete"
    assert backend.unloaded
