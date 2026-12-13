import numpy as np
import pytest

from door_opening_backup.geometry import points, rotation, transform
from door_opening_backup.planning import ArcPlanner, Settings


def test_geometry_and_rotation_sign_are_from_existing_scene(model):
    assert np.allclose(model.hinge, [0.377, -0.371, 0.302])
    assert np.isclose(model.width, 0.742)
    assert np.isclose(model.height, 1.576)
    assert np.isclose(model.latch_pivot[2], 0.938)
    assert np.isclose(np.degrees(model.door_range[0]), -115)
    closed = points(model.door_transform(0), [0, model.width, 0])
    opened = points(model.door_transform(-0.2), [0, model.width, 0])
    assert opened[0] > closed[0]  # opening moves free edge outward, +machine x


def test_same_physical_point_on_finger_and_door_through_swing(model):
    planner = ArcPlanner(model)
    machine = transform(rotation([0, 0, 1], 0.45), [0.8, -0.3, 0.1])
    for angle in np.linspace(-0.25, -1.8, 70):
        tcp = planner.door_pose(machine, angle)
        door = machine @ model.door_transform(angle)
        actual = points(tcp, planner.settings.door_contact_tool)
        desired = points(door, model.edge_contact)
        assert np.allclose(actual, desired, atol=1e-10)
        assert np.allclose(tcp[:3, 2], -door[:3, 1])  # towards hinge, horizontal
        assert abs(tcp[2, 2]) < 1e-12


def test_same_finger_point_follows_latch_rotation(model):
    planner = ArcPlanner(model)
    for angle in np.linspace(0, np.pi / 2, 40):
        tcp = planner.latch_pose(np.eye(4), 0, angle)
        desired = points(model.door_transform(0) @ model.latch_transform(angle), model.latch_point)
        assert np.allclose(points(tcp, planner.settings.latch_contact_tool), desired)


def test_small_spring_gap_rejects_entry(model):
    planner = ArcPlanner(model)
    with pytest.raises(ValueError, match="gap"):
        planner.entry_poses(np.eye(4), -np.radians(3))
    assert len(planner.entry_poses(np.eye(4), -np.radians(15))) == 3


@pytest.mark.parametrize(
    "setting,value",
    [
        ("max_door_angle_rad", np.radians(116)),
        ("unlock_angle_rad", np.radians(92)),
        ("contact_speed_m_s", -0.01),
        ("max_force_n", float("nan")),
        ("door_contact_tool", [0, 0]),
        ("max_cartesian_step_m", 0.04),
    ],
)
def test_invalid_configuration_rejected_before_execution(model, setting, value):
    config = Settings(**{setting: value})
    with pytest.raises(ValueError):
        ArcPlanner(model, config)
