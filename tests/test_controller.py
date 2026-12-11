import numpy as np
import pytest

from door_opening_backup.controller import DoorOpeningTask, TaskError
from door_opening_backup.geometry import rotation_error
from door_opening_backup.hardware import HardwareBackend
from door_opening_backup.planning import Settings
from door_opening_backup.review import AutomaticSimulationReview
from door_opening_backup.synthetic import DemoBackend


class FakeTime:
    def __init__(self):
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


def run_task(model, backend, **settings):
    timer = FakeTime()
    task = DoorOpeningTask(
        model,
        backend,
        Settings(**settings),
        clock=timer.clock,
        sleep=timer.sleep,
        reviewer=AutomaticSimulationReview(),
    )
    return task.run()


def test_two_stages_and_retention_only_after_robot_unloaded(model):
    backend = DemoBackend(model, use_images=False)
    report = run_task(model, backend)
    assert report["status"] == "complete"
    assert backend.closed and backend.unloaded
    assert not backend.stopped
    assert backend.motions[-1].phase == "door_unload"
    assert backend.switch_state() == "SEATED"
    latch = [p for p in backend.motions if p.phase == "latch_push"]
    door = [p for p in backend.motions if p.phase == "door_swing"]
    assert np.degrees(latch[-1].object_angle) >= 80
    assert np.degrees(door[-1].object_angle) <= -95
    for path in (latch, door):
        for a, b in zip(path, path[1:]):
            assert np.linalg.norm(a.target[:3, 3] - b.target[:3, 3]) <= 0.002001
            assert rotation_error(a.target, b.target) <= np.radians(2.001)


@pytest.mark.parametrize(
    "fault,expected",
    [
        ({"switch_fault": True}, "UNKNOWN"),
        ({"slip": True}, "progress|follow"),
        ({"pop_angle_deg": 3}, "gap too small"),
        ({"lose_retention": True}, "after unloading"),
        ({"seat_angle_deg": 110}, "angle limit"),
        ({"seat_angle_deg": 25}, "implausible"),
    ],
)
def test_failure_never_reports_success_and_stops(model, fault, expected):
    backend = DemoBackend(model, use_images=False, **fault)
    with pytest.raises(TaskError, match=expected):
        run_task(model, backend)
    assert backend.stopped
    if fault.get("switch_fault"):
        assert not backend.motions
    if "pop_angle_deg" in fault:
        assert not any(m.phase.startswith("door_") for m in backend.motions)


def test_switch_loss_during_motion_prevents_next_command(model):
    class Disconnect(DemoBackend):
        def move(self, motion):
            super().move(motion)
            self.switch_fault = True

    backend = Disconnect(model, use_images=False)
    with pytest.raises(TaskError, match="UNKNOWN"):
        run_task(model, backend)
    assert len(backend.motions) == 1
    assert backend.stopped


def test_position_only_hardware_refuses_before_any_robot_move(model):
    class NoMotionHardware:
        def __init__(self):
            self.stopped = False

        def stop(self):
            self.stopped = True

        def __getattr__(self, name):
            raise AssertionError(f"hardware should not receive {name} before readiness passes")

    hardware = NoMotionHardware()
    backend = HardwareBackend(hardware, model, Settings())
    with pytest.raises(TaskError, match="position-only"):
        run_task(model, backend)
    assert hardware.stopped


def test_larger_spring_motion_is_not_limited_to_small_tracking_window(model):
    backend = DemoBackend(model, use_images=False, pop_angle_deg=30)
    report = run_task(model, backend)
    assert report["status"] == "complete"


def test_real_monitor_unknown_is_not_replaced_with_last_seated(model):
    class Monitor:
        def snapshot(self):
            return {"state": "UNKNOWN", "seated": None, "age_s": 1.1}

    backend = HardwareBackend(None, model, Settings(), switch_monitor=Monitor())
    assert backend.switch_state() == "UNKNOWN"


def test_camera_rejects_stale_first_frame_and_repeated_frames(model):
    from door_opening_backup.perception import PerceptionError
    from door_opening_backup.synthetic import render_door

    frame, _ = render_door(model)

    class Camera:
        def rgbd(self):
            return frame

        def state(self):
            return {"tcp_posture": frame["tcp_posture"]}

    frame["timestamp"] = 100.0
    backend = HardwareBackend(Camera(), model, Settings(), timestamp_clock=lambda: 104.0)
    with pytest.raises(PerceptionError, match="stale"):
        backend.frame()
    backend.timestamp_clock = lambda: 100.1
    backend.frame()
    with pytest.raises(PerceptionError, match="repeated"):
        backend.frame()


def test_read_only_hardware_observer_uses_only_camera_and_state(model):
    import time

    from door_opening_backup.synthetic import render_door

    frame, _ = render_door(model)
    frame["timestamp"] = time.time()

    class ReadOnlyCamera:
        def rgbd(self):
            return frame

        def state(self):
            return {"tcp_posture": frame["tcp_posture"]}

        def __getattr__(self, name):
            raise AssertionError(f"read-only observer must not call {name}")

    backend = HardwareBackend(ReadOnlyCamera(), model, Settings())
    result = backend.observe_door()
    assert np.linalg.norm(result.pose[:3, 3] - model.hinge) < 0.004
