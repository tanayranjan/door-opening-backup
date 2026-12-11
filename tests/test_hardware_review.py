import io

import numpy as np
import pytest

from door_opening_backup.geometry import posture
from door_opening_backup.hardware import HardwareBackend
from door_opening_backup.kinematics import fk
from door_opening_backup.planning import Settings
from door_opening_backup.review import ReviewError, StepRequest, TerminalReview
from door_opening_backup.synthetic import DemoBackend


def fixture_backend(model):
    demo = DemoBackend(model, use_images=False)

    class Hardware:
        def __init__(self):
            self.q = demo.q.copy()
            self.stopped = False

        def state(self):
            return dict(
                joints=self.q.tolist(), tcp_posture=posture(fk(self.q, [0, 0, 0.1353, 0, 0, 0]))
            )

        def gripper_state(self):
            return {"width_mm": 73.0}

        def stop(self):
            self.stopped = True

    class Switch:
        def snapshot(self):
            return {"state": "RELEASED"}

    class Service:
        def __init__(self):
            self.executed = 0
            self.scene_fresh = True
            self.mutate = False

        def prepare_step(self, request, machine_pose):
            result = demo.prepare_step(StepRequest("view", "overview"))
            result.request = request
            result.simulation = False
            result.collision_checked = True
            return result

        def hold_health(self):
            return True

        def validate_prepared(self, plan):
            if self.mutate:
                plan.frames[-1]["joints"][0] += 0.2
            return {"valid": True, "scene_fresh": self.scene_fresh}

        def execute_prepared(self, plan):
            self.executed += 1
            return {"status": "arrived"}

        def stop(self):
            pass

    hw, service = Hardware(), Service()
    backend = HardwareBackend(
        hw, model, Settings(), motion_service=service, switch_monitor=Switch()
    )
    return backend, hw, service


@pytest.mark.parametrize("fault", ["joints", "nan_joints", "scene", "changed_path"])
def test_hardware_rejects_stale_scene_or_changed_path_after_confirmation(model, fault):
    backend, hw, service = fixture_backend(model)
    plan = backend.prepare_step(StepRequest("view", "overview"))
    if fault == "joints":
        hw.q[0] += 0.02
    elif fault == "nan_joints":
        hw.q[0] = np.nan
    elif fault == "scene":
        service.scene_fresh = False
    else:
        service.mutate = True
    with pytest.raises(ReviewError):
        backend.execute_prepared(plan)
    assert service.executed == 0


def test_hardware_executes_exactly_one_prepared_token(model):
    backend, _, service = fixture_backend(model)
    plan = backend.prepare_step(StepRequest("view", "overview"))
    backend.execute_prepared(plan)
    with pytest.raises(ReviewError, match="consumed"):
        backend.execute_prepared(plan)
    assert service.executed == 1


def test_hardware_cannot_accept_piped_enter_or_direct_move(model):
    backend, _, service = fixture_backend(model)
    with pytest.raises(ReviewError, match="terminal"):
        TerminalReview(input_stream=io.StringIO("\n")).perform(
            backend, StepRequest("view", "overview")
        )
    with pytest.raises(ReviewError, match="TerminalReview"):
        backend.move(None)
    assert service.executed == 0
