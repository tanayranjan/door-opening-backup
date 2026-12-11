import io

import numpy as np
import pytest

from door_opening_backup.controller import DoorOpeningTask
from door_opening_backup.review import (
    AutomaticSimulationReview,
    ReviewError,
    StepRequest,
    TerminalReview,
)
from door_opening_backup.synthetic import DemoBackend


class Preview:
    url = "http://test-preview"

    def __init__(self, mutate=None):
        self.plans, self.states = [], []
        self.mutate = mutate

    def show(self, plan):
        self.plans.append(plan)
        if self.mutate:
            self.mutate(plan)

    def was_viewed(self, token):
        return bool(self.plans) and self.plans[-1].token == token

    def status(self, value):
        self.states.append(value)


def reviewer(text, preview=None):
    return TerminalReview(
        preview or Preview(), input_stream=io.StringIO(text), output=io.StringIO()
    )


@pytest.mark.parametrize("answer", ["q\n", "", "stop\n"])
def test_abort_or_eof_never_executes(model, answer):
    backend = DemoBackend(model, use_images=False)
    with pytest.raises(ReviewError):
        reviewer(answer).perform(backend, StepRequest("close_gripper"))
    assert not backend.closed
    assert not backend.motions
    assert backend.stopped


def test_only_enter_approves_and_one_enter_authorizes_one_action(model):
    backend = DemoBackend(model, use_images=False)
    review = reviewer("yes\n\nq\n")
    review.perform(backend, StepRequest("close_gripper"))
    assert backend.closed
    assert len(review.audit) == 1
    with pytest.raises(ReviewError):
        review.perform(backend, StepRequest("view", "overview"))
    assert len(review.audit) == 1


@pytest.mark.parametrize("fault", ["switch", "door", "joints"])
def test_changed_state_after_enter_rejects_stale_preview(model, fault):
    backend = DemoBackend(model, use_images=False)

    class ChangedInput(io.StringIO):
        def readline(self):
            if fault == "switch":
                backend.switch_fault = True
            elif fault == "door":
                backend.door_angle = -0.1
            else:
                backend.q[0] += 0.02
            return "\n"

    review = TerminalReview(Preview(), input_stream=ChangedInput(), output=io.StringIO())
    with pytest.raises((ReviewError, RuntimeError)):
        review.perform(backend, StepRequest("close_gripper"))
    assert not backend.closed
    assert backend.stopped


def test_preview_cannot_change_approved_trajectory(model):
    backend = DemoBackend(model, use_images=False)
    preview = Preview(mutate=lambda p: p.frames[-1]["joints"].__setitem__(0, 1.0))
    with pytest.raises(ReviewError, match="changed"):
        reviewer("\n", preview).perform(backend, StepRequest("close_gripper"))
    assert not backend.closed


def test_prepared_token_is_one_use(model):
    backend = DemoBackend(model, use_images=False)
    plan = backend.prepare_step(StepRequest("view", "overview"))
    backend.execute_prepared(plan)
    with pytest.raises(RuntimeError, match="consumed"):
        backend.execute_prepared(plan)


def test_preview_required_before_hardware_action(model):
    backend = DemoBackend(model, use_images=False)
    with pytest.raises(ReviewError, match="preview"):
        TerminalReview(input_stream=io.StringIO("\n")).perform(
            backend, StepRequest("close_gripper")
        )
    assert not backend.closed


def test_auto_bypass_cannot_be_used_for_hardware():
    class Hardware:
        simulation = False

        def close_gripper(self):
            raise AssertionError("must not execute")

    with pytest.raises(ReviewError, match="simulation"):
        AutomaticSimulationReview().perform(Hardware(), StepRequest("close_gripper"))


def test_full_supervised_sequence_previews_detected_scene_and_every_action(model):
    backend = DemoBackend(model, use_images=False)
    preview = Preview()
    review = reviewer("\n" * 700, preview)
    task = DoorOpeningTask(model, backend, reviewer=review, sleep=lambda _: None)
    # Keep dwell bounded when sleep is a test stand-in.
    task.settings.retained_dwell_s = 0.001
    result = task.run()
    assert result["status"] == "complete"
    assert len(review.audit) == len(preview.plans)
    assert len(review.audit) == len(backend.motions) + 5  # three views, close, release
    assert preview.plans[0].machine_pose is None
    assert np.allclose(preview.plans[1].machine_pose, backend.estimated_machine)
    assert not np.allclose(preview.plans[1].machine_pose, np.eye(4))
    assert preview.plans[-1].request.kind == "unload"
    assert all(p.frames and len(p.frames[0]["joints"]) == 6 for p in preview.plans)
