"""Contract for approved plan/review/execute integration, never a direct robot bypass."""

from typing import Protocol

from .review import PreparedStep, StepRequest


class MotionService(Protocol):
    def require_ready(self, hw, model, settings, switch_monitor) -> None:
        """Reject before any motion unless tool/camera/scene calibration is verified.

        Check full-link/cable collision planning, contact servo/wrench availability,
        measured finger/TCP geometry, joint/workspace limits and camera visibility.
        Install an independent watchdog for switch loss and robot/contact faults
        during motion AND while the operator reviews the next step. A contact hold
        must stay stable and force-limited, or stop; ENTER is not a safety system.
        """
        ...

    def prepare_step(self, request: StepRequest, machine_pose) -> PreparedStep:
        """Plan without moving hardware; return the exact path to be executed.

        Include sampled joints, base-frame TCP poses, gripper width, predicted door
        and latch angles, and calibrated T_TCP_gripper-CAD in tcp_gripper. The first
        frame and start_state must represent current stopped hardware. Fixed cabinet
        pose is T_base_machine from perception; do not move the robot base to match it.
        Use a one-use token and store the full timed trajectory/command internally.
        Return simulation=False and collision_checked=True only after full swept-volume
        validation. Include contact surfaces, velocity/wrench limits and allowed finger
        patch; no unintended contacts are allowed. The nominal browser geometry is
        illustrative, not the collision validator. Gripper close also needs a plan.

        view requests use actual taught-point names. release_latch includes the possible
        spring sweep; unload must ramp force to zero before withdrawing the fingers.
        """
        ...

    def validate_prepared(self, plan: PreparedStep) -> dict:
        """After ENTER, re-observe robot, door/latch and obstacles without moving.

        Return {'valid': True, 'scene_fresh': True} only if they still agree with
        the stored start state and collision scene. An unobservable/stale object
        must reject. Do not silently replan or alter the displayed trajectory.
        """
        ...

    def execute_prepared(self, plan: PreparedStep) -> dict:
        """Consume token once and execute EXACTLY its stored trajectory/command.

        Monitor force/contact/slip, object tracking, joint/velocity/workspace limits
        and the switch at servo/watchdog rate, including during blocking hardware
        calls. Stop on faults. Return {'status': 'arrived'} only after arrival; for
        unload also require {'contact_released': True}. Closing-force commands do
        not measure the arm's contact wrench. No direct robot connections are allowed.
        """
        ...

    def hold_health(self) -> bool:
        """Nonblocking status of the independent robot/contact-hold watchdog."""
        ...

    def stop(self) -> None:
        """Stop via organiser hardware server, then stop local motion/watchdog tasks."""
        ...
