"""Use the organiser's HardwareClient, never a direct robot connection.

HardwareBackend deliberately needs a cell motion service for collision planning
and guarded contact. The current hardware server has neither. Constructing a
read-only observer is supported now; executing contact with position-only calls
is not silently substituted for force control.
"""

import time
from copy import deepcopy

import numpy as np

from .controller import TaskError
from .geometry import checked_transform
from .latch import LatchDetector
from .perception import DoorDetector, PerceptionError
from .review import ReviewError, StepRequest
from .tracking import HingeTracker


class HardwareBackend:
    simulation = False

    def __init__(
        self,
        hw,
        model,
        settings,
        *,
        switch_monitor=None,
        motion_service=None,
        views=None,
        roi=None,
        clock=time.monotonic,
        timestamp_clock=time.time,
        camera_clock_offset_s=0.0,
    ):
        self.hw, self.model, self.settings = hw, model, settings
        self.switch_monitor, self.motion_service = switch_monitor, motion_service
        self.views = views or {"overview": "blue_door_overview", "latch": "blue_latch_view"}
        self.detector, self.latch_detector = DoorDetector(model, roi=roi), LatchDetector(model)
        self.tracker = HingeTracker(model, surface_x=0.0)
        self.clock = clock
        self.timestamp_clock = timestamp_clock
        self.camera_clock_offset_s = camera_clock_offset_s
        self.machine_pose = None
        self.in_contact = False
        self.phase = "overview"
        self._last_frame_timestamp = None
        self._pending_plan = None

    def require_capabilities(self):
        if self.motion_service is None:
            raise TaskError(
                "execution needs a collision planner and guarded-contact motion service; "
                "the current HardwareClient is position-only"
            )
        if self.switch_monitor is None:
            raise TaskError("execution requires a running DoorSwitchMonitor")
        for name in (
            "require_ready",
            "prepare_step",
            "validate_prepared",
            "execute_prepared",
            "hold_health",
            "stop",
        ):
            if not callable(getattr(self.motion_service, name, None)):
                raise TaskError(f"motion service is missing {name}()")
        self.motion_service.require_ready(self.hw, self.model, self.settings, self.switch_monitor)

    def machine_from_observation(self, initial):
        return initial.pose @ np.linalg.inv(self.model.door_transform(0))

    def review_health(self):
        if self.switch_state() not in ("SEATED", "RELEASED"):
            self.stop()
            raise ReviewError("switch heartbeat lost during review; run stopped")
        if self.motion_service.hold_health() is not True:
            self.stop()
            raise ReviewError("robot/contact hold is not healthy during review")

    def prepare_step(self, request):
        if request.kind == "view":
            request = StepRequest("view", self.views[request.name])
        plan = self.motion_service.prepare_step(
            deepcopy(request), None if self.machine_pose is None else self.machine_pose.copy()
        )
        if plan.simulation or not plan.collision_checked:
            raise ReviewError("hardware preview needs the actual collision-checked execution plan")
        if (
            plan.request.kind != request.kind
            or plan.request.name != request.name
            or plan.request.label != request.label
        ):
            raise ReviewError("motion service prepared a different action")
        if request.motion is not None:
            expected, actual = request.motion, plan.request.motion
            names = ("target", "speed_m_s", "force_limit_n", "normal_base", "object_angle")
            if (
                actual is None
                or any(not np.allclose(getattr(expected, n), getattr(actual, n)) for n in names)
                or expected.contact != actual.contact
            ):
                raise ReviewError("motion service changed requested pose or limits")
        self._pending_plan = (plan.token, plan.digest())
        return plan

    def validate_prepared(self, plan):
        self.review_health()
        if self._pending_plan != (plan.token, plan.digest()):
            raise ReviewError("prepared token was changed, replaced or already consumed")
        actual = self.hw.state()
        actual_q = np.asarray(actual["joints"], float)
        if (
            actual_q.shape != (6,)
            or not np.isfinite(actual_q).all()
            or np.max(np.abs(actual_q - plan.start_state["joints"])) > 0.005
        ):
            raise ReviewError("robot joints changed during review; prepare a new step")
        from .geometry import from_posture, rotation_error

        recorded = checked_transform(plan.start_state["tcp"])
        tcp = from_posture(actual["tcp_posture"])
        if (
            np.linalg.norm(tcp[:3, 3] - recorded[:3, 3]) > 0.003
            or rotation_error(tcp, recorded) > 0.02
        ):
            raise ReviewError("robot TCP changed during review; prepare a new step")
        width = self.hw.gripper_state()["width_mm"]
        if not np.isfinite(width) or abs(width - plan.start_state["gripper_width_mm"]) > 0.5:
            raise ReviewError("gripper changed during review; prepare a new step")
        if self.switch_state() != plan.start_state["switch"]:
            raise ReviewError("door switch changed during review; prepare a new step")
        if (self.machine_pose is None) != (plan.machine_pose is None) or (
            self.machine_pose is not None
            and not np.allclose(self.machine_pose, plan.machine_pose, atol=1e-8)
        ):
            raise ReviewError("machine localization changed during review")
        result = self.motion_service.validate_prepared(plan)
        if not result or result.get("valid") is not True or result.get("scene_fresh") is not True:
            raise ReviewError(
                "scene/contact state changed or cannot be re-observed; prepare new step"
            )

        if self._pending_plan != (plan.token, plan.digest()):
            raise ReviewError("motion service changed the trajectory during validation")

    def execute_prepared(self, plan):
        self.validate_prepared(plan)
        self._pending_plan = None  # one-use authorization, including failed attempts
        result = self.motion_service.execute_prepared(plan)
        self._arrived(result)
        if plan.request.kind == "unload" and result.get("contact_released") is not True:
            raise TaskError("motion service did not confirm unloaded finger contact")
        if plan.request.kind == "close_gripper":
            self._verify_closed_gripper()
        motion = plan.request.motion
        if motion is not None:
            self.phase = motion.phase
            if motion.phase in ("door_contact", "door_swing"):
                self.in_contact = True
        if plan.request.kind == "unload":
            self.in_contact = False
        return result

    def frame(self):
        start = self.clock()
        frame = self.hw.rgbd()
        # Contract: source timestamp is Unix seconds, with a verified host clock offset.
        try:
            timestamp = float(frame["timestamp"])
        except (ValueError, KeyError, TypeError) as exc:
            raise PerceptionError("camera timestamp must be Unix seconds") from exc
        if not np.isfinite(timestamp) or (
            self._last_frame_timestamp is not None and timestamp <= self._last_frame_timestamp
        ):
            raise PerceptionError("camera returned invalid/repeated/out-of-order timestamp")
        age = self.timestamp_clock() - timestamp - self.camera_clock_offset_s
        if not -0.1 <= age <= self.settings.frame_max_age_s:
            raise PerceptionError("stale camera frame or unsynchronized camera/host clocks")
        self._last_frame_timestamp = timestamp
        if self.clock() - start > self.settings.frame_max_age_s:
            raise PerceptionError("RGB-D transfer exceeded allowed frame age")
        # Frame metadata must refer to the current stopped wrist pose.
        actual = np.asarray(self.hw.state()["tcp_posture"], float)
        from .geometry import from_posture, rotation_error

        recorded = from_posture(frame["tcp_posture"])
        current = from_posture(actual)
        if (
            np.linalg.norm(recorded[:3, 3] - current[:3, 3]) > 0.003
            or rotation_error(recorded, current) > 0.02
        ):
            raise PerceptionError("frame robot pose does not match stopped current pose")
        return frame

    def observe_door(self, prior=None):
        frame = self.frame()
        start = self.clock()
        if self.machine_pose is not None and prior is not None and self.in_contact:
            result = self.tracker.track(frame, self.machine_pose, prior)
        else:
            result = self.detector.detect(frame, prior=prior)
        if self.clock() - start > self.settings.frame_max_age_s:
            raise PerceptionError("door processing exceeded observation age budget")
        return result

    def observe_latch(self, door_pose, expected=None, refine_pivot=False):
        frame = self.frame()
        start = self.clock()
        result = self.latch_detector.detect(
            frame, door_pose, expected=expected, refine_pivot=refine_pivot
        )
        if self.clock() - start > self.settings.frame_max_age_s:
            raise PerceptionError("latch processing exceeded observation age budget")
        return result

    def set_machine_pose(self, pose):
        self.machine_pose = pose.copy()

    def switch_state(self):
        if self.switch_monitor is None:
            return "UNKNOWN"
        return self.switch_monitor.snapshot()["state"]

    def view(self, name):
        raise ReviewError("hardware actions require TerminalReview and a prepared one-use plan")

    def close_gripper(self):
        raise ReviewError("hardware actions require TerminalReview and a prepared one-use plan")

    def _verify_closed_gripper(self):
        state = self.hw.gripper_state()
        ranges = state.get("external_range_mm")
        if (
            state.get("error")
            or state.get("busy")
            or state.get("grip_detected")
            or ranges is None
            or abs(state["width_mm"] - min(ranges)) > 1.0
        ):
            raise TaskError("gripper not at empty closed calibrated width")

    def _arrived(self, result):
        if result is None or result.get("status") != "arrived":
            raise TaskError(f"motion service did not report arrival: {result}")

    def move(self, motion):
        raise ReviewError("hardware actions require TerminalReview and a prepared one-use plan")

    def release_latch(self):
        raise ReviewError("hardware actions require TerminalReview and a prepared one-use plan")

    def unload(self, motion):
        raise ReviewError("hardware actions require TerminalReview and a prepared one-use plan")

    def stop(self):
        # Only the organiser's server may command the arm.
        try:
            self.hw.stop()
        finally:
            if self.motion_service is not None:
                self.motion_service.stop()
