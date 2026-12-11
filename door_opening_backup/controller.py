"""Bounded, feedback-driven state machine for the two door tasks only."""

import time

import numpy as np

from .geometry import checked_transform, transform
from .planning import ArcPlanner
from .review import StepRequest, TerminalReview


class TaskError(RuntimeError):
    pass


class DoorOpeningTask:
    """Backend contract is implemented by DemoBackend and HardwareBackend.

    observe_* must return a fresh, accepted observation after the arm stops.
    move() must return only after arrival; contact moves must be monitored and
    stopped by the backend on force/contact/tracking faults. Slow external camera
    processing is unsuitable for a contact servo loop.
    """

    def __init__(
        self,
        model,
        backend,
        settings=None,
        *,
        reviewer=None,
        clock=time.monotonic,
        sleep=time.sleep,
    ):
        self.model, self.backend = model, backend
        self.planner = ArcPlanner(model, settings)
        self.settings = self.planner.settings
        self.clock, self.sleep = clock, sleep
        self.events = []
        self.reviewer = reviewer if reviewer is not None else TerminalReview()

    def action(self, kind, *, motion=None, name=""):
        self.switch()
        result = self.reviewer.perform(self.backend, StepRequest(kind, name, motion))
        # Human review time does not consume the operation's motion-time budget.
        self.end_time += getattr(self.reviewer, "last_wait_s", 0.0)
        self.switch()
        return result

    def event(self, state, **details):
        self.events.append(dict(state=state, **details))

    def deadline(self):
        if self.clock() >= self.end_time:
            raise TaskError("door-opening operation timed out")

    def switch(self):
        self.deadline()
        state = self.backend.switch_state()
        if state not in ("SEATED", "RELEASED"):
            raise TaskError("door switch UNKNOWN: heartbeat missing or USB fault")
        return state

    def door_angle(self, machine, prediction):
        self.deadline()
        prior = None if prediction is None else machine @ self.model.door_transform(prediction)
        estimate = self.backend.observe_door(prior=prior)
        try:
            return self.model.angle_from_door(machine, estimate.pose)
        except ValueError as exc:
            raise TaskError(str(exc)) from exc

    def move(self, motion):
        self.switch()
        self.action("move", motion=motion)
        self.deadline()
        self.switch()

    def run(self):
        self.end_time = self.clock() + self.settings.operation_timeout_s
        try:
            return self._run()
        except BaseException as exc:
            self.event("ABORTED", reason=str(exc))
            # Do not attempt a blind retreat from an uncertain contact/door pose.
            try:
                self.backend.stop()
            except Exception:
                pass
            raise

    def _run(self):
        s, p, m, b = self.settings, self.planner, self.model, self.backend
        # Readiness is checked before any motion, including taught observation points.
        b.require_capabilities()
        if self.switch() != "RELEASED":
            raise TaskError("initial stopper state must be RELEASED")
        self.event("OBSERVE_CLOSED_DOOR")
        self.action("view", name="overview")
        initial = b.observe_door(prior=None)
        self.event("DOOR_LOCALIZED", **initial.report())
        # Precondition: door mechanically verified closed at start. The plane alone
        # cannot establish cabinet pose and door angle independently.
        machine = checked_transform(b.machine_from_observation(initial))
        if abs(m.angle_from_door(machine, initial.pose)) > np.radians(2):
            raise TaskError("door must be closed before starting latch release")
        b.set_machine_pose(machine)
        self.switch()
        self.action("close_gripper")
        near_door = b.observe_door(prior=initial.pose)
        if abs(m.angle_from_door(machine, near_door.pose)) > np.radians(2):
            raise TaskError("door moved before latch contact")
        self.switch()
        self.action("view", name="latch")
        latch_estimate = b.observe_latch(
            machine @ m.door_transform(0), expected=0.0, refine_pivot=True
        )
        correction = np.asarray(latch_estimate.pivot_correction_door, float)
        if (
            correction.shape != (3,)
            or not np.isfinite(correction).all()
            or np.max(np.abs(correction)) > 0.006
        ):
            raise TaskError("latch pivot correction outside local refinement bounds")
        latch = latch_estimate.angle
        if latch > np.radians(8):
            raise TaskError("initial latch is not in its expected locked orientation")
        self.event(
            "PUSH_LATCH",
            initial_angle_deg=float(np.degrees(latch)),
            pivot_correction_door_m=correction.tolist(),
        )
        target = p.latch_pose(machine, 0, latch, correction)
        approach = target.copy()
        normal = (machine @ m.door_transform(0) @ m.latch_transform(latch))[:3, 0]
        approach[:3, 3] += normal * s.approach_clearance_m
        self.move(p.motion(approach, "latch_stage", latch, normal, contact=False))
        self.move(p.motion(target, "latch_contact", latch, normal))
        latch_steps = 0
        # 82deg is the goal; >=80deg is the model's measured release threshold.
        while latch < np.radians(80):
            self.deadline()
            lever = m.latch_point - p.tool_rotation @ np.asarray(s.latch_contact_tool)
            radius = np.linalg.norm(np.cross(m.latch_axis, lever))
            nxt = p.next_angle(latch, s.unlock_angle_rad, radius)
            normal = (machine @ m.door_transform(0) @ m.latch_transform(nxt))[:3, 0]
            self.move(
                p.motion(p.latch_pose(machine, 0, nxt, correction), "latch_push", nxt, normal)
            )
            latch_reference = machine @ m.door_transform(0) @ transform(translation=correction)
            observed = b.observe_latch(latch_reference, expected=nxt).angle
            if abs(observed - nxt) > s.angle_tracking_tolerance_rad:
                raise TaskError("latch did not follow push: lost contact, jam or perception error")
            if observed < latch + np.radians(0.1):
                raise TaskError("latch is not making progress")
            latch = observed
            latch_steps += 1
            if latch_steps > 150:
                raise TaskError("latch iteration limit reached")
        self.event("LATCH_RELEASED", angle_deg=float(np.degrees(latch)))
        self.switch()
        self.action("release_latch")  # Guarded retreat includes possible spring motion.
        self.switch()
        self.action("view", name="overview")
        self.event("MEASURE_SPRING_GAP")
        pop_deadline = min(self.end_time, self.clock() + s.pop_timeout_s)
        angle = 0.0
        while self.clock() < pop_deadline:
            self.switch()
            # Spring motion is not a small servo step; validate against the fixed
            # hinge instead of limiting the search to +/-18deg about closed.
            angle = self.door_angle(machine, None)
            if m.free_edge_gap(angle) >= s.entry_clearance_m:
                break
            self.sleep(0.05)
        else:
            raise TaskError("spring-opened gap too small for finger entry; needs a pull/hook step")
        self.event(
            "ENTER_DOOR_GAP",
            angle_deg=float(np.degrees(angle)),
            free_edge_displacement_m=float(m.free_edge_gap(angle)),
        )
        if self.switch() != "RELEASED":
            raise TaskError("stopper SEATED before opening: inspect switch placement")
        stage, behind, contact = p.entry_poses(machine, angle)
        normal = p.door_normal(machine, angle)
        for pose, phase in [(stage, "door_stage"), (behind, "door_insert")]:
            self.move(p.motion(pose, phase, angle, normal, contact=False))
        self.move(p.motion(contact, "door_contact", angle, normal))
        self.event("SWING_DOOR")
        seated = False
        for _ in range(1200):
            if self.switch() == "SEATED":
                seated = True
                break
            if angle <= -s.max_door_angle_rad + 1e-6:
                raise TaskError("door angle limit reached without stopper contact")
            lever = m.edge_contact - p.tool_rotation @ np.asarray(s.door_contact_tool)
            nxt = p.next_angle(angle, -s.max_door_angle_rad, np.linalg.norm(lever[:2]))
            normal = p.door_normal(machine, nxt)
            self.move(p.motion(p.door_pose(machine, nxt), "door_swing", nxt, normal))
            observed = self.door_angle(machine, nxt)
            if abs(observed - nxt) > s.angle_tracking_tolerance_rad:
                raise TaskError("door did not follow hinge arc: lost contact, jam or slip")
            if observed > angle - np.radians(0.015) and self.switch() != "SEATED":
                raise TaskError("door is not making opening progress")
            angle = observed
        if not seated:
            raise TaskError("door iteration limit reached")
        if abs(angle) < s.min_seated_angle_rad:
            raise TaskError("stopper reported SEATED at an implausible door angle")
        self.event("UNLOAD_CONTACT")
        if self.switch() != "SEATED":
            raise TaskError("stopper contact lost before unloading")
        # Move away from the inner face; do not keep the switch pressed with the robot.
        unload = p.door_pose(machine, angle)
        normal = p.door_normal(machine, angle)
        unload[:3, 3] -= normal * s.unload_distance_m
        self.action("unload", motion=p.motion(unload, "door_unload", angle, normal))
        dwell_end = self.clock() + s.retained_dwell_s
        while self.clock() < dwell_end:
            if self.switch() != "SEATED":
                raise TaskError("door lost stopper contact after unloading")
            self.sleep(0.02)
        if self.switch() != "SEATED":
            raise TaskError("door retention not established")
        self.event("COMPLETE", angle_deg=float(np.degrees(angle)))
        return dict(status="complete", machine_pose=machine.tolist(), events=self.events)
