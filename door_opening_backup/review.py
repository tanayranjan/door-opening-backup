"""One ENTER, one immutable prepared action. The browser has no motion-control endpoint."""

import hashlib
import json
import select
import sys
import time
from dataclasses import dataclass, field

import numpy as np

from .geometry import checked_transform


class ReviewError(RuntimeError):
    pass


@dataclass
class StepRequest:
    kind: str
    name: str = ""
    motion: object = None

    @property
    def label(self):
        if self.motion is not None:
            return self.motion.phase
        return f"{self.kind} {self.name}".strip()


@dataclass
class PreparedStep:
    token: str
    request: StepRequest
    frames: list
    machine_pose: object
    start_state: dict
    simulation: bool
    collision_checked: bool = False
    diagnostics: list = field(default_factory=list)
    tcp_gripper: object = field(default_factory=lambda: np.eye(4))

    def payload(self):
        if not self.token or len(self.frames) < 2:
            raise ReviewError("prepared preview needs an execution token and sampled path")
        start_q = np.asarray(self.start_state["joints"], float)
        start_tcp = checked_transform(self.start_state["tcp"])
        if (
            start_q.shape != (6,)
            or not np.isfinite(start_q).all()
            or not np.allclose(start_q, self.frames[0]["joints"], atol=1e-7)
            or not np.allclose(start_tcp, self.frames[0]["tcp"], atol=1e-7)
            or abs(float(self.frames[0]["t"])) > 1e-8
        ):
            raise ReviewError("preview does not start at the recorded stopped robot state")
        previous = -1.0
        for frame in self.frames:
            t = float(frame["t"])
            q = np.asarray(frame["joints"], float)
            checked_transform(frame["tcp"])
            if not np.isfinite(t) or t <= previous or q.shape != (6,) or not np.isfinite(q).all():
                raise ReviewError("invalid prepared robot trajectory")
            for name in ("door_angle", "latch_angle", "gripper_width_mm"):
                if not np.isfinite(float(frame[name])):
                    raise ReviewError("nonfinite object/gripper preview")
            previous = t
        if self.machine_pose is not None:
            checked_transform(self.machine_pose)
        checked_transform(self.tcp_gripper)
        motion = self.request.motion
        motion_payload = (
            None
            if motion is None
            else dict(
                target=motion.target.tolist(),
                phase=motion.phase,
                contact=motion.contact,
                speed_m_s=motion.speed_m_s,
                force_limit_n=motion.force_limit_n,
                object_angle=motion.object_angle,
                normal_base=motion.normal_base.tolist(),
            )
        )
        return dict(
            token=self.token,
            label=self.request.label,
            kind=self.request.kind,
            name=self.request.name,
            motion=motion_payload,
            frames=self.frames,
            machine_pose=None
            if self.machine_pose is None
            else np.asarray(self.machine_pose).tolist(),
            start_state=self.start_state,
            simulation=self.simulation,
            collision_checked=self.collision_checked,
            diagnostics=self.diagnostics,
            tcp_gripper=np.asarray(self.tcp_gripper).tolist(),
        )

    def digest(self):
        return hashlib.sha256(
            json.dumps(self.payload(), sort_keys=True, allow_nan=False).encode()
        ).hexdigest()


def dispatch(backend, request):
    if request.kind in ("move", "unload"):
        return getattr(backend, request.kind)(request.motion)
    if request.kind == "view":
        return backend.view(request.name)
    if request.kind in ("close_gripper", "release_latch"):
        return getattr(backend, request.kind)()
    raise ReviewError(f"unknown physical action: {request.kind}")


class AutomaticSimulationReview:
    """Explicit bypass for offline tests/demos only. Hardware cannot use it."""

    def perform(self, backend, request):
        if getattr(backend, "simulation", False) is not True:
            raise ReviewError("automatic review is allowed only for a simulation backend")
        return dispatch(backend, request)


class TerminalReview:
    def __init__(self, preview=None, *, input_stream=None, output=None, clock=time.monotonic):
        self.preview = preview
        self.input_stream = input_stream or sys.stdin
        self.output = output or sys.stdout
        self.clock = clock
        self.counter = 0
        self.audit = []
        self.last_wait_s = 0.0

    def wait_enter(self, backend):
        while True:
            backend.review_health()
            # Poll while waiting so sensor/robot faults stop a paused run promptly.
            if hasattr(self.input_stream, "fileno"):
                try:
                    ready, _, _ = select.select([self.input_stream], [], [], 0.1)
                    if not ready:
                        continue
                except (ValueError, OSError):
                    pass  # StringIO test inputs, Windows console fallback below
            line = self.input_stream.readline()
            if line == "":
                raise ReviewError("confirmation input closed: no action authorized")
            if line.rstrip("\r\n") == "":
                return
            if line.strip().lower() in ("q", "quit", "abort", "stop"):
                raise ReviewError("operator aborted before execution")
            print("Press ENTER for this step, or type q then ENTER to abort.", file=self.output)

    def perform(self, backend, request):
        self.counter += 1
        if not getattr(backend, "simulation", False) and not (
            hasattr(self.input_stream, "isatty") and self.input_stream.isatty()
        ):
            raise ReviewError(
                "hardware confirmation requires an interactive terminal, not piped input"
            )
        plan = backend.prepare_step(request)
        digest = plan.digest()
        if self.preview is None:
            raise ReviewError("a looping preview is required for supervised execution")
        self.preview.show(plan)
        print(
            f"\nStep {self.counter}: {request.label}\n"
            f"Looping preview: {self.preview.url}\n"
            "Inspect the preview. ENTER executes ONLY this step; q + ENTER aborts.",
            file=self.output,
            flush=True,
        )
        # Already buffered ENTER presses cannot approve future actions.
        if hasattr(self.input_stream, "isatty") and self.input_stream.isatty():
            try:
                import termios

                termios.tcflush(self.input_stream.fileno(), termios.TCIFLUSH)
            except (ImportError, OSError, ValueError):
                pass
        try:
            wait_start = self.clock()
            while True:
                self.wait_enter(backend)
                if self.preview.was_viewed(plan.token):
                    break
                print(
                    "The current preview has not been loaded recently. Open its URL, inspect "
                    "this step, then press ENTER again.",
                    file=self.output,
                    flush=True,
                )
            self.last_wait_s = self.clock() - wait_start
            backend.review_health()
            if plan.digest() != digest:
                raise ReviewError("prepared trajectory changed after preview; prepare a new step")
            backend.validate_prepared(plan)
            if plan.digest() != digest:
                raise ReviewError("validation changed the approved trajectory")
            self.preview.status("executing")
            result = backend.execute_prepared(plan)
            self.preview.status("completed")
            self.audit.append(
                dict(
                    step=self.counter,
                    label=request.label,
                    token=plan.token,
                    digest=digest,
                    result="completed",
                )
            )
            return result
        except BaseException:
            self.preview.status("aborted")
            backend.stop()
            raise
