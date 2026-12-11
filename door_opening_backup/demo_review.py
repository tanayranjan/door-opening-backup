"""Prepared nominal robot trajectories for the synthetic interactive demo."""

import uuid

import numpy as np

from .geometry import rotation_error, transform
from .kinematics import fk, ik, interpolate_pose
from .planning import ArcPlanner
from .review import PreparedStep, ReviewError

HOME = np.array([-1.57, -1.57, 1.57, -1.57, -1.57, 0.0])
TCP_OFFSET = [0.0, 0.0, 0.1353, 0.0, 0.0, 0.0]


def snapshot(backend):
    return dict(
        joints=backend.q.tolist(),
        tcp=fk(backend.q, TCP_OFFSET).tolist(),
        door_angle=backend.door_angle,
        latch_angle=backend.latch_angle,
        gripper_width_mm=35.0 if backend.closed else 73.0,
        switch=backend.switch_state(),
    )


def solve(target, seed):
    for guess in [seed, HOME, [0, -1.0, 1.5, -2.0, -1.57, 0], [2.0, -1.4, -1.5, -1.5, 1.57, 0]]:
        solution = ik(target, guess, TCP_OFFSET)
        if solution is not None:
            return solution
    raise ReviewError("nominal demo IK cannot reach this step; no movement approved")


def prepare(backend, request):
    start = snapshot(backend)
    initial_tcp = fk(backend.q, TCP_OFFSET)
    machine = getattr(backend, "estimated_machine", None)
    planner = ArcPlanner(backend.model)
    q0, q1 = backend.q.copy(), backend.q.copy()
    door0, door1 = backend.door_angle, backend.door_angle
    latch0, latch1 = backend.latch_angle, backend.latch_angle
    width0, width1 = start["gripper_width_mm"], start["gripper_width_mm"]
    target, cartesian = initial_tcp.copy(), False
    if request.kind == "view":
        if request.name == "overview":
            q1 = HOME.copy()
        else:
            target = planner.latch_pose(machine, backend.door_angle, backend.latch_angle)
            target[:3, 3] += (machine @ backend.model.door_transform(backend.door_angle))[
                :3, 0
            ] * 0.10
            q1 = solve(target, q0)
    elif request.kind in ("move", "unload"):
        target, cartesian = request.motion.target, True
        if request.motion.phase == "latch_push":
            latch1 = request.motion.object_angle
        if request.motion.phase == "door_swing":
            door1 = request.motion.object_angle
    elif request.kind == "close_gripper":
        width1 = 35.0
    elif request.kind == "release_latch":
        # Nominal guarded withdrawal; spring endpoint is an assumed demo behavior.
        target[:3, 3] += (machine @ backend.model.door_transform(door0))[:3, 0] * 0.08
        cartesian, door1 = True, backend.pop_angle
    else:
        raise ReviewError(f"unknown demo action: {request.kind}")
    if cartesian:
        count = max(
            12,
            int(np.linalg.norm(target[:3, 3] - initial_tcp[:3, 3]) / 0.012),
            int(rotation_error(initial_tcp, target) / 0.04),
        )
        q_path, seed = [], q0.copy()
        for fraction in np.linspace(0, 1, count):
            pose = interpolate_pose(initial_tcp, target, fraction)
            seed = ik(pose, seed, TCP_OFFSET)
            if seed is None:
                raise ReviewError("nominal demo Cartesian path has no continuous IK solution")
            q_path.append(seed.copy())
    else:
        q_path = [(1 - f) * q0 + f * q1 for f in np.linspace(0, 1, 36)]
    for q in q_path:
        if np.max(np.abs(q)) > 2 * np.pi or abs(q[2]) > np.pi:
            raise ReviewError("nominal demo path exceeds UR20 joint limits")
    speed = request.motion.speed_m_s if request.motion is not None else 0.03
    duration = max(
        0.5,
        np.linalg.norm(fk(q_path[-1], TCP_OFFSET)[:3, 3] - initial_tcp[:3, 3]) / speed,
        np.max(np.abs(q_path[-1] - q0)) / 0.25,
    )
    frames = []
    for q, fraction in zip(q_path, np.linspace(0, 1, len(q_path))):
        frames.append(
            dict(
                t=float(fraction * duration),
                joints=q.tolist(),
                tcp=fk(q, TCP_OFFSET).tolist(),
                door_angle=float(door0 + fraction * (door1 - door0)),
                latch_angle=float(latch0 + fraction * (latch1 - latch0)),
                gripper_width_mm=float(width0 + fraction * (width1 - width0)),
            )
        )
    return PreparedStep(
        uuid.uuid4().hex,
        request,
        frames,
        machine,
        start,
        True,
        diagnostics=[
            "Synthetic fixture; nominal IK only; no collision/force model",
            "Virtual observation cameras are not solved from wrist mounting",
        ],
        tcp_gripper=transform(translation=[0, 0, -0.1353]),
    )


def validate(backend, plan):
    if snapshot(backend) != plan.start_state:
        raise ReviewError("demo state changed during review; prepare a new preview")
    if backend.switch_state() == "UNKNOWN":
        raise ReviewError("door switch UNKNOWN during review")
    current_machine = getattr(backend, "estimated_machine", None)
    if (current_machine is None) != (plan.machine_pose is None):
        raise ReviewError("machine localization changed during review")
    if current_machine is not None and not np.allclose(current_machine, plan.machine_pose):
        raise ReviewError("machine localization changed during review")
