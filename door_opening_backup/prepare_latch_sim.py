"""Prepare nominal simulation camera, vertical-jaw geometry and observation IK."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from .autonomous_latch import LatchRunSettings, nominal_sim_calibration
from .geometry import transform
from .latch_dataset import atomic_json
from .latch_tool_geometry import finger_geometry
from .model import MachineModel
from .sim_arm import SimArm


def prepare(world, camera, noise, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    arm, model = SimArm(world), MachineModel.from_mjcf(world.scene)
    base_machine = np.linalg.inv(arm.base_world())
    up = base_machine[:3, 2]
    # Approach the upper latch from the machine front. Pointing all the way
    # toward the hinge makes the nominal measured bench layout unreachable.
    forward = -base_machine[:3, 0]
    # Local finger separation is X. Make X point down; right jaw is lower.
    xaxis = -up
    yaxis = np.cross(forward, xaxis)
    orient = np.column_stack((xaxis, yaxis, forward))
    approach = base_machine[:3, 0]
    geometry = finger_geometry(world, orient, 38., -approach)
    calibration = nominal_sim_calibration(world)
    calibration.finger_contact_flange_m = geometry["contact_flange_m"]
    calibration.name = "mujoco_vertical_open_jaws"
    # Rz(90) about optical forward keeps the image roll comparable to the
    # provided real approach frames while the tool's finger axis is vertical.
    mounting = np.asarray(camera.T_parent_camera, float).copy()
    mounting[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    camera.T_parent_camera = mounting.tolist()
    world.mj.mj_forward(world.model, world.data)
    f = world.model.body("arm_wrist_3_link").id
    g = world.model.body(camera.parent_body).id
    world_flange = transform(world.data.xmat[f].reshape(3, 3), world.data.xpos[f])
    world_gripper = transform(world.data.xmat[g].reshape(3, 3), world.data.xpos[g])
    flange_camera = np.linalg.inv(world_flange) @ world_gripper @ mounting
    contact = np.asarray(calibration.pivot_base_m)+calibration.closed_contact_vector_base_m
    failures = []
    observation = None
    # Front/side oblique views are more reachable than a distant pure side view.
    for front, side in ((.30, .16), (.40, .15), (.25, .10), (.45, .20)):
        position = contact+front*approach+side*base_machine[:3, 1]
        zcam = (contact-position)/np.linalg.norm(contact-position)
        xcam = np.cross(up, zcam)
        xcam /= np.linalg.norm(xcam)
        ycam = np.cross(zcam, xcam)
        camera_pose = transform(np.column_stack((xcam, ycam, zcam)), position)
        try:
            goal = camera_pose @ np.linalg.inv(flange_camera)
            for seed in (None, [.9, -1.2, 1.5, -.2, .9, -1.6],
                         [.6, -.8, -.8, -1., 1.5, 0.]):
                try:
                    observation = arm.solve_flange(goal, seed=seed).tolist()
                    break
                except RuntimeError:
                    pass
            if observation is not None:
                break
            raise RuntimeError("no converged observation IK solution")
        except RuntimeError as error:
            failures.append(str(error))
    if observation is None:
        raise RuntimeError("could not find an observation IK pose: "+str(failures))
    settings = LatchRunSettings(
        observation_joints=observation, contact_rotation_base=orient.tolist(),
        approach_direction_base=approach.tolist(), lower_finger=geometry["lower_finger"],
        finger_gap_mm=38., observation_mode="precontact_and_after",
    )
    # Check nominal upper-contact reachability, without teleporting the arm.
    contact_pose = transform(orient, contact-orient @ np.asarray(geometry["contact_flange_m"]))
    reachability = {}
    for name, pose in (("nominal_contact", contact_pose),):
        try:
            reachability[name] = dict(ik=True, joints=arm.solve_flange(pose, seed=observation).tolist())
        except RuntimeError as error:
            reachability[name] = dict(ik=False, reason=str(error))
    atomic_json(output / "calibration.json", asdict(calibration))
    atomic_json(output / "motion.json", asdict(settings))
    # A full-door view needs considerably more stand-off than a latch view.
    # Do not silently substitute the close-up IK pose if that view is unreachable.
    from .machine_alignment import MachineAlignmentSettings

    nominal_door = base_machine @ model.door_transform(0)
    center = (nominal_door @ np.r_[model.corners().mean(axis=0), 1])[:3]
    outward = nominal_door[:3, 0]
    distance = max(model.height*camera.fy/(camera.height*.8),
                   model.width*camera.fx/(camera.width*.8), .6)
    general_joints = None
    # A straight front view may look through the robot's shoulder. Search
    # oblique wide views too; the subsequent close latch view is perpendicular.
    corners = model.corners() @ nominal_door[:3, :3].T + nominal_door[:3, 3]
    samples = np.vstack((corners, (corners+np.roll(corners, 1, axis=0))/2, center))
    for side in (0., .5, -.5, .8, -.8):
        front = np.sqrt(max(distance**2-side**2, .5**2))
        position = center+front*outward+side*nominal_door[:3, 1]
        forward = (center-position)/np.linalg.norm(center-position)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        view = transform(np.column_stack((right, np.cross(forward, right), forward)), position)
        try:
            joints = arm.solve_flange(view @ np.linalg.inv(flange_camera), seed=observation)
            scratch = world.mj.MjData(world.model)
            scratch.qpos[:] = world.data.qpos
            scratch.qpos[world.qadr] = joints
            world.mj.mj_forward(world.model, scratch)
            world_view = arm.base_world() @ view
            eye = world_view[:3, 3]
            blocked = False
            for sample in samples:
                world_sample = (arm.base_world() @ np.r_[sample, 1])[:3]
                ray = world_sample-eye
                ray /= np.linalg.norm(ray)
                hit = np.array([-1], dtype=np.int32)
                world.mj.mj_ray(world.model, scratch, eye, ray,
                               np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8), 1, -1, hit)
                if hit[0] >= 0 and world.model.body(world.model.geom_bodyid[hit[0]]).name.startswith("arm_"):
                    blocked = True
                    break
            if blocked:
                continue
            general_joints = joints.tolist()
            break
        except RuntimeError:
            pass
    # The visible outside contour includes cabinet front_upper/front_lower,
    # rather than stopping at the narrower closed door panel. Read that CAD
    # reference explicitly; do not relax metric tolerances to accept a wrong size.
    import xml.etree.ElementTree as ET
    from .model import numbers

    root = ET.parse(world.scene).getroot()
    front_geoms = [root.find(f".//body[@name='cabinet']/geom[@name='{name}']")
                   for name in ("front_upper", "front_lower")]
    low = np.min([numbers(g, "pos")-numbers(g, "size") for g in front_geoms], axis=0)
    high = np.max([numbers(g, "pos")+numbers(g, "size") for g in front_geoms], axis=0)
    boundary = np.array([[high[0], low[1], high[2]], [high[0], high[1], high[2]],
                         [high[0], high[1], low[2]], [high[0], low[1], low[2]]])-model.hinge
    plane_offset = high[0]-(model.hinge[0]+model.face_x)
    alignment = MachineAlignmentSettings(nominal_door.tolist(),
        general_observation_joints=general_joints, reference_corners_door=boundary.tolist(),
        reference_plane_offset_m=float(plane_offset))
    atomic_json(output / "machine_alignment.json", asdict(alignment))
    reachability["general_machine_view"] = dict(ik=general_joints is not None,
        note="IK only; image detection, clearance and challenge placement coverage remain to be tested")
    atomic_json(output / "sensor.json", dict(camera=asdict(camera), noise=asdict(noise)))
    atomic_json(output / "tool_geometry.json", dict(
        geometry=geometry, nominal_contact_flange=contact_pose.tolist(), reachability=reachability,
        note="Nominal simulation CAD/IK setup. Not a collision-planning certificate or real force calibration.",
    ))
    return dict(directory=str(output), lower_finger=geometry["lower_finger"],
                vertical_alignment=geometry["vertical_alignment"], reachability=reachability)
