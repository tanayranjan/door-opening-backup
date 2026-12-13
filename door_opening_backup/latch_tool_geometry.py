"""Simulation geometry checks for vertical jaws and a lower-finger contact patch.

Contact is derived from the compiled collision boxes, not an arbitrary TCP site.
This is simulation CAD calibration, never a measurement of the real gripper.
"""

import numpy as np

from .geometry import checked_transform, transform


def finger_geometry(world, rotation_base, gap_mm, push_direction_base):
    checked_transform(transform(rotation_base))
    if not 0 <= gap_mm <= 38:
        raise ValueError("invalid simulated finger gap")
    m, mj = world.model, world.mj
    scratch = mj.MjData(m)
    scratch.qpos[:] = world.data.qpos
    for side in ("left", "right"):
        scratch.joint(f"arm_2fg7_finger_{side}_joint").qpos[0] = gap_mm/2000
    mj.mj_forward(m, scratch)
    flange = m.body("arm_wrist_3_link").id
    base = m.body("arm_base").id
    world_flange = transform(scratch.xmat[flange].reshape(3, 3), scratch.xpos[flange])
    flange_world = np.linalg.inv(world_flange)
    gravity_base = scratch.xmat[base].reshape(3, 3).T @ m.opt.gravity
    up = -gravity_base/np.linalg.norm(gravity_base)
    centers, buffers = {}, {}
    for side in ("left", "right"):
        body = m.body(f"arm_2fg7_finger_{side}").id
        vs, ids = [], []
        for i in range(m.ngeom):
            if (m.geom_bodyid[i] != body or m.geom_type[i] != mj.mjtGeom.mjGEOM_BOX
                    or not (m.geom_contype[i] or m.geom_conaffinity[i])):
                continue
            size = m.geom_size[i]
            corners = np.array([[x, y, z] for x in (-size[0], size[0])
                                for y in (-size[1], size[1]) for z in (-size[2], size[2])])
            world_points = corners @ scratch.geom_xmat[i].reshape(3, 3).T + scratch.geom_xpos[i]
            local = world_points @ flange_world[:3, :3].T + flange_world[:3, 3]
            vs.extend(local)
            ids.extend([i]*len(local))
        if not vs:
            raise ValueError("no finger collision boxes available for contact calibration")
        vs = np.asarray(vs)
        buffers[side] = (vs, np.asarray(ids))
        # Body origins are staggered by the CAD mounting brackets. Use actual
        # fingertip geometry, rather than incorrectly testing that mounting line.
        centers[side] = vs[vs[:, 2] >= vs[:, 2].max()-.002].mean(axis=0)
    separation = rotation_base @ (centers["right"]-centers["left"])
    alignment = abs(float(separation @ up))/np.linalg.norm(separation)
    if alignment < np.cos(np.radians(5)):
        raise ValueError("fingers are not vertically stacked within 5 degrees")
    lower = min(centers, key=lambda side: float((rotation_base @ centers[side]) @ up))
    lower_id = m.body(f"arm_2fg7_finger_{lower}").id
    vertices, geom_ids = buffers[lower]
    # Pick the forward tip's leading surface in the actual pushing direction.
    forward = (vertices[:, 2] >= vertices[:, 2].max()-.002)
    direction = np.asarray(rotation_base).T @ np.asarray(push_direction_base, float)
    direction /= np.linalg.norm(direction)
    support = vertices @ direction
    chosen = forward & (support >= support[forward].max()-.0002)
    # Use one actual proxy's supported vertices; do not average across air gaps.
    selected_id = int(np.asarray(geom_ids)[chosen][0])
    same = chosen & (np.asarray(geom_ids) == selected_id)
    contact = vertices[same].mean(axis=0)
    return dict(lower_finger=lower, lower_body=m.body(lower_id).name,
                vertical_alignment=float(alignment), finger_gap_mm=float(gap_mm),
                contact_flange_m=contact.tolist(), collision_geom=m.geom(selected_id).name,
                lower_center_flange_m=centers[lower].tolist(),
                tip_separation_flange_m=(centers["right"]-centers["left"]).tolist(),
                note="Support patch on simulated collision proxy; not measured hardware geometry")


def verify_contact_patch(world, rotation_base, gap_mm, direction, contact, expected_lower):
    report = finger_geometry(world, rotation_base, gap_mm, direction)
    if report["lower_finger"] != expected_lower:
        raise ValueError("configured contact finger is not the lower finger")
    # A configured offset must match the generated simulated patch, not a centre TCP.
    if np.linalg.norm(np.asarray(report["contact_flange_m"])-contact) > .001:
        raise ValueError("finger offset does not match the lower-finger support patch at this jaw gap")
    return report
