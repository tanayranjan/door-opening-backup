"""MuJoCo-only arm servo. Does not expose a hardware execution interface."""

import numpy as np

from .geometry import checked_transform, rotation_error, transform
from .kinematics import interpolate_pose


class SimArm:
    def __init__(self, world, *, joint_speed=.15, contact_force_limit_n=15.):
        self.world = world
        self.joint_speed, self.force_limit = joint_speed, contact_force_limit_n
        m = world.model
        self.actuators = [next(i for i in range(m.nu)
                               if m.actuator_trnid[i, 0] == joint) for joint in world.arm]
        self.dofs = m.jnt_dofadr[world.arm]
        self.flange = m.body("arm_wrist_3_link").id
        self.base = m.body("arm_base").id
        self.robot_bodies = {i for i in range(m.nbody) if m.body(i).name.startswith("arm_")}
        self.vertical_guard = None
        self.vertical_guard_active = False
        self.intended_latch_finger = None

    def base_world(self):
        w = self.world
        return transform(w.data.xmat[self.base].reshape(3, 3), w.data.xpos[self.base])

    def flange_pose(self):
        w = self.world
        w.mj.mj_forward(w.model, w.data)
        return np.linalg.inv(self.base_world()) @ transform(
            w.data.xmat[self.flange].reshape(3, 3), w.data.xpos[self.flange]
        )

    def stop(self):
        self.world.data.ctrl[self.actuators] = self.world.data.qpos[self.world.qadr]

    def flange_pose_for_joints(self, joints):
        w = self.world
        joints = np.asarray(joints, float)
        limits = w.model.jnt_range[w.arm]
        if (joints.shape != (6,) or not np.isfinite(joints).all()
                or np.any(joints < limits[:, 0]) or np.any(joints > limits[:, 1])):
            raise ValueError("invalid arm joint target")
        scratch = w.mj.MjData(w.model)
        scratch.qpos[:] = w.data.qpos
        scratch.qpos[w.qadr] = joints
        w.mj.mj_forward(w.model, scratch)
        return np.linalg.inv(self.base_world()) @ transform(
            scratch.xmat[self.flange].reshape(3, 3), scratch.xpos[self.flange])

    def validate_vertical_orientation(self, rotation_base):
        if self.vertical_guard is None:
            return
        w = self.world
        separation, expected_lower = self.vertical_guard
        base_rot = w.data.xmat[self.base].reshape(3, 3)
        up = -(base_rot.T @ w.model.opt.gravity)
        up /= np.linalg.norm(up)
        current = rotation_base @ np.asarray(separation)
        signed = float(current @ up)/np.linalg.norm(current)
        if (abs(signed) < np.cos(np.radians(5))
                or (expected_lower == "right" and signed >= 0)
                or (expected_lower == "left" and signed <= 0)):
            raise RuntimeError("actual finger orientation lost vertical/lower-finger alignment")

    def _health(self, allow_latch_contact):
        w, force = self.world, 0.
        if not np.isfinite(w.data.qpos).all() or w.data.warning.number.any():
            raise RuntimeError("MuJoCo dynamics warning/nonfinite state")
        if self.vertical_guard_active and self.vertical_guard is not None:
            base_rot = w.data.xmat[self.base].reshape(3, 3)
            flange_rot = w.data.xmat[self.flange].reshape(3, 3)
            self.validate_vertical_orientation(base_rot.T @ flange_rot)
        for contact_id, contact in enumerate(w.data.contact):
            a, b = [int(w.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
            ar, br = a in self.robot_bodies, b in self.robot_bodies
            if not (ar or br):
                continue
            other = w.model.body(b if ar else a).name
            permitted = (ar != br and allow_latch_contact and other == "lock_handle")
            if permitted and self.intended_latch_finger is not None:
                robot_body = a if ar else b
                latch_body = b if ar else a
                # This is simulated contact monitoring, not a visual pose used
                # by the controller. Reject contact by the upper jaw/housing
                # or with the latch's lower/cam region.
                local_contact = (w.data.xmat[latch_body].reshape(3, 3).T
                                 @ (contact.pos-w.data.xpos[latch_body]))
                permitted = (w.model.body(robot_body).name == self.intended_latch_finger
                             and local_contact[2] >= .015)
            wrench = np.zeros(6)
            w.mj.mj_contactForce(w.model, w.data, contact_id, wrench)
            magnitude = float(np.linalg.norm(wrench[:3]))
            if not permitted and (contact.dist < -.0005 or magnitude > 1.):
                raise RuntimeError(f"unplanned simulated arm contact: {other}")
            if permitted:
                force += magnitude
        if force > self.force_limit:
            raise RuntimeError(f"simulated latch force limit exceeded: {force:.2f}N")

    def move_joints(self, target, *, allow_latch_contact=False):
        w = self.world
        target = np.asarray(target, float)
        limits = w.model.jnt_range[w.arm]
        if (target.shape != (6,) or not np.isfinite(target).all()
                or np.any(target < limits[:, 0]) or np.any(target > limits[:, 1])):
            raise ValueError("invalid arm joint target")
        start = w.data.qpos[w.qadr].copy()
        count = max(1, int(np.ceil(np.max(np.abs(target-start)) / (self.joint_speed*.01))))
        try:
            for fraction in np.linspace(0, 1, count+1)[1:]:
                w.data.ctrl[self.actuators] = start + fraction * (target-start)
                w.step(.01)
                self._health(allow_latch_contact)
            for _ in range(100):
                if np.max(np.abs(w.data.qpos[w.qadr]-target)) < .005:
                    return
                w.step(.01)
                self._health(allow_latch_contact)
            raise RuntimeError("simulated arm did not reach its target")
        except BaseException:
            self.stop()
            raise

    def solve_flange(self, target, seed=None, *, position_tolerance_m=.0005, rotation_tolerance_rad=.01):
        """Use the compiled model's Jacobian, not approximate DH kinematics."""
        w, m = self.world, self.world.model
        target_world = self.base_world() @ checked_transform(target)
        scratch = w.mj.MjData(m)
        scratch.qpos[:] = w.data.qpos
        if seed is not None:
            scratch.qpos[w.qadr] = np.asarray(seed, float)
        limits = m.jnt_range[w.arm]
        for _ in range(300):
            w.mj.mj_forward(m, scratch)
            current = transform(scratch.xmat[self.flange].reshape(3, 3), scratch.xpos[self.flange])
            if (np.linalg.norm(current[:3, 3]-target_world[:3, 3]) < position_tolerance_m
                    and rotation_error(current, target_world) < rotation_tolerance_rad):
                return scratch.qpos[w.qadr].copy()
            import cv2

            error = np.r_[target_world[:3, 3]-current[:3, 3],
                          .2*cv2.Rodrigues(target_world[:3, :3] @ current[:3, :3].T)[0].ravel()]
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            w.mj.mj_jacBody(m, scratch, jp, jr, self.flange)
            jac = np.vstack((jp[:, self.dofs], .2*jr[:, self.dofs]))
            update = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5*np.eye(6), error)
            scratch.qpos[w.qadr] = np.clip(
                scratch.qpos[w.qadr] + np.clip(update, -.07, .07), limits[:, 0], limits[:, 1],
            )
        raise RuntimeError("no converged IK solution for simulated flange target")

    def move_manual_flange(self, target, *, allow_latch_contact=False):
        """Settle small operator jogs more finely than ordinary stage movements."""
        w = self.world
        joints = self.solve_flange(target, position_tolerance_m=.0001, rotation_tolerance_rad=.001)
        previous = self.vertical_guard_active
        self.vertical_guard_active = allow_latch_contact and self.vertical_guard is not None
        limits = w.model.jnt_range[w.arm]
        try:
            if allow_latch_contact:
                self.move_flange(target, allow_latch_contact=True)
            else:
                self.move_joints(joints)
            # Bounded integral correction compensates residual servo loading.
            # No simulator state is overwritten; all steps retain contact checks.
            for _ in range(300):
                command = w.data.ctrl[self.actuators]+.15*(joints-w.data.qpos[w.qadr])
                command = np.clip(command, joints-.015, joints+.015)
                w.data.ctrl[self.actuators] = np.clip(command, limits[:, 0], limits[:, 1])
                w.step(.01)
                self._health(allow_latch_contact)
                actual = self.flange_pose()
                if (np.linalg.norm(actual[:3, 3]-target[:3, 3]) < .0004
                        and rotation_error(actual, target) < .002
                        and np.max(np.abs(w.data.qvel[self.dofs])) < .005):
                    return
            raise RuntimeError("manual offset did not settle within 0.4 mm / 0.12 degree tolerance")
        except BaseException:
            self.stop()
            raise
        finally:
            self.vertical_guard_active = previous

    def move_flange(self, target, *, allow_latch_contact=False):
        initial = self.flange_pose()
        steps = max(1, int(np.ceil(max(
            np.linalg.norm(target[:3, 3]-initial[:3, 3])/.002,
            rotation_error(initial, target)/.02,
        ))))
        previous = self.vertical_guard_active
        self.vertical_guard_active = self.vertical_guard is not None
        try:
            for fraction in np.linspace(0, 1, steps+1)[1:]:
                pose = interpolate_pose(initial, target, fraction)
                self.move_joints(self.solve_flange(pose), allow_latch_contact=allow_latch_contact)
        finally:
            self.vertical_guard_active = previous

    def close_gripper(self):
        self.set_gripper_gap(0.)

    def set_gripper_gap(self, gap_mm):
        if not np.isfinite(gap_mm) or not 0 <= gap_mm <= 38:
            raise ValueError("v2 simulated physical jaw gap must be in 0..38 mm")
        # V2's legacy actuator command is not the physical gap itself.
        self.world.data.ctrl[self.world.model.actuator("arm_2fg7_fingers").id] = .035+gap_mm/1000
        for _ in range(100):
            self.world.step(.01)
            self._health(False)
        measured = sum(float(self.world.data.joint(f"arm_2fg7_finger_{side}_joint").qpos[0])
                       for side in ("left", "right"))*1000
        if abs(measured-gap_mm) > .5:
            self.stop()
            raise RuntimeError("simulated gripper did not reach the calibrated jaw gap")
