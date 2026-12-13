"""Simulation target corrections and incremental base-frame operator jogs."""

import re

import numpy as np

from .geometry import checked_transform, rotation, transform


def parse_offset(command):
    tokens = command.strip().lower().replace(",", " ").split()
    if tokens and tokens[0] == "offset":
        tokens.pop(0)
    axes = ("x", "y", "z", "rx", "ry", "rz")
    try:
        if tokens and all("=" in t for t in tokens):
            pairs = [re.fullmatch(r"(x|y|z|rx|ry|rz)=([^=]+)", t) for t in tokens]
            if any(p is None for p in pairs):
                raise ValueError()
            names = [p[1] for p in pairs]
            if len(set(names)) != len(names):
                raise ValueError()
            values = dict((p[1], float(p[2])) for p in pairs)
            result = [values.get(axis, 0.) for axis in axes]
        else:
            if len(tokens) != 6:
                raise ValueError()
            result = [float(t) for t in tokens]
        if not np.isfinite(result).all():
            raise ValueError()
        return result
    except ValueError as error:
        raise ValueError("Use: x y z rx ry rz (mm, degrees), or x=5 z=-2 rz=1; all values must be finite") from error


class ManualOffsetBackend:
    """Correct absolute targets; expose an uncorrected pose for relative retreats.

    p_commanded = p_planned + translation; R_commanded = rotation @ R_planned.
    Camera observations remain actual measured poses. Robot/tool calibration is
    never rewritten by these operator corrections.
    """

    def __init__(self, backend, profile=None):
        self.backend = backend
        self.translation = np.zeros(3)
        self.rotation = np.eye(3)
        self.history = []
        if profile is not None:
            if profile.get("convention") != "base_translation_and_left_tool_rotation":
                raise ValueError("unsupported manual offset convention")
            if (np.asarray(profile["rotation_base"]).shape != (3, 3)
                    or np.asarray(profile["translation_mm"]).shape != (3,)):
                raise ValueError("invalid manual offset rotation/translation shape")
            pose = checked_transform(transform(profile["rotation_base"],
                                                np.asarray(profile["translation_mm"], float)/1000))
            self.translation, self.rotation = pose[:3, 3].copy(), pose[:3, :3].copy()

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def profile(self):
        return dict(convention="base_translation_and_left_tool_rotation",
                    translation_mm=(self.translation*1000).tolist(),
                    rotation_base=self.rotation.tolist(), history=list(self.history),
                    units="XYZ millimetres; incremental fixed-base XYZ rotations in degrees (Rz Ry Rx)",
                    pivot="Rotations change tool orientation about the flange origin",
                    scope="Simulation motion targets; not hand-eye or latch geometry calibration")

    def corrected(self, pose):
        result = checked_transform(pose).copy()
        result[:3, 3] += self.translation
        result[:3, :3] = self.rotation @ result[:3, :3]
        return result

    def flange_pose(self):
        result = self.backend.flange_pose().copy()
        result[:3, 3] -= self.translation
        result[:3, :3] = self.rotation.T @ result[:3, :3]
        return result

    def move_flange(self, pose, **options):
        return self.backend.move_flange(self.corrected(pose), **options)

    def move_observation_flange(self, pose):
        return self.backend.move_observation_flange(self.corrected(pose))

    def move_joints(self, joints):
        if np.allclose(self.translation, 0, atol=1e-12) and np.allclose(self.rotation, np.eye(3), atol=1e-12):
            return self.backend.move_joints(joints)
        pose = self.backend.flange_pose_for_joints(joints)
        return self.move_observation_flange(pose)

    def apply_manual_offset(self, values, *, allow_latch_contact=False):
        values = np.asarray(values, float)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("manual offset requires six finite values")
        turn = (rotation([0, 0, 1], np.radians(values[5]))
                @ rotation([0, 1, 0], np.radians(values[4]))
                @ rotation([1, 0, 0], np.radians(values[3])))
        before = self.backend.flange_pose().copy()
        goal = before.copy()
        goal[:3, 3] += values[:3]/1000
        goal[:3, :3] = turn @ goal[:3, :3]
        # Reject malformed/unreachable targets before moving. A dynamics/contact
        # error during execution propagates and stops the entire controller.
        self.backend.validate_manual_offset_pose(goal, allow_latch_contact=allow_latch_contact)
        self.backend.move_manual_flange(goal, allow_latch_contact=allow_latch_contact)
        # Account for the measured, reached pose, including servo tolerance.
        after = self.backend.flange_pose().copy()
        self.translation += after[:3, 3]-before[:3, 3]
        self.rotation = after[:3, :3] @ before[:3, :3].T @ self.rotation
        entry = dict(increment_mm_deg=values.tolist(), before_flange=before.tolist(),
                     requested_flange=goal.tolist(), reached_flange=after.tolist(),
                     allow_latch_contact=allow_latch_contact)
        self.history.append(entry)
        return dict(adjustment=entry, manual_offsets=self.profile())
