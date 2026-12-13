"""Read geometry from the existing MJCF, without importing MuJoCo or changing the scene."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import rotation, transform

DEFAULT_SCENE = (
    Path(__file__).resolve().parents[2] / "disassembly-env/scenes/tomra_pfand_machine_v2.xml"
)


def numbers(element, name):
    return np.fromstring(element.attrib[name], sep=" ")


@dataclass
class MachineModel:
    hinge: np.ndarray
    hinge_axis: np.ndarray
    door_range: np.ndarray
    width: float
    height: float
    face_x: float
    latch_pivot: np.ndarray
    latch_axis: np.ndarray
    latch_range: np.ndarray
    latch_point: np.ndarray
    latch_face: np.ndarray
    edge_contact: np.ndarray

    @classmethod
    def from_mjcf(cls, path=DEFAULT_SCENE):
        root = ET.parse(path).getroot()
        if root.find("compiler").get("angle", "degree") != "degree":
            raise ValueError("expected degree-angle source scene")
        door = root.find(".//body[@name='door']")
        latch = door.find("body[@name='lock_handle']")
        hinge_joint = door.find("joint[@name='door_hinge']")
        lock_joint = latch.find("joint[@name='lock_turn']")
        panels = door.findall("geom")
        panels = [p for p in panels if p.get("name", "").startswith("door_panel_")]
        lower = np.min([numbers(p, "pos") - numbers(p, "size") for p in panels], axis=0)
        upper = np.max([numbers(p, "pos") + numbers(p, "size") for p in panels], axis=0)
        if not np.allclose(lower, [0, 0, 0], atol=1e-6):
            raise ValueError("unexpected door frame: review model extraction")
        bezel = door.find("geom[@name='bezel_right']")
        grip = latch.find("geom[@name='handle_grip']")
        center, half = numbers(grip, "pos"), numbers(grip, "size")
        # Existing latch's side face: x-z rectangle, outward toward +y.
        face = np.array(
            [
                [center[0] + sx * half[0], center[1] + half[1], center[2] + sz * half[2]]
                for sx, sz in [(-1, 1), (1, 1), (1, -1), (-1, -1)]
            ]
        )
        return cls(
            numbers(door, "pos"),
            numbers(hinge_joint, "axis"),
            np.radians(numbers(hinge_joint, "range")),
            float(upper[1]),
            float(upper[2]),
            float(upper[0]),
            numbers(latch, "pos"),
            numbers(lock_joint, "axis"),
            np.radians(numbers(lock_joint, "range")),
            np.array([half[0], 0.022, 0.035]),
            face,
            # Push on the INNER face of the right bezel; the exterior face cannot push open.
            np.array(
                [
                    numbers(bezel, "pos")[0] - numbers(bezel, "size")[0],
                    numbers(bezel, "pos")[1],
                    0.95,
                ]
            ),
        )

    def door_transform(self, angle):
        return transform(rotation(self.hinge_axis, angle), self.hinge)

    def corners(self, face_x=None):
        """TL, TR, BR, BL as viewed from the front (+machine x), upright camera."""
        x = self.face_x if face_x is None else face_x
        return np.array(
            [[x, 0, self.height], [x, self.width, self.height], [x, self.width, 0], [x, 0, 0]]
        )

    def latch_transform(self, angle):
        return transform(rotation(self.latch_axis, angle), self.latch_pivot)

    def free_edge_gap(self, angle):
        """Outward displacement of the door's free edge, not a full collision certificate."""
        return self.width * np.sin(abs(angle))

    def angle_from_door(self, machine_in_base, door_in_base, tolerance=0.015):
        relative = np.linalg.inv(machine_in_base) @ door_in_base
        if np.linalg.norm(relative[:3, 3] - self.hinge) > tolerance:
            raise ValueError("door pose is inconsistent with the fixed hinge")
        r = relative[:3, :3]
        angle = float(np.arctan2(r[1, 0], r[0, 0]))
        if (
            np.linalg.norm(r - rotation(self.hinge_axis, angle)) > 0.04
            or not self.door_range[0] - 0.02 <= angle <= self.door_range[1] + 0.02
        ):
            raise ValueError("door rotation does not follow the expected hinge")
        return min(0.0, angle)
