"""Nominal UR20 kinematics for the visual rehearsal, not a collision planner."""

import numpy as np

from .geometry import from_posture, rotation_error

DH = (
    (0.0, np.pi / 2, 0.2363),
    (-0.862, 0.0, 0.0),
    (-0.7287, 0.0, 0.0),
    (0.0, np.pi / 2, 0.201),
    (0.0, -np.pi / 2, 0.1593),
    (0.0, 0.0, 0.1543),
)


def chain(q):
    t, frames = np.eye(4), [np.eye(4)]
    for (a, alpha, d), angle in zip(DH, q):
        c, s, ca, sa = np.cos(angle), np.sin(angle), np.cos(alpha), np.sin(alpha)
        t = t @ np.array(
            [
                [c, -s * ca, s * sa, a * c],
                [s, c * ca, -c * sa, a * s],
                [0.0, sa, ca, d],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        frames.append(t.copy())
    return frames


def fk(q, tcp_offset):
    return chain(q)[-1] @ from_posture(tcp_offset)


def ik(target, seed, tcp_offset, iterations=180):
    import cv2

    q = np.asarray(seed, float).copy()
    for _ in range(iterations):
        current = fk(q, tcp_offset)
        error = np.r_[
            target[:3, 3] - current[:3, 3],
            cv2.Rodrigues(target[:3, :3] @ current[:3, :3].T)[0].ravel(),
        ]
        if np.linalg.norm(error[:3]) < 0.00015 and rotation_error(current, target) < 0.001:
            return q
        jacobian = np.zeros((6, 6))
        for i in range(6):
            shifted = q.copy()
            shifted[i] += 1e-4
            probe = fk(shifted, tcp_offset)
            jacobian[:3, i] = (probe[:3, 3] - current[:3, 3]) / 1e-4
            jacobian[3:, i] = cv2.Rodrigues(probe[:3, :3] @ current[:3, :3].T)[0].ravel() / 1e-4
        q += np.clip(
            jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.0002 * np.eye(6), error),
            -0.12,
            0.12,
        )
    return None


def interpolate_pose(a, b, fraction):
    import cv2

    result = np.eye(4)
    vector = cv2.Rodrigues(a[:3, :3].T @ b[:3, :3])[0]
    result[:3, :3] = a[:3, :3] @ cv2.Rodrigues(vector * fraction)[0]
    result[:3, 3] = (1 - fraction) * a[:3, 3] + fraction * b[:3, 3]
    return result
