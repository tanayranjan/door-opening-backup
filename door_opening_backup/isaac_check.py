"""End-to-end RTX orientation, metric depth and state-sync check (requires worker).

This temporarily replaces the worker's scene with a small calibration target.
Run with the MuJoCo Python, after starting isaac_worker in another terminal.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .isaac_bridge import IsaacRGBD
from .rgbd_sensor import CameraConfig, NoiseConfig


def main():
    import mujoco

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaac-url", default="http://127.0.0.1:8766")
    parser.add_argument(
        "--sensor-settings", type=Path, help="use the worker's existing camera settings"
    )
    parser.add_argument("--output", type=Path, default=Path("output/isaac-check"))
    args = parser.parse_args()
    # Keep the normal worker's default optical settings but place the fixture
    # parent so this check's optical frame is world identity.
    if args.sensor_settings:
        from .rgbd_sensor import load_config

        camera, _ = load_config(args.sensor_settings)
    else:
        camera = CameraConfig()
    inverse = np.linalg.inv(np.asarray(camera.T_parent_camera))
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, inverse[:3, :3].reshape(9))
    pos_text = " ".join(map(str, inverse[:3, 3]))
    quat_text = " ".join(map(str, quat))
    xml = f"""<mujoco><option gravity="0 0 0"/>
      <worldbody>
        <body name="arm_base"><body name="arm_wrist_3_link">
          <body name="{camera.parent_body}" pos="{pos_text}" quat="{quat_text}">
            <site name="arm_2fg7_tcp"/>
          </body>
        </body></body>
        <geom name="background" type="box" pos="0 0 2.5" size="2 2 .02" rgba=".2 .2 .2 1"/>
        <body name="red" pos="-.3 -.16 1.2">
          <joint name="shift" type="slide" axis="1 0 0" range="-.5 .5"/>
          <geom name="red_marker" type="sphere" size=".06" rgba=".9 .005 .005 1"/>
        </body>
        <body name="green" pos=".3 .16 1.8">
          <geom name="green_marker" type="sphere" size=".08" rgba=".005 .9 .005 1"/>
        </body>
      </worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    world = SimpleNamespace(mj=mujoco, model=model, data=data, qadr=np.array([], dtype=int))
    source = IsaacRGBD(args.isaac_url, camera=camera, noise=NoiseConfig(enabled=False))
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    for frame_index, shift in enumerate((0., .15)):
        data.joint("shift").qpos[0] = shift
        data.time = frame_index * .1
        frame = source.capture(world)
        np.savez_compressed(
            args.output / f"frame_{frame_index}.npz", color=frame["color"], depth=frame["depth"],
            meta=json.dumps({k: v for k, v in frame.items() if k not in ("color", "depth")}),
        )
        rgb = frame["color"].astype(float)
        for name, channel in (("red", 0), ("green", 1)):
            others = np.delete(rgb, channel, axis=2).max(axis=2)
            mask = (rgb[..., channel] > 1.5 * others + 10)
            v, u = np.nonzero(mask)
            if len(u) < 10:
                raise RuntimeError(f"{name} target missing from RTX image")
            position = data.body(name).xpos.copy()
            expected_uv = np.array([
                camera.fx * position[0] / position[2] + camera.cx,
                camera.fy * position[1] / position[2] + camera.cy,
            ])
            measured_uv = np.array([u.mean(), v.mean()])
            error = float(np.linalg.norm(expected_uv - measured_uv))
            if error > 3:
                raise RuntimeError(f"{name} projection error {error:.2f}px; check axes/intrinsics")
            pu, pv = np.rint(expected_uv).astype(int)
            z = float(frame["depth"][pv, pu]) * frame["depth_scale"]
            radius = .06 if name == "red" else .08
            # At the projected sphere centre, off-axis rays hit slightly behind
            # the frontmost Z. This bound allows that geometry and quantization.
            if not position[2] - radius - .01 <= z <= position[2] - radius + .025:
                raise RuntimeError(f"{name} optical-Z depth mismatch: {z:.4f}m")
            reports.append(dict(frame=frame_index, target=name, error_px=error, depth_m=z))
    report = args.output / "report.json"
    report.write_text(json.dumps(reports, indent=2) + "\n")
    print("PASS: optical axes, intrinsics, metric optical-Z depth and changed-state synchronization")
    print(report)


if __name__ == "__main__":
    main()
