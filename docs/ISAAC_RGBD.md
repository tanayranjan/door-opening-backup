# MuJoCo physics with Isaac RTX RGB-D

MuJoCo owns every dynamic state, including the nut/PCB release logic. Isaac
owns rendering only. The client exports the **compiled** MuJoCo visual geoms
and mesh buffers once, then sends every visible geom's current world transform
and the camera transform with each capture. This includes mesh compiler frame
corrections, moving fingers, the door, nut, and detached/free objects. No PhysX
rigid bodies or articulations are created in Isaac.

## Runtime and commands

Use two separate Python environments. `.venv-physics` already has MuJoCo.
The worker needs an actual **Isaac Sim** installation with SimulationApp,
Replicator and `isaacsim.sensors.camera` (the Camera API documented for Isaac
Sim 5.1 and retained as a deprecated API in 6.x). An Isaac Lab source checkout
alone is insufficient. Neither the worker nor the capture command installs or
launches another process automatically.

If Isaac Sim is not installed, the supplied setup script creates a separate
`.venv-isaac` here using Python 3.12 from the sibling Isaac Lab environment
(or a Python path you supply). It follows NVIDIA's
[Isaac Sim 6.2 pip installation recipe](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_python.html).
This is a large dependency download; the script has not been run as part of
the CPU/USD checks. It does not modify the Isaac Lab environment.

```bash
bash scripts/setup_isaac_rgbd.sh
.venv-isaac/bin/python -m door_opening_backup.isaac_worker \
  --materials config.materials.example.json
```

Review the NVIDIA EULA if prompted on first launch. The script does not
automatically accept it. After setup, use `.venv-isaac/bin/python` for the worker
and `.venv-physics/bin/python` for the client and calibration check.

From `door-opening-backup`, start the worker in terminal 1, using your Isaac
Sim installation's launcher. Replace the placeholder with its actual path:

```bash
/path/to/isaac-sim/python.sh -m door_opening_backup.isaac_worker \
  --materials config.materials.example.json
```

For a pip-installed Isaac Sim environment, use that environment's `python`
in place of `/path/to/isaac-sim/python.sh`. Keep the working directory here so
the package is importable. Do not use the Python 3.10 MuJoCo environment for
the Isaac worker. The worker starts **headless**, binds only to 127.0.0.1:8766,
and stays alive until Ctrl+C. `--gui` explicitly enables its UI.

In terminal 2, capture the current closed-door/home state:

```bash
.venv-physics/bin/python -m door_opening_backup.physics \
  --renderer isaac --sensor-settings config.rgbd.example.json \
  --output output/isaac-frame.npz
```

Open-door capture and a short sequence:

```bash
.venv-physics/bin/python -m door_opening_backup.physics \
  --renderer isaac --open --sensor-settings config.rgbd.example.json \
  --frames 10 --step-seconds 0.1 --output output/isaac-open.npz
```

This writes `isaac-open_000000.npz` etc. Physics advances by the requested
interval *between* captures; it is frozen during rendering. These commands do
not run an autonomous motion controller. Add `--clean` to disable synthetic
noise; sensor range masking and depth quantization still apply. The original
MuJoCo RGB-D path remains selectable with `--renderer mujoco`.

Before trusting images, run the end-to-end calibration fixture:

```bash
.venv-physics/bin/python -m door_opening_backup.isaac_check
```

This temporarily replaces the worker scene with two coloured sphere targets,
checks pixel projections, optical-Z depth in metres, and a translated target
on the second capture. It writes NPZ frames and a report to `output/isaac-check`.
The next normal capture uploads the machine again. Run this with the worker's
default camera configuration, or pass its `--sensor-settings` file; restart
the worker to change calibration/resolution. One worker serves one client;
uploading another scene invalidates the previous client's scene token.

## Autonomous-code integration

```python
from door_opening_backup.isaac_bridge import IsaacRGBD
from door_opening_backup.physics import PhysicsWorld
from door_opening_backup.rgbd_sensor import load_config

camera, noise = load_config("config.rgbd.example.json")
source = IsaacRGBD(camera=camera, noise=noise)
world = PhysicsWorld(rgbd_source=source)
try:
    # Your controller sets MuJoCo arm/gripper actuator targets and calls step().
    # Keep stepping and capturing on the same thread, or use one shared lock.
    world.step(0.02)
    frame = world.rgbd()
    color = frame["color"]       # H x W x 3 uint8, RGB
    depth = frame["depth"]       # H x W uint16, zero = missing
    depth_m = depth * frame["depth_scale"]
finally:
    world.close()                # Does not terminate the external Isaac worker.
```

This is an RGB-D provider, not a new robot motion backend. The existing
`DoorOpeningTask` still needs its simulation motion/review backend wired to
real MuJoCo motion; the synthetic `demo` does not become physical merely by
starting this worker. The state machine can consume these images through its
existing perception estimators, but its assumed contacts/trajectories have not
been validated against the new fingers.

Frames include joints, TCP/flange posture, calibrated intrinsics, wrist
extrinsics, a wall-clock capture timestamp, a simulation timestamp and a frame
ID. The client snapshots these together before the render request. The worker
applies all transforms, renders settling subframes, and returns both annotators
from the final frozen state. The client rejects incorrect scene/frame IDs or
simulation timestamps and never silently falls back to MuJoCo rendering.
The renderer receives simulator truth; the perception-facing frame does not
expose door/PCB/nut poses or angles.

## Gripper mount and calibration

`camera.parent_body` defaults to `arm_2fg7_base`. `T_parent_camera` maps the
camera's **optical** coordinates into that body: +X right, +Y down, +Z forward.
Its default rotation makes optical +Z follow gripper +Z, pointing toward the
fingers; the example offsets of (-7, +8, +10) cm are **unmeasured assumptions**.
Set the actual mount translation and roll, and use your measured colour-camera
intrinsics at the intended resolution. Defaults of 640x480 and fx=fy=460 px
are illustrative, not a D455 factory profile.

The worker converts optical axes to USD's right/up/backward camera axes. The
returned frame's `camera_mount="wrist"` uses the project's **flange-based**
extrinsics convention, even though its mount is defined relative to the
gripper. The composed camera pose is recomputed from MuJoCo every capture.

The image pair is rectified and colour-aligned. Depth uses Isaac's
`distance_to_image_plane` annotator (optical Z, not Euclidean ray length).
To model a non-rectified stream or the D455's separate RGB and IR optics would
require additional cameras, distortion and explicit depth registration.

## Noise and appearance

`config.rgbd.example.json` controls independent, reproducible per-frame noise:

- Stereo-disparity noise, converted back to depth using the 95 mm baseline.
  This produces increasing depth error with distance.
- Sensor range rejection, uniform dropout, and dropout around depth edges.
- Depth quantization, RGB read/shot noise, and exposure gain.
- Optional wall-clock delivery latency. Rendering time is already additional
  latency; timestamps remain attached to the original snapshot.

`noise.enabled=false` disables perturbations, not clipping/quantization. Noise
parameters are prototype assumptions: tune against recorded real frames.
This is **not** a reproduction of RealSense firmware, IR projector physics,
stereo correspondence, material-dependent depth failures or temporal filtering.

Source meshes, primitives, colours and opacity are transferred. Source MuJoCo
textures/UVs are not transferred. USD Preview Surface materials use approximate
roughness/metallic values; `config.materials.example.json` overrides them by
MuJoCo material name. The worker uses a dome and a directional key light;
`--light-intensity` adjusts them. Photorealistic surfaces still require good
materials/textures and lighting matched to the cell. The current CAD's dark
door, missing fine texture and geometric approximations remain limitations.

## Validation status

CPU tests cover noise, compiled asset export, wrist transforms, free-body
updates, frame metadata and stale-response rejection. The optional real-USD
test builds the exported meshes/materials and verifies matrix conventions
without an RTX renderer:

```bash
DOOR_BACKUP_USD_PYTHON=/path/to/python-with-pxr \
  MUJOCO_GL=egl PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  .venv-physics/bin/python -m pytest -q
```

RTX startup and actual image correctness must be checked with `isaac_check`
in an installed Isaac Sim runtime. A passing protocol/CPU/USD test is not a
passing RTX image test.

References: [NVIDIA calibrated camera API](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_camera.html),
[Camera API](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/py/source/extensions/isaacsim.sensors.camera/docs/index.html).
