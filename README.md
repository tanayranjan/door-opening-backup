# Supervised model-based backup: release latch and open door

For the current **latch-only simulation rehearsal** with vertical fingers,
lower-finger contact, RGB/depth previews and terminal ENTER gates, see
[LATCH_SIMULATION_REHEARSAL.md](docs/LATCH_SIMULATION_REHEARSAL.md).

For **general machine view → image-based alignment → perpendicular latch view**
before the push, see [MACHINE_ALIGNMENT.md](docs/MACHINE_ALIGNMENT.md).

At simulation ENTER prompts, you can now jog the tool with millimetre/degree
offsets, inspect fresh images and repeat before continuing:
[manual offset controls](docs/MANUAL_LATCH_OFFSETS.md).

## Shared latch perception and physical simulation runner

The annotation preview, dataset evaluator and new `autonomous_latch` MuJoCo
runner all use `LatchPerception.observe()`. Detector/model selection is shared;
camera, contact and bias calibration are separate per-environment JSON profiles.
See [setup, current limitations and runner commands](docs/SHARED_LATCH_PIPELINE.md).
The runner is implemented but a successful physical latch release has not yet
been validated. The older `demo` below remains a separate synthetic CAD rehearsal.

## Review real latch demonstrations

Browse RGB/depth, mark latch/contact points and touch/push/release/door-opening
events, export a separate labelled dataset, and evaluate a shared image detector
on a held-out episode:

```bash
.venv-physics/bin/python -m door_opening_backup.annotate_latch serve \
  ../team-blue/data/dec9/latch_door_opening_1796819615843304360 \
  --output output/latch-review
```

Open `http://127.0.0.1:8770`. The tool does not launch a browser or connect to a
robot. Original recordings stay read-only. See the
[annotation and evaluation guide](docs/LATCH_ANNOTATION.md).

## Review unscrewing demonstrations

Mark clear nut views and the start/stop of attached anticlockwise turns.
No drawing or manual cycle numbers are needed:

```bash
.venv-physics/bin/python -m door_opening_backup.annotate_unscrewing serve \
  ../team-blue/data/11Dec/screw_opening_1797003257572153249
```

Open `http://127.0.0.1:8773`. Labels autosave separately from the recording.
See the [unscrewing annotation guide](docs/UNSCREWING_ANNOTATION.md).

## Isaac-rendered gripper RGB-D

The render-only Isaac bridge mirrors compiled MuJoCo geometry and current poses
into Isaac, then captures RGB and colour-aligned optical-Z depth from a rigid
gripper camera. It supports configurable mounting/intrinsics, reproducible
RGB/disparity noise, range masking and depth dropout. See
[setup, capture commands, calibration and validation](docs/ISAAC_RGBD.md).

An actual Isaac Sim runtime is required in addition to the Isaac Lab source
checkout. The worker is launched separately by you; the autonomous-code
integration uses `PhysicsWorld(rgbd_source=IsaacRGBD(...))`.

## Physics backend development status

`demo` remains the synthetic task harness. The new `physics` module loads the
current measured v2 MuJoCo workcell directly from the sibling `disassembly-env`
checkout, including its bench, room, replacement gripper fingers, floor stop,
PCB assembly, harness, socket and tool holder. Scene-relative model/mesh paths
remain in that checkout, so regenerated v2 assets are picked up on the next run
without copying them into this project.

From this directory, open the full simulation world:

```bash
.venv-physics/bin/python -m door_opening_backup.physics --viewer
.venv-physics/bin/python -m door_opening_backup.physics --viewer --open --view inside --hide-walls
.venv-physics/bin/python -m door_opening_backup.physics --viewer --view top
.venv-physics/bin/python -m door_opening_backup.physics --viewer --view gripper
```

The viewer starts paused for inspection. **O** loads the source open-door pose,
**C** loads the closed pose, and **R** toggles walls/radiator visibility without
changing collisions. Left-drag orbits, right-drag pans, and the wheel zooms.
Close the window to exit. It does not run the door-opening controller.

The source `pcb_release.py` and `wrench_interaction.py` are loaded alongside
the scene. Every physics substep updates the nut-release, 45-degree tilt and
vertical-lift gates. **Space** toggles physics. **U** unscrews the nut, **P**
tilts the PCB to 45 degrees, and **L** lifts it until it detaches; each stage
pauses automatically. Tilting remains locked until the nut is released, and
lifting remains locked until the tilt threshold is reached. **O/C** reset the
release mechanism and socket state as well as the pose.

U/P/L use the source viewer's direct inspection forces, not robot manipulation.
Add `--wrench-physics` to make U require an aligned, seated socket with a captured
grasp instead: **G** requests grasp/release near the tool's knurled band, and
**E** toggles seating assistance. This uses the source socket-contact behavior;
it does not plan tool pickup or transport from the holder to the nut.

The backend preserves the source scene's recorded arm home, gripper opening,
free-part poses and equality constraints. Only the door/latch drive actuators
are removed, leaving those joints passive. The default layout matches the
source exactly; `--randomize-machine --seed 7` optionally shifts only the
machine by up to 4 cm in XY, leaving the bench, room, floor stop and loose
tools fixed. `--scene PATH` overrides the physics scene.

Capture RGB-D from the rigid wrist camera without opening a window:

```bash
MUJOCO_GL=egl .venv-physics/bin/python -m door_opening_backup.physics \
  --seed 7 --output output/physics-frame.npz
```

MuJoCo is installed in the isolated `.venv-physics` environment for development.
This command captures observations only. It does not execute latch pushing or
door opening. Wrist mounting values are initial simulation settings, not measured
hardware calibration. The current controller's CAD-based latch prior has NOT yet
been replaced with independently measured visual contact geometry. Do not treat the synthetic task's success as
validation of this physics backend or of perception-only manipulation.

This separate project implements the two requested stages using the existing
machine geometry, with **marker-free and optional marker-based localization**.
It reads dimensions,
joint limits, hinge and latch frames directly from
[`disassembly-env/scenes/tomra_pfand_machine_v2.xml`](../disassembly-env/scenes/tomra_pfand_machine_v2.xml).
It does not change `disassembly-env`, the Arduino firmware, or `team-blue`.
The world includes unscrewing and PCB-release behavior for inspection; the
door-opening task controller does not automate those operations.

**Current status:** runnable RGB-D perception, geometric contact trajectories,
feedback state machine, synthetic integration demo, recorded-frame analysis,
and read-only hardware observation. Physical actions require an ENTER confirmation
with a looping local 3D preview. Real-arm contact execution needs an
organiser-approved motion service with collision planning and guarded contact;
the existing hardware API does not expose those capabilities. Nothing here
has been physically validated, and the synthetic demo is not a MuJoCo dynamics run.

## ENTER confirmation and repeating next-step preview

Run the supervised offline demo from this directory:

```bash
python3 -m door_opening_backup demo --output output/supervised.json
```

Open the printed URL (normally `http://127.0.0.1:8765`) in a browser. It shows
the next action repeatedly: nominal UR20 joint motion, a simplified 2FG7,
the machine's MJCF box geometry, door/latch movement, and the planned TCP path.
Drag to orbit, scroll to zoom, or use **Focus tool** for the small latch/door
segments. The browser has no motion-control endpoints.

The sequence is **prepare without moving → repeat preview → ENTER in terminal
→ revalidate current state → execute that exact prepared action → observe again
→ preview the next action**. Type `q`, `stop`, or `abort` followed by ENTER to
stop. EOF and Ctrl+C abort. Other text does not confirm. The current preview
must have been loaded recently before an ENTER is accepted. Already queued
keystrokes are discarded on a Linux terminal when a new step is presented.
Hardware confirmations require a terminal, so piping blank lines is rejected.
`q` is read at the approval prompt; it is not an emergency stop during a running
motion. Use the cell's stop controls/pendant for an active motion. Ctrl+C requests
a stop through the backend, and the independent watchdog must remain active.

Every viewing move, close-gripper command, latch contact/arc segment,
withdrawal, door insertion/arc segment, and final unloading requires its own
ENTER. At the default 2 mm arc spacing this means hundreds of approvals; the
code does not bundle them into a single automatic door-opening approval.
Read-only camera observations do not need confirmation. `--auto` explicitly
bypasses reviews **only for offline simulation/tests**, never hardware:

```bash
python3 -m door_opening_backup demo --auto --output output/automatic_simulation.json
```

The initial move to the observation pose is previewed with the machine marked
**not yet measured**. After detection, the viewer receives the recovered
`T_base_machine`; the robot base remains fixed at the base-frame origin. It
does not reuse the XML's nominal machine-to-robot placement. The synthetic
fixture uses a front-right robot placement to exercise this registration.
The orange path and animated robot come from the same prepared samples used
for execution; a changed path invalidates approval. Each successful review
records its one-use token and trajectory digest in the JSON report.

After ENTER, robot joints, TCP, gripper, switch, localization and fresh object/
scene observations must still agree with the preview's start state. A change
rejects the plan and aborts: restart from a known state to generate a new
preview. The code never silently replans after confirmation. Time spent
waiting for the operator is excluded from the motion-time budget; heartbeat
and contact-hold monitoring remain active while waiting.

This is a **kinematic rehearsal**, not a physics-based prediction of friction,
spring motion, magnet retention, cable routing or collisions. The browser's
UR20 links are nominal cylinders, the tool uses simplified boxes, and the
machine uses MJCF box geometry. An approved hardware motion service must
provide the actual collision-checked joint path, its calibrated gripper CAD
transform, a stable force-limited hold between steps, and independent fault
watchdogs. A static position hold or an ENTER prompt cannot guarantee that
the arm will avoid damage. The existing position-only server still cannot
execute this contact sequence by itself.

If the viewer runs on a different computer, use an SSH tunnel to its loopback
port; the server intentionally binds to `127.0.0.1`. It has no external assets
or internet dependency. An occupied port can be changed with `--preview-port`,
or use `--preview-port 0` to choose an available port.

## Recommended marker-free algorithm

For this known machine, use **model-based RGB-D pose estimation and constrained
visual/contact feedback**, with local latch recognition. Running both semantic
and instance segmentation is unnecessary. A mask can propose a region, but it
cannot supply the accurate hinge, pivot, pose, or stable contact needed here.
If clutter makes the geometric detector unreliable, a trained door/latch
instance segmenter can provide a mask to the same metric estimator.

The implemented path is:

1. At a taught overview pose, find complete upright door quadrilaterals in RGB.
   Fit a RANSAC plane to valid aligned depth inside each region. Intersect the
   corner rays with the plane and fit the known metric door rectangle to the
   resulting 3D points. Reject incorrect dimensions, poor plane support,
   incompatible gravity, clipped boundaries, and ambiguous candidates. An ROI
   or optional external instance mask limits proposals without bypassing these checks.
2. With the door **verified mechanically closed at startup**, infer the fixed
   machine pose. This is a necessary precondition: one moving plane cannot
   independently reveal the cabinet pose and the door angle. That cabinet
   anchor remains fixed throughout the task.
3. Use a taught latch-side camera view. Project the known latch grip face over
   its physical pivot angles and score its boundary against RGB edges. Reject
   insufficient/ambiguous matches. Initially also refine pivot x/z in the
   door frame within a bounded +/-6 mm search. Pivot y remains constrained by
   the door pose and CAD: this is not unconstrained 3D reconstruction from RGB.
   Refinements reaching the search boundary require re-localization.
4. Push around the latch pivot to about 82 degrees with the closed gripper.
   Check observed latch progress after each stopped motion segment.
5. Withdraw from the latch using a guarded route that accounts for spring
   motion. Observe the door again, estimate opening angle and free-edge
   displacement, and reject insufficient insertion clearance.
6. Enter behind the free edge and push the **inner face** of the right bezel.
   Track the known vertical hinge with a local depth-plane patch, rather than
   requiring the whole door outline to stay visible from the wrist camera.
   Reject missing/too-small depth patches and inconsistency with the hinge.
7. Follow the hinge arc until a fresh Arduino `SEATED` result, within angular
   bounds. Ramp contact force to zero, withdraw, and require `SEATED` throughout
   an unloaded dwell. Switch contact alone does not measure magnetic holding force.

This is a commissioning baseline, not a claim of a universally best detector.
The outline and latch-face matchers have been tested on synthetic images,
not real machine images. Bezel edges, texture, clutter, occlusion and changing
lighting can cause rejection or incorrect feature association. Use recordings
to establish detection precision and failure rates before contact. If the
outer contour is unreliable, natural-landmark correspondence + PnP is a sensible
replacement; if parts overlap, a trained instance mask can improve proposals.

Whole-plane ICP alone cannot resolve in-plane translation on a flat panel.
More segmentation classes do not resolve that geometric ambiguity either.
The metric outline (or identifiable natural landmarks) provides that information.

## Important physical constraints

- The initial view must show all four door corners, with an upright camera
  (less than about 45 degrees roll). The latch view must see its existing
  side grip face from +door-y, at sufficient image resolution. These are
  different viewpoints; simply moving the TCP toward the handle is insufficient.
- The wrist camera needs calibrated intrinsics, aligned depth and
  `T_flange_camera`. Frames must be taken at rest. The code uses the frame's
  **flange** pose for hand-eye composition, not the TCP pose. Supported distortion
  is OpenCV-compatible Brown or already rectified imagery; other models reject.
- The D455 has a minimum useful depth range, dependent on settings and surface.
  The example validity threshold is 0.45 m. Close latch refinement uses RGB
  with the established 3D pivot. Local door-plane tracking still needs a
  sufficiently large in-range depth patch; camera placement must make that
  possible while touching the door, or a different tracking backend is needed.
- A tiny spring opening may make the requested finger insertion impossible.
  The default **0.16 m free-edge displacement** is a conservative example,
  equivalent to about 12.5 degrees for this 0.742 m wide model. This scalar
  check is only a prerequisite; it does not certify the 3D insertion corridor.
  Calibrate it from the real fingers, bezel and cabinet. If the actual spring
  gives only a few degrees, a pull/hook/wedge action is needed before stage 2.
  This controller stops there; it does not pretend the gap is usable.
- Pushing on the door's outside face cannot open it outward. The contact
  target is the **inner face of the free-edge bezel**, extracted from the model.
  The gripper's +z axis points horizontally toward the hinge throughout the swing.
- The v2 replacement fingers have a nominal physical gap of 0–38 mm. Their
  legacy actuator command of 0.035–0.073 m is not that physical gap. The
  synthetic rehearsal still uses its original simplified gripper/contact
  offsets; these must be re-established for the replacement fingers before
  using its trajectories for contact.
- Identical geometric contact points do not guarantee physical sticking.
  Compliance, friction and disturbances can produce slip or loss of contact.
  A force/contact servo and full-arm swept-volume checking remain necessary
  for robust execution; slow camera observations cannot provide that servo.

## Install and run

For a fresh checkout, keep the existing simulation project beside this repository:

```text
workspace/
  door-opening-backup/
  disassembly-env/
    scenes/tomra_pfand_machine_v2.xml
  team-blue/                         # optional: existing hardware client/Arduino monitor
```

The simulation source is maintained separately at
[`svaichu/disassembly-env`](https://github.com/svaichu/disassembly-env).
Its v2 scene and referenced robot/mesh assets are required by the default model loader and tests; the scene is
not copied into this repository. Hardware inspection/integration additionally
uses your existing `team-blue` checkout. You can override the scene location
with the global `--scene /path/to/tomra_pfand_machine_v2.xml` option.

From this directory, in Python 3.10+:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test,serial]'
.venv/bin/python -m door_opening_backup demo --output output/demo.json
.venv/bin/python -m pytest -q
```

The demo exercises the real image estimators on generated RGB-D images. Its
kinematic backend deliberately assumes perfect motion tracking, a 15 degree
spring opening, and a retaining magnet at 95 degrees. Virtual camera positions
are chosen for visibility, not computed from arm IK. It does not simulate
forces, the arm, collision checking, magnet dynamics or the real Arduino.

For a fast state-machine-only run, use `demo --ideal-observations`. Failure
examples deliberately exit with code 2 and a report explaining the abort:

```bash
.venv/bin/python -m door_opening_backup demo --auto --ideal-observations --pop-angle 3
.venv/bin/python -m door_opening_backup demo --auto --ideal-observations --fault switch
.venv/bin/python -m door_opening_backup demo --auto --ideal-observations --fault slip
.venv/bin/python -m door_opening_backup demo --auto --ideal-observations --fault retention
```

Analyze a GUI *Save frame* capture, without any robot connection:

```bash
.venv/bin/python -m door_opening_backup detect ../team-blue/data/recordings/PREFIX \
  --roi 100 30 1100 900 --output output/door_pose.json --overlay output/door_overlay.png
```

This expects `PREFIX_color.png`, `PREFIX_depth.png`, `PREFIX_meta.json`. Omit
`--roi` to search the full image; the example ROI must be adapted to your
actual image size and view. A supplied `--mask mask.png` must align with RGB.
Alternatively provide an NPZ with `color`, `depth`, and a JSON string `meta`,
matching the hardware RGB-D response layout. The LeRobot recorder format is
not loaded directly; use GUI frames or export a calibrated RGB-D sample to NPZ.

Inspect the hardware camera from its **current stopped pose**, without moving
the robot, gripper, or using the Arduino port:

```bash
.venv/bin/python -m door_opening_backup inspect --url http://localhost:8080 \
  --output output/current_pose.json
```

The sibling `team-blue` checkout supplies the unmodified `HardwareClient`.
The hardware timestamp must be Unix seconds with synchronized client/server
clocks; `HardwareBackend` also accepts an explicitly verified
`camera_clock_offset_s` (client time minus source time). Missing, stale,
repeated or out-of-order frames, or disagreement with the stopped robot pose,
reject. This timestamp condition is for live observation; old recorded frames
are accepted by the offline `detect` command.

Export contact-pose matrices for review, without executing anything:

```bash
.venv/bin/python -m door_opening_backup --settings config.example.json plan \
  --entry-angle 15 --output output/geometric_arcs.json
```

All matrices map local coordinates into the robot base frame; positions are
metres and angles are radians. The preview defaults to identity machine pose,
which is the simulation's machine coordinate frame, **not the real robot base**.
Provide `--machine-pose pose.json` containing a measured `T_base_machine` for
a base-frame preview. Preview samples are for inspection, not a timed or
collision-validated robot trajectory.

## How contact geometry stays fixed

Let `p_D` be a chosen point on the moving door, `p_T` the measured contact
point on the closed finger relative to TCP, and `R_D_T` the desired tool
orientation in the door frame. At door angle `theta`:

```text
T_B_D(theta) = T_B_M * translate(hinge_M) * rotate_z(theta)
R_B_T(theta) = R_B_D(theta) * R_D_T
p_B_TCP(theta) = T_B_D(theta) * p_D - R_B_T(theta) * p_T
```

This keeps `T_B_TCP * p_T == T_B_D * p_D` while rotating the gripper with the
door, so the same modeled finger patch touches the same door patch. Holding
the tool orientation fixed would lose that property. The latch uses the same
construction about its local `-y` pivot. Motion segments are bounded using
the actual TCP lever radius, not just the door width.

## Hardware execution integration

There is deliberately no `--execute` command backed by an unguarded sequence
of `move_posture` calls. As documented in
[`team-blue/docs/motion.md`](../team-blue/docs/motion.md), the current server
provides neither force/impedance control nor collision checking. The project
guidelines require new hardware capabilities to go through the organisers;
this project does not connect directly to RTDE/URScript to bypass that interface.

The full controller is callable now through `DoorOpeningTask`. A real backend
uses the existing camera/gripper client, the existing
[`DoorSwitchMonitor`](../team-blue/team_solution/door_switch.py), and the
approved motion implementation described in
[`motion_service.py`](door_opening_backup/motion_service.py):

```python
from team_solution.hw_client import HardwareClient
from team_solution.door_switch import DoorSwitchMonitor
from door_opening_backup.controller import DoorOpeningTask
from door_opening_backup.hardware import HardwareBackend
from door_opening_backup.model import MachineModel
from door_opening_backup.model import DEFAULT_SCENE
from door_opening_backup.planning import Settings
from door_opening_backup.preview import PreviewServer
from door_opening_backup.review import TerminalReview

model = MachineModel.from_mjcf()
settings = Settings()  # replace example tool points/clearances with measured values
hw = HardwareClient("http://localhost:8080")

# approved_motion_service is supplied by the cell's approved integration.
# It must satisfy MotionService, including force control, full-link collision
# planning, camera visibility and a switch watchdog during blocking moves.
with DoorSwitchMonitor("/dev/serial/by-id/YOUR_DEVICE") as monitor:
    backend = HardwareBackend(
        hw,
        model,
        settings,
        switch_monitor=monitor,
        motion_service=approved_motion_service,
        views={"overview": "blue_door_overview", "latch": "blue_latch_view"},
    )
    # Call only after commissioning. Each action needs its own ENTER in the terminal.
    with PreviewServer(model, DEFAULT_SCENE, port=8765) as preview:
        print("Open", preview.url)
        reviewer = TerminalReview(preview)
        # This call commands approved steps through the service after each confirmation.
        # result = DoorOpeningTask(model, backend, settings, reviewer=reviewer).run()
```

Make both source packages importable, for example by installing this package
and `team-blue` in the same environment. One process must own the Arduino
serial port; do not run the watcher or recorder on that port simultaneously.
Wait for its initial boot/reset `UNKNOWN` period to clear before starting.

`require_ready()` runs before even the first viewing move. It must verify
the real TCP/tool geometry, camera views, fixed cabinet placement, joint/IK
feasibility, whole-arm/tool/cable clearances, velocity/wrench limits and a
working watchdog. The geometric staging poses are goals for that planner;
a direct straight line between them is not assumed collision-free.

The motion service must monitor unexpected force/contact/slip and switch
faults during each blocking move, stop through the hardware server on a
fault, and confirm actual contact release after unloading. It must use
real contact/wrench limits: the gripper's `force_n` controls finger closing
force and is **not** an arm contact-force measurement. Camera-based progress
checks happen between these guarded segments. The example 15 N cap is an
unvalidated placeholder, not a measured safe interaction force.

The motion service must implement **prepare_step / validate_prepared /
execute_prepared / hold_health** as defined in `motion_service.py`. Preparing
must not move anything. Execution consumes exactly the displayed path/token,
and the service must re-observe door/latch/obstacles after a potentially long
operator pause. It must not substitute a newly planned path after approval.
Direct `HardwareBackend.move/view/close_gripper/release_latch/unload` calls
reject; the supervised controller uses the prepared-plan interface.

The exact missing cell capability is a guarded Cartesian contact move with
continuous wrench/stop feedback (or an equivalent approved impedance servo),
plus a collision planner accounting for all arm links, tool, door and cable.
`MotionService` documents the request, intended contact, limits and result
contract for this integration. Without it, `HardwareBackend` refuses to start.

## Marker-based backup

For commissioning, a measured marker layout is worth having as an additional
localization option. It reduces dependence on the dark door's full outline.
It still needs good intrinsics/hand-eye calibration, accurate printing and
measured marker mounting; it does not fix manipulation, reach or collision
problems. The code supports OpenCV's `DICT_APRILTAG_36h11` family, not markers
on the latch itself.

Use separate, unique IDs for:

- **fixed**: at least two markers rigidly attached to the fixed cabinet/board;
  corners are measured in the machine frame.
- **door**: at least two markers on the door's outside; corners are measured
  in the door/hinge frame from the MJCF.
- **inner_door**: at least two markers on the inside, visible while pushing.
  More markers can be placed to keep at least two visible from each needed view.

The implementation detects subpixel marker corners, uses RANSAC and pose
refinement, checks reprojection/depth agreement and rejects ambiguous planar
poses. Initial localization uses the fixed and door boards together while
the door is **mechanically verified closed**; using landmarks on different
planes helps reduce planar tilt uncertainty. This initial closed-door
precondition remains necessary in this implementation. The cabinet pose is
then held fixed, with visible fixed-marker reprojections checked for movement.
Moving-door markers estimate the hinge's single rotational DOF rather than
extrapolating a noisy unconstrained plane pose to the hinge origin.

Try the complete synthetic marker variant, including ENTER gates and preview:

```bash
python3 -m door_opening_backup demo --localization markers
python3 -m door_opening_backup demo --localization markers --auto --output output/markers_demo.json
```

Both modes use the same controller, latch RGB refinement, gripper-contact
geometry, Arduino checks and confirmation gates. `--ideal-observations`
idealizes the latch/marker-free demo observations; marker localization still
uses rendered marker images. There is no silent localization-mode switch
halfway through contact. If marker-free localization fails, abort/re-establish
the starting state and explicitly choose the marker variant.

[`markers/layout.example.json`](markers/layout.example.json) contains
**illustrative positions**, with `calibrated: false`. The demo permits this
example; hardware/recording marker commands reject it. Measure the actual
four **black-square outer corners**, in decoded TL/TR/BR/BL order, after
mounting. Use the actual machine/door frames and metres, preserve unique IDs,
save a separate layout file, and set `calibrated: true` only after verification.
Changing that flag alone does not calibrate anything. The example fixed
markers are on the +machine-y cabinet side; the observation pose must see
that side and the front-door markers together at startup.

Generate printable PNGs and a physical-size manifest:

```bash
python3 -m door_opening_backup markers-print --output-dir output/markers
```

The example black squares are 80 mm wide; each entire PNG including its quiet
zone must print at 100 mm wide. Verify the **black square** with a ruler after
printing and disable automatic page scaling. The generated `print_sizes.json`
gives sizes for any measured layout. Mount markers flat and keep them away
from the contact patch, latch and moving obstructions. Marker size and viewing
distance must give enough pixels; two 80 mm markers far apart may not fit the
wrist view during contact, so actual marker placement/view feasibility must
be tested. Missing markers cause rejection, not blind continuation.

Analyze a capture with a measured layout:

```bash
python3 -m door_opening_backup detect ../team-blue/data/recordings/PREFIX \
  --localization markers --marker-layout measured-layout.json --output output/marker_pose.json
python3 -m door_opening_backup inspect --localization markers \
  --marker-layout measured-layout.json --output output/current_marker_pose.json
```

For hardware integration instantiate `MarkerHardwareBackend(hw, model,
settings, MarkerLayout("measured-layout.json"), ...)` in place of
`HardwareBackend` in the supervised example. The local OpenCV install must
include `aruco`; the project now depends on `opencv-contrib-python-headless`.
Use one OpenCV wheel variant per environment, rather than installing multiple
competing OpenCV wheels into the same environment.

Marker reference: [OpenCV boards and shared coordinates](https://docs.opencv.org/4.13.0/d4/db2/classcv_1_1aruco_1_1Board.html).

## Verification and next commissioning work

Automated tests cover metric pose recovery under simulated depth noise,
holes and outliers; wrong dimensions/calibration; wrist transforms; local RGB
latch angles; local inner-plane tracking; fixed contact geometry and bounded
steps; timestamp freshness; switch loss; jam/slip; inadequate spring gap;
missing stopper; and loss of retention after unloading. The full image demo
also runs the two-stage state machine end to end.

No real camera captures were available in `team-blue/data` when this was built.
Synthetic millimetre-scale errors are not an estimate of real positioning
accuracy. Next, collect the overview, latch-side, spring-gap and contact views
from the real cell, measure geometry/tool offsets, and evaluate localization
error at the latch across repeated observations. Verify the actual spring
opening is large enough; otherwise add a dedicated pull/hook stage before
attempting this non-prehensile opening motion. Commission the approved motion
service and validate full robot dynamics/collision behavior before real contact.

References: [OpenCV contour approximation](https://docs.opencv.org/4.x/dd/d49/tutorial_py_contour_features.html),
[OpenCV pose estimation](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html),
[Open3D registration and local refinement](https://www.open3d.org/docs/release/tutorial/pipelines/global_registration.html),
[RealSense D400 datasheet](https://www.intelrealsense.com/wp-content/uploads/2024/10/Intel-RealSense-D400-Series-Datasheet-October-2024.pdf).
