# Latch-only MuJoCo + Isaac rehearsal with ENTER confirmations

## What the simulation models

`PhysicsWorld` removes `door_act` and `lock_act`. The latch is a passive hinge;
contact forces generate torque through the upper handle. Its current source
parameters are **0.3 Nm joint friction**, **2 Nm s/rad damping**, and **zero
spring stiffness**. There is no identified detent/return-spring force curve.
These are generic model values, not measured real-latch resistance.

A dynamics test applying force to the upper handle verifies the expected torque
response: a 1 N test barely changes the angle, while a 25 N test following the
latch frame rotates it about 71 degrees in three simulated seconds. This test
uses external point force only to verify physics; the controller itself never
applies that test force or drives the latch joint directly.

The arm adapter monitors unexpected collisions and simulated contact-force
limits while moving. The default 15 N cap is an experimental simulation setting,
not a validated hardware force limit. This rehearsal has no hardware endpoint.

## Prepare the nominal setup

Run from `door-opening-backup`:

```bash
.venv-physics/bin/python -m door_opening_backup.autonomous_latch \
  --prepare-sim-setup output/latch-sim
```

This writes:

- `calibration.json`: fixed latch geometry and a lower-finger contact patch.
- `motion.json`: observation joints, vertical-jaw orientation, approach and limits.
- `sensor.json`: camera mount/roll and configurable RGB-D noise.
- `tool_geometry.json`: the actual selected finger collision proxy and nominal IK check.
- `machine_alignment.json`: optional wide-view machine registration configuration.

The generated pose has the fingers stacked vertically (within 5 degrees using
the actual fingertip geometry). The **right finger is the ground-side finger**
in this pose. Its contact point comes from a leading surface at the fingertip
of a collision box, not the midpoint TCP marker. The tool orientation stays
fixed through the push, preserving this lower/upper arrangement.

The jaws are set fully open: a **38 mm physical gap in the replacement-finger
simulation**. That is not the same physical width as the recorded old gripper's
71 mm external-width reading. Both are open-jaw settings, but CAD and physical
clearance differ. These generated contact offsets are simulation geometry only.

Observation IK and nominal contact IK were checked, and a headless arm move to
the observation pose succeeded with contact monitoring enabled. This does not
certify the full approach path or a successful latch release. The nominal setup
assumes the unrandomized v2 machine placement.

For shifted/rotated machine placement, enable the new
[two-view machine alignment path](MACHINE_ALIGNMENT.md). The older command below
retains the nominal-placement workflow unless `--machine-alignment` is supplied.

## Start the renderer and controller yourself

If the Isaac worker was already serving the old camera configuration, stop it
with Ctrl+C first. The generated camera roll changes its configuration, and the
current worker requires a restart for that change.

Terminal 1:

```bash
.venv-isaac/bin/python -m door_opening_backup.isaac_worker \
  --materials config.materials.example.json
```

Terminal 2:

```bash
.venv-physics/bin/python -m door_opening_backup.autonomous_latch \
  --model output/latch-review/perception-scan/seed-latch-model.npz \
  --calibration output/latch-sim/calibration.json \
  --settings output/latch-sim/motion.json \
  --sensor-settings output/latch-sim/sensor.json \
  --output output/latch-sim/run.json \
  --viewer
```

Open **http://127.0.0.1:8772** in a separate browser window. It shows RGB and
depth side by side, with the predicted box and contact cross when detection
succeeds. It also shows the stage plan and localization result. The browser has
GET-only endpoints and cannot command the robot. Raw images, metric depth and
stage plans are also saved in timestamped `output/latch-sim/latch-stages-*` folders.

`--viewer` opens a separate MuJoCo motion window when you run the command.
Omit it for a headless physics run. Nothing opens a browser automatically.

## Observation timing and ENTER stages

The generated configuration uses `observation_mode="precontact_and_after"`:

1. **Move to observation pose** — ENTER before moving.
2. **Set open jaw gap** — ENTER before moving the fingers.
3. Capture Isaac RGB/depth and run the shared perception pipeline.
4. **Approach with vertical fingers** — inspect the prediction, then ENTER.
5. **Make lower-finger contact** — ENTER before the final approach.
6. **Push bounded path** — ENTER approves the displayed path. The arm follows
   small compensated arc segments with fixed tool orientation and active
   simulated collision/force checks. There are no visual pose updates while
   the gripper can obscure the latch. A predicted path is not a measured angle.
7. **Withdraw** — ENTER before retreating.
8. **Return to observation pose** — ENTER before moving back for visibility.
9. Capture a fresh image and **review the post-push observation** — ENTER.

Only a blank ENTER executes the planned stage. You can instead enter manual
offset increments repeatedly, such as `x=5 z=-2 rz=1`, to move the tool before
continuing. XYZ uses millimetres and rotations use degrees, in robot-base axes.
Each jog refreshes the images and returns to the prompt. Corrections persist
into subsequent motion targets and are saved separately. See
[manual offset controls](MANUAL_LATCH_OFFSETS.md) for examples and the reference frame.

`q`, `stop` or `abort` followed by ENTER aborts.
EOF/Ctrl+C aborts. The final ENTER closes the preview/window after you inspect
the result. MuJoCo time is paused while waiting, including contact holds; this
does not model the passage of real time during an operator pause.

Images during approach/contact/push are explicitly labelled as the **last
pre-contact observation**, not live camera frames. A successful observed angle
after withdrawal can be reported; a failed/occluded post-check produces
`push_executed_unverified`, never an invented success. The runner commands no
door-opening stage. A successful physical latch release is not yet demonstrated.

For camera feedback after every push segment, set `observation_mode` to
`continuous` in the generated motion file. Each segment then requires ENTER
and a fresh accepted image; it will stop if the latch becomes occluded.

`--auto` explicitly bypasses terminal confirmations for simulation-only batch
experiments. It is not the default and is not a hardware execution option.

## Important first test limitation

The saved seed model was extracted from one real image. The simplified simulated
latch may look too different for this appearance baseline. If detection or
metric localization fails, the runner stops and leaves RGB/depth diagnostics
available for inspection; it does not substitute the simulator's true latch
pose. Use that first observation to decide how to improve the shared detector
or add reviewed simulation training examples.
