# Observe machine alignment before observing the latch

The simulation runner now has an optional two-view setup:

1. Move to a general view of the closed machine.
2. Use RGB edges to find its outside front boundary and depth to estimate its
   surface and metric position. Review the cyan boundary and estimated yaw.
3. Press ENTER to move to a closer view with the camera's forward direction
   perpendicular to that surface.
4. Capture a new RGB/depth pair and run the same `LatchPerception.observe()` used
   by dataset evaluation. Review the yellow latch box before approving approach.
5. Approach, contact and push with the vertically stacked fingers. The lower
   finger remains the selected contact finger.
6. Withdraw, return to the aligned latch view and capture the post-push check.

The last check is verification, not another push. The gripper can hide the latch
while pushing, so a fresh image after withdrawal is needed before reporting an
observed result. The runner still commands only latch pushing, not door opening.

## Run it

Regenerate the setup first; older generated folders lack the alignment profile:

```bash
.venv-physics/bin/python -m door_opening_backup.autonomous_latch \
  --prepare-sim-setup output/latch-sim
```

This rewrites the generated simulation setup files. Keep any manually adjusted
simulation profiles in a separate folder before regenerating. It does not
change recordings or trained detector models.

Start the Isaac worker yourself as described in
[the simulation guide](LATCH_SIMULATION_REHEARSAL.md). Then run:

```bash
.venv-physics/bin/python -m door_opening_backup.autonomous_latch \
  --model output/latch-review/perception-scan/seed-latch-model.npz \
  --calibration output/latch-sim/calibration.json \
  --settings output/latch-sim/motion.json \
  --sensor-settings output/latch-sim/sensor.json \
  --machine-alignment output/latch-sim/machine_alignment.json \
  --output output/latch-sim/run.json \
  --viewer
```

Open <http://127.0.0.1:8772>. General-view alignment review and the move to the
latch view both await ENTER. The general image is not sent to the latch detector.
Raw images and stage plans are saved alongside the run report as before.

Without `--machine-alignment`, the existing nominal observation workflow remains
available. Merely editing a machine's placement does not enable registration.

## Geometry and limits

The initial door must be closed. The general view must show the complete known
front boundary. A depth plane alone cannot establish sideways or vertical
translation; the RGB boundary and its measured dimensions provide those constraints.
The simulation profile uses the cabinet's outer front frame dimensions from CAD,
including the known depth step between frame and closed door surface. This avoids
mistaking the outer cabinet for the smaller door panel. These dimensions and the
depth step must be measured/validated before using an equivalent hardware profile.

The estimate must lie within ±17° yaw (±15° challenge range plus measurement
margin), 3° tilt and 22 cm hinge displacement from the nominal reference. Hinge
displacement includes the effect of rotating the machine as well as translating
it. Missing depth, wrong dimensions, ambiguity or excessive displacement abort
before latch approach. A close-up of just a flat panel is insufficient.

Registration transforms the nominal latch pivot, motion plane, opening axis,
closed contact vector, approach direction and contact orientation consistently.
The gripper contact offset and camera-to-gripper transform stay in their local
frames. Dataset calibration profiles are not edited. The shared latch detector
and its model remain unchanged.

The close camera view preserves the contact tool orientation and optical roll so
the lower finger stays down; the image need not be upright. Its optical forward
axis is perpendicular to the front. A default 10 cm lateral camera offset keeps
the latch off the image centre and avoids a parallel ray when localizing against
the latch's side-facing calibrated plane. The camera mount must allow this normal
view with the configured contact orientation; otherwise the run stops.

The prepared general view searches oblique positions to avoid looking through
the robot. Its joint solution and sampled visibility are nominal setup checks,
not a collision-free trajectory certificate. If preparation cannot find a wide
view, the profile contains no general-view joints and execution stops. Supply
an independently checked `general_observation_joints`, or explicitly set
`use_current_general_view=true` to use the current robot pose. Do not substitute
the old close-up pose for a full machine view.

## Validation so far

- Synthetic RGB/depth tests recover −15°, 0° and +15° yaw with small translations,
  noise, missing depth and outliers; invalid placements are rejected.
- A nominal offscreen render of the actual MuJoCo scene recovers the machine
  reference within 6 mm and 0.6° test tolerances (the checked frame was about
  1 mm and 0.1° from nominal).
- Controller tests check separate general/latch captures, use of shared latch
  perception, return to the aligned view and abort before approach on failure.

This is not yet a completed Isaac-rendered contact run across randomized
placements or validation on the real robot. A front-facing latch image may need
additional appearance templates if the existing recorded side-view model rejects
it; it will not silently substitute the nominal latch position.
