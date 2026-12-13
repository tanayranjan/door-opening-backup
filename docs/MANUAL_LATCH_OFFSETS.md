# Adjust the tool at simulation ENTER prompts

The `autonomous_latch` CLI now accepts manual offsets at every stage gate.
Use the existing launch command; no extra flag is needed to enable the controls.
The separate final prompt to close the simulation does not accept motion commands.

At a stage prompt, type either:

```text
5 0 -2 0 0 1
```

or:

```text
x=5 z=-2 rz=1
```

Both mean: move +5 mm in X, −2 mm in Z, and rotate +1 degree about Z.
The six-number order is `x y z rx ry rz`. Commas are also accepted, as is an
optional `offset` prefix. Omitted named axes are zero.

The move executes immediately. The controller then captures fresh RGB/depth,
runs the shared latch perception for the preview and asks again. For example:

```text
x=5             # move +5 mm along base X
x=-1 z=2        # another −1 mm in X and +2 mm in Z
rz=.5           # another +0.5 degree about base Z
[blank ENTER]   # execute the planned stage with the accumulated correction
```

The comments above explain the commands; do not type the `#` comments.
Enter `?` or `help` for instructions. Enter `q`, `stop` or `abort` to stop.
A malformed or unreachable offset is rejected before motion and the prompt
repeats. A collision, force-limit or settling failure during motion aborts the
run. Existing lower-finger alignment checks apply during contact-stage jogs.

## Units and what moves

- X/Y/Z are **millimetres in robot-base axes**, not image axes, machine axes or
  the tool's rotating axes.
- Rx/Ry/Rz are **degrees about fixed robot-base axes**. Multiple rotations in one
  command apply X, then Y, then Z (`Rz @ Ry @ Rx`). Each new command is relative
  to the current tool orientation. Rotations do not add like translation vectors.
- Rotation is about the **flange origin**, not the lower finger's contact point.
  Consequently the finger tip can move when you rotate. XYZ translates the
  flange; the rigid tool moves with it.

Manual jogs settle to within 0.4 mm position and approximately 0.12 degree
orientation error, with a low-velocity check. Smaller requested movements are
subject to those simulation tolerances. The saved correction uses the actual
reached pose rather than assuming exact tracking of your input.

During contact, only the configured lower finger's allowed upper-latch contact
is permitted. Rotation commands that violate vertical-finger alignment are
rejected before that contact jog. Noncontact view adjustments can change roll;
you must restore valid finger alignment before the guarded approach can run.

## What persists

Each jog updates a correction for subsequent absolute motion targets:

```text
commanded position = planned position + accumulated base translation
commanded rotation = accumulated base rotation @ planned rotation
```

This also applies to observation and return targets. Pressing ENTER does not
discard the correction. Relative withdrawal is computed so the correction is
not applied twice. Use an opposite translation or axis rotation command to
adjust back, then inspect the resulting pose.

These are simulation motion corrections. The detector model, dataset labels,
camera hand-eye transform and latch geometry profiles are not rewritten.
Camera pose metadata continues to report the actual camera pose. A fresh jog
preview does not silently replace the controller's scheduled pre-contact estimate
or cause the latch detector to retrain. If the latch is hidden, the fresh preview
has no box and reports the rejection; it does not draw an old detection on a new image.

The final result uses the latest preview if you jog during the post-push review,
so an earlier successful image cannot be reported as current success.

## Save and reuse

Corrections are saved after each completed jog, before acquiring the next image,
to `manual_offsets.json` inside that run's timestamped `latch-stages-*` folder.
The stage preview shows the path and current correction. The main run report
also records the final correction, movement history and file path.

To explicitly reuse a saved correction in a later simulation run, append:

```bash
--manual-offsets output/latch-sim/latch-stages-TIMESTAMP/manual_offsets.json
```

Replace `TIMESTAMP` with the actual run directory. Without this option, a new
run starts with zero manual correction. Choose a saved correction for the same
simulation setup; these files do not calibrate the real robot.

`--auto` skips the interactive prompts. It does not accept keyboard jogs.
