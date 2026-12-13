# Mark unscrewing demonstrations

Run this from `door-opening-backup`:

```bash
.venv-physics/bin/python -m door_opening_backup.annotate_unscrewing serve \
  ../team-blue/data/11Dec/screw_opening_1797003257572153249
```

Open <http://127.0.0.1:8773> yourself. The tool shows RGB and depth images,
frame navigation, episode selection, phase/event controls and cycle summaries.
It does not connect to the robot. No drawing is required.

## Mark one turning cycle

1. Select the episode and set **Active cycle** to 1.
2. Find the first frame where the tool is attached to the nut and turning
   anticlockwise. Click **CCW starts at this frame**.
3. Find the last frame where it is still attached and turning. Click
   **CCW stops at this frame**.
4. If it stays attached and turning throughout that interval, click
   **Label the whole turn interval**. This marks both endpoints and the frames
   between them as reviewed, engaged and turning. Check the boundaries first.
5. Mark the subsequent **Rotation limit**, **Start retracting**, **Fully
   detached**, **Reset start** and **Reset stop** frames as appropriate.
   A wrist reset happens while detached and is separate from unscrewing.
6. Click **Next cycle +1** before marking the next attachment and turning stroke.
   Use **Start attaching** and **Engaged** if useful, then repeat steps 2–5.

Cycle numbers are independent within each episode. Anticlockwise means viewed
from the tool/socket toward the nut. Rotating the displayed image does not
change this convention. The stop marker means the last turning frame; mark
the following stationary frame as a hold if needed.

The interval button refuses to overwrite a different cycle, an existing reset
or another conflicting phase. Adjust the boundaries or manually correct the
conflicting labels first. Interval-filled labels retain `phase_source=range`;
they represent your assessment of the interval, not automatic motion detection.
You can also mark just the start/stop events without filling intermediate frames.

## Select useful nut images

On a frame where the nut is clearly visible, tick **Nut clearly visible — save
for detection**. This also marks the frame reviewed and the nut visible. You
do not need a cycle number or a box. Select several clear approach views if
available; do not mark a hidden nut as visible just because the socket is there.

These flags select images for later detector work. This tool does not train or
run a nut detector. Unmarked frames remain unknown rather than being assumed
visible, detached or stationary.

## Save, resume and export

Edits autosave to:

```text
output/unscrewing-review/screw_opening_1797003257572153249/annotations.json
```

Wait for the saved status before closing. Run the same command to resume.
Use a different `--output` folder for a separate annotation project; do not
reuse the latch annotation folder.

Click **Export reviewed unscrewing dataset** when ready. Each export creates a new
timestamped folder containing:

- Reviewed RGB/depth frames as NPZ files and their labels in `manifest.json`.
- `annotations.json`, a snapshot of the annotation project.
- `cycles.json`, grouped events, turning boundaries and missing-boundary warnings.
- `nut_detection_frames.json`, your selected clear nut images.
- `robot_trajectory.jsonl` and `motion_readbacks.jsonl`, recorded poses and raw
  motion/state readbacks for all source frames, including unreviewed ones.

The original recording remains unchanged. Exporting is also available without
opening the panel:

```bash
.venv-physics/bin/python -m door_opening_backup.annotate_unscrewing export \
  ../team-blue/data/11Dec/screw_opening_1797003257572153249
```

Use the images to judge engagement and turning. Recorded robot rotation alone
does not prove that the nut rotated, and the recorded TCP is not automatically
the socket contact point. Frame markers have the recording's time resolution;
they do not provide more precise contact timing or camera calibration.
