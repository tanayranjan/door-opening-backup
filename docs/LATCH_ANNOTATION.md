# Label and evaluate the latch recordings

This tool reads original recorder files and saves your annotations somewhere
else. It has no hardware client, robot motion endpoint, external web assets,
or automatic browser launch. Run it yourself from `door-opening-backup`:

```bash
.venv-physics/bin/python -m door_opening_backup.annotate_latch serve \
  ../team-blue/data/dec9/latch_door_opening_1796819615843304360 \
  --output output/latch-review
```

Open **http://127.0.0.1:8770**. Ctrl+C in the terminal stops the server. You can
change the port with `--port 8771`. Restarting with the same output directory
resumes your annotations. The original recording is never modified. Annotation
output inside the source recording is rejected.

## First pass: label the important moments

There are 665 frames in two episodes. You do not need to label all of them.
Start with the moments just before contact, at first contact, during the push,
after release, and when the door starts opening. Add a few nearby frames.

1. Select the episode. Use Previous/Next, arrow keys, ±10, the timeline, or an
   exact frame number to navigate. Rotate the **view** if the image is sideways;
   saved coordinates always refer to the unrotated original image.
2. Select the latch's visibility. **Visible** means the actual latch can be seen;
   **partial** means part is covered; **occluded** means it is hidden; **absent**
   means it is genuinely outside the image. Do not mark “absent” for an occlusion.
3. Drag a tight box around the latch. Click **latch contact** and click the upper
   surface you intend to push. Optionally mark the pivot too. Do not label hidden
   points as if you could see them; explain uncertain locations in notes.
4. At touching/pushing frames, optionally mark **finger contact** on the visible
   tool surface meeting the latch, and describe which finger/surface it is.
   This is a separate annotation from the desired point on the latch.
5. Mark the task phase and event checkboxes. Events identify exact frames:
   first touch, start pushing, latch release, start opening the door, door open,
   and withdrawal. You can mark a door-edge image point too.
6. Check **Reviewed** to include the image in the processed dataset. Events and
   phase/visibility changes mark a frame reviewed automatically. Point/box-only
   edits remain drafts until reviewed. Edits autosave; use Save now before exit.

RGB/depth can be toggled. The depth preview uses a fixed 0–3 m colour range;
black pixels are missing readings. Actual exported depth is not clipped to
this preview range. Zoom view enlarges the canvas and permits scrolling.

## Second pass: templates and a genuinely held-out episode

The initial split is **episode 0 = train**, **episode 1 = test**. Splits apply to
whole episodes, not random neighbouring frames.

- On several clear training frames, draw a latch box and contact point, select
  fully visible and reviewed, then check **Use as training template**.
- Test frames cannot supply templates. To change a training episode to test,
  first uncheck its template frames; the tool never silently moves examples.
- Click **Build detector**, then **Predict this frame** on other frames. Your
  labels are green/blue/orange; the predicted latch box/contact are yellow.
- Inspect held-out successes, missed detections and false positives. Do not
  tune templates/thresholds on the same held-out episode and then treat it as
  independent validation. Two episodes give a useful initial check, not a
  broad estimate of hardware reliability.

The current shared baseline combines grayscale and edge template matching at
multiple scales. Contact and optional pivot locations transfer with each
template's predicted image box. Weak or spatially ambiguous matches reject.
Scores are similarity values, not calibrated probabilities. Predictions search
the full image; evaluation does **not** use the labelled test box as a search ROI.
Templates are an initial local detector, not a trained general-purpose model or
a reconstruction of latch geometry. A viewpoint change can cause rejection.

## Export and evaluate

**Export reviewed dataset** creates a new timestamped directory under
`output/latch-review/exports/`. Every export is a separate snapshot:

```text
exports/<timestamp>/
  manifest.json                # labels, episode split and frame provenance
  annotations.json             # exact saved annotation snapshot/revision
  robot_trajectory.jsonl       # all 665 frames' low-rate robot poses/telemetry
  frames/000000/000024.npz      # reviewed RGB + depth + frame-owned metadata
  frames/000001/000050.npz
```

The NPZ files contain RGB uint8 and float32 depth in **metres**, with
`depth_scale=1.0`. Original float TIFFs are already metres and are not multiplied
by the source metadata's millimetre scale again. For uint16 source depth, the
recorded scale is applied once. Invalid depth becomes zero. Original camera
intrinsics, distortion type and missing extrinsics remain explicit.

The entire robot trajectory is retained as numeric metadata even though images
are copied only for reviewed frames. Poses are frame-owned, rather than later
readback poses. Nothing is inferred about the physical fingertip offset.

**Evaluate held-out episode** exports the current snapshot, builds a model only
from marked training templates, and writes `latch_model.npz` and `evaluation.json`
in that snapshot. The report lists each prediction/rejection, contact-point
pixel error and box IoU. Its summary includes misses, false positives on labelled
absent frames, and contact success within a configurable pixel tolerance.
Error percentiles are conditional on detection; the success rate includes misses.
Unknown/occluded frames are not counted as positive/negative ground truth.

When a visible finger-contact point is marked in a touching/pushing phase, the
report also compares it with the predicted latch contact in **image pixels**.
That is not a comparison of planned and executed robot poses.

The same export can be processed from the terminal:

```bash
.venv-physics/bin/python -m door_opening_backup.annotate_latch train \
  output/latch-review/exports/TIMESTAMP --model output/latch-model.npz
.venv-physics/bin/python -m door_opening_backup.annotate_latch evaluate \
  output/latch-review/exports/TIMESTAMP --model output/latch-model.npz \
  --output output/latch-evaluation.json --tolerance-px 10
```

## Use exactly the same image detector in simulation

For a diagnostic attempt on **every source image**, including unreviewed and
occluded frames, use the separate sequence scanner:

```bash
.venv-physics/bin/python -m door_opening_backup.scan_latch \
  ../team-blue/data/dec9/latch_door_opening_1796819615843304360 \
  --model output/latch-model.npz \
  --calibration config.latch_dataset.example.json \
  --annotations-export output/latch-review/exports/TIMESTAMP \
  --output output/latch-scan
```

This calls the same `LatchPerception.observe()` pipeline on every frame. Human
visibility labels are joined only **afterward**, never used to suppress or aid
inference. It writes `predictions.jsonl` and `summary.json`. Unlabelled frames
remain unlabelled: they are not assumed absent or occluded, and receive no
accuracy score. Weak/ambiguous matches reject, but rejection is not an explicit
occlusion classification and false positives remain possible. A scan is not an
independent accuracy benchmark. Training-seed images are not independent tests.

```python
from door_opening_backup.latch_perception import LatchPerception

perception = LatchPerception.load("output/latch-model.npz", "config.latch_dataset.example.json")
frame = world.rgbd()  # PhysicsWorld with IsaacRGBD, or a processed recording frame
observation = perception.observe(frame)
contact_uv = observation.image.points["contact"]
```

For a saved Isaac frame:

```bash
.venv-physics/bin/python -m door_opening_backup.annotate_latch predict \
  output/isaac-frame.npz --model output/latch-model.npz
```

This is the same image detector and uses only RGB. For the canonical shared
entry point, separate calibration profiles, optional metric evaluation and the
physical MuJoCo latch runner, see [Shared latch pipeline](SHARED_LATCH_PIPELINE.md).
Real-image
templates may fail on simplified simulation appearances; measure this rather
than assuming transfer. The earlier calibrated CAD `LatchDetector` remains
available for estimating a physical latch angle. The new image baseline does
not replace the legacy CAD matcher's geometric estimate. A new simulation-only
runner consumes the shared `LatchPerception` wrapper with calibrated latch
geometry. Labels are needed before fitting/evaluating the real latch baseline.

## Camera calibration and limits of the benchmark

You were right that the camera-to-gripper transform remains constant when
mounted rigidly. Once known, it works across observation poses:

```text
T_base_camera = T_base_flange × T_flange_camera
```

The fixed-observation shortcut applies only when replacing this transform with
a locally fitted image-to-robot offset. The recording lacks extrinsics and
reports inverse Brown–Conrady distortion. This 2D tool does not silently replace
that distortion with a pinhole model, invent extrinsics, or produce a robot
contact target. Later metric evaluation needs the camera calibration and a
measured physical finger-contact offset from the flange; the recorded TCP is
not automatically that point. A labelled touching frame provides constraints
and validation evidence, not a complete six-degree-of-freedom calibration.

At approximately 1 Hz, the trajectory is useful for action phases and coarse
reference poses. It cannot establish a high-rate contact controller or prove
that an autonomous push will release the latch on hardware.
