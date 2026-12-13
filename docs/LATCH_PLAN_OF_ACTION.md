# Latch opening: plan of action

## Goal

First verify contact-point detection on held-out real images, then achieve a
physical latch-opening attempt in MuJoCo using Isaac RGB-D images. These checks
prepare us for the real robot slot; neither alone proves hardware success.

## Current perception algorithm

The shared pipeline uses template matching:

1. Mark examples of the latch and its contact point in real RGB images.
2. Search new images for similar appearance and edges at different sizes.
3. Transfer the marked contact point onto the detected latch.
4. Reject weak or ambiguous matches.

RGB finds the latch. Depth helps convert its image location to a 3D position
when calibration and valid depth are available. When close-range depth is
missing, simulation can instead use a calibrated latch plane. Depth is not
currently used to decide which object is the latch.

Dataset evaluation and the new autonomous MuJoCo runner both call
`LatchPerception.observe()`. Changes to the shared implementation affect both
after restarting their Python processes. If retraining is required, both must
load the same updated model. Simulation and recorded-data calibration profiles
remain separate.

## 1. Annotate a useful selection of real frames

From the `door-opening-backup` directory, run:

```bash
.venv-physics/bin/python -m door_opening_backup.annotate_latch serve \
  ../team-blue/data/dec9/latch_door_opening_1796819615843304360 \
  --output output/latch-review \
  --calibration config.latch_dataset.example.json
```

Open http://127.0.0.1:8770 yourself.

In both episodes, mark frames:

- Before contact.
- At first contact.
- During pushing.
- After latch release.
- When the door starts opening.

Draw the latch box and mark visible contact points. Mark hidden frames as
occluded instead of guessing invisible points. Mark frames reviewed to include
them in the export. There is no need to label all 665 frames initially.

Original recordings remain unchanged; labels autosave under `output/latch-review`.

## 2. Choose training examples from episode 0

- Keep episode 0 as training data and episode 1 as held-out test data.
- Select a few clear, fully visible latch images as training templates.
- Mark the same physical contact point on the latch across orientations.
  Do not simply choose the highest image pixel after each rotation.
- Use a tight latch box, mark the contact point, and select the training-template
  checkbox.

## 3. Check detection on episode 1

- Build the detector in the annotation tool.
- Inspect predictions on held-out frames.
- Run evaluation and export the processed dataset.
- Check correct detections, contact-point errors, missed detections and false
  positives. Check that hidden or confusing views are rejected.
- Keep test frames out of training. Do not repeatedly tune on episode 1 and
  then treat its results as independent validation.

The initial benchmark measures image-pixel accuracy. Robot-space accuracy needs
valid camera calibration and a measured physical finger-contact offset.

## 4. Review results and improve the shared perception code

Review the exported dataset and `evaluation.json` together. Use visible failure
examples to decide whether to improve templates, matching, or the overall
perception method. Changes belong in the shared pipeline so the autonomous
runner receives the same improvements.

Keep raw detection results separate from environment-specific offset corrections.

## 5. Test perception on Isaac images before moving the simulated robot

- Keep MuJoCo responsible for physics and Isaac responsible for image rendering.
- Establish a camera/robot observation pose that clearly sees the latch.
- Run the same perception pipeline on the Isaac images.
- Inspect the predicted latch and contact point before commanding movement.
- Real-image templates may struggle with simplified simulation appearances;
  test this transfer rather than assuming it works.

## 6. Configure and run the physical MuJoCo latch attempt

- Generate the nominal simulation calibration profile.
- Set the actual simulated finger-contact offset relative to the flange.
- Configure the observation pose, contact orientation and approach direction.
- Run the new `autonomous_latch` entry point, rather than the older synthetic
  `demo`.
- Test approach → push in small steps → withdraw → verify observed latch rotation.
- Inspect failures and repeat. Do not treat commanded robot motion alone as
  evidence that the latch moved successfully.

The physical runner is implemented, but a successful physical latch release has
not yet been verified. This stage is simulation-only and does not execute
hardware commands.

## Milestones

1. Correct contact-point detection on held-out real images.
2. Correct perception on Isaac-rendered images.
3. A verified physical latch attempt in MuJoCo.
4. Supervised checks during the real robot slot, starting with calibration and
   perception before contact.

## Related instructions

- [Annotation and dataset evaluation](LATCH_ANNOTATION.md)
- [Shared perception, calibration and autonomous runner](SHARED_LATCH_PIPELINE.md)
- [Isaac RGB-D setup and capture](ISAAC_RGBD.md)
