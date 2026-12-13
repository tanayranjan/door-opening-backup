# Shared perception, separate calibration, physical latch runner

For the current vertical-jaw, lower-finger setup with RGB/depth windows and
ENTER-gated stages, use the [latch simulation rehearsal guide](LATCH_SIMULATION_REHEARSAL.md).
The prepared mode observes before contact and after withdrawal; `continuous`
remains an optional per-segment observation mode. The details below describe
the shared architecture and the earlier manual calibration workflow.

## Code paths

All new latch image consumers use this entry point:

```text
Annotation preview ─┐
Dataset evaluation ├── LatchPerception.observe(frame)
MuJoCo latch runner┘          │
                             ├── shared image detector (latch_image.py)
                             └── environment calibration (JSON profile)
```

Training and model loading are also centralized in `LatchPerception.from_examples`
and `LatchPerception.load`. Changing the detector implementation changes both
the dataset and simulation paths. Restart running annotation/controller Python
processes after a code change; this is shared code, not live hot reload. If a
method change needs retraining, rebuild its model and point both consumers at
that same model file. Profiles are intentionally separate from model weights.

The older `demo`/`DoorOpeningTask` and hardware backend still use their earlier
CAD matcher. **They are not the new MuJoCo autonomous latch entry point.** Use
`python -m door_opening_backup.autonomous_latch` for the shared physical runner.
It does not execute hardware commands or open a viewer automatically.

## Separate environment profiles

For annotation/dataset evaluation:

```bash
.venv-physics/bin/python -m door_opening_backup.annotate_latch serve \
  ../team-blue/data/dec9/latch_door_opening_1796819615843304360 \
  --output output/latch-review --calibration config.latch_dataset.example.json
```

The same optional `--calibration` flag is supported by `evaluate` and `predict`.
The example dataset profile has zero offsets and no invented extrinsics or
finger offset, so it initially evaluates pixels only.

Generate a **different** profile for the nominal, non-randomized MuJoCo layout:

```bash
.venv-physics/bin/python -m door_opening_backup.autonomous_latch \
  --write-nominal-calibration output/calibration/mujoco.json
```

This derives the fixed latch pivot/plane/axis from source CAD and the fixed
robot base. It does not read the runtime latch joint angle. The calibrated
motion plane permits RGB localization when close-range stereo depth is missing.
The static source geometry is a prior: moved/randomized cabinets require a new
registration, not a larger offset. The nominal generator is for this scene only.

Fields have explicit units and coordinate frames:

| Field | Meaning |
|---|---|
| `contact_offset_px` | Image bias applied after the shared detector, in pixels |
| `contact_offset_base_m` | Metric bias in robot base coordinates, in metres |
| `T_flange_camera` | Optional hand-eye override; otherwise use the frame calibration |
| `finger_contact_flange_m` | Actual physical touching patch relative to flange |
| `plane_point_base_m`, `plane_normal_base` | Optional calibrated surface plane |
| `pivot_base_m`, `opening_axis_base`, `closed_contact_vector_base_m` | Calibrated rotation geometry |

Simulation and dataset profiles may contain different values for all of these.
Offsets do not overwrite or modify templates. Raw image points are retained
alongside corrected points in observations/evaluation. Tune dataset offsets on
training data only, then freeze them for a held-out evaluation.

## What is and is not ready

The physical runner, shared pipeline, and configuration isolation are implemented
and covered by unit/integration tests. There is **no claim of a successfully
validated physical latch release** yet. To run the experiment you still need:

1. A trained template model from reviewed frames (or appropriate simulation
   examples). Real and simplified simulation appearances may differ substantially.
2. `finger_contact_flange_m` set to the intended physical contact patch in the
   simulation profile. The generator deliberately leaves it `null`: a flange
   origin or central TCP/tip marker is not automatically a solid touching surface.
3. An observation pose that actually sees the latch. Set `observation_joints`
   in a copy of `config.latch_motion.example.json`. If left null, it uses the
   current home pose, which may reject because the latch is not visible.
4. A reviewed contact orientation and approach direction. The example uses
   the nominal v2 base orientation and the older planner's tool orientation;
   these are starting settings, not measured validation of the replacement fingers.

Track the **same physical point on the latch** through rotation when labelling
training templates. Choosing the highest image pixel at each angle selects
different material points and makes an angular estimate inconsistent.

With the Isaac worker already running, and after setting the above values:

```bash
.venv-physics/bin/python -m door_opening_backup.autonomous_latch \
  --model output/latch-model.npz \
  --calibration output/calibration/mujoco.json \
  --settings config.latch_motion.example.json \
  --sensor-settings config.rgbd.example.json \
  --output output/autonomous-latch.json
```

The runner sets the configured jaw opening, observes the latch using the shared pipeline,
approaches the predicted upper contact, and commands bounded incremental arcs
with the robot arm. In continuous mode each segment gets a new observation;
precontact-and-after mode uses a bounded path with a final visual check instead.
It stops on detection loss, invalid metric calibration, unexpected arm contacts,
excessive simulated contact force, IK/tracking failure or lack of observed
progress. It never sets door/latch qpos or applies a hidden latch drive.

The arm adapter solves IK with the compiled MuJoCo Jacobian and moves via arm
actuators. It monitors simulated contacts during motion; it is **not** a swept
collision planner or a hardware guarded-motion implementation. Rendering uses
the existing lockstep Isaac bridge, so MuJoCo time is frozen during capture.

Success is reported as `observed_latch_rotation_reached`: the image-derived
angle reached its threshold and remained near it after withdrawal. That is
not proof that the door opened, the mechanism stayed unlocked, or hardware
contact is reliable. The runner is deliberately latch-only.

## Dataset metrics

Evaluation always reports image predictions using the same pipeline. With a
complete calibrated profile, it can additionally report predicted base-frame
contact positions and compare them with the recorded flange pose composed
with a measured finger-contact offset on labelled touching/pushing frames.
Without those inputs, metric fields remain null with an explicit reason.

Your recording's missing hand-eye calibration and inverse Brown–Conrady camera
model are still real limitations for metric evaluation. Unsupported distortion
is rejected, not silently treated as pinhole. Rectification/deprojection must
be correct before interpreting any metric residual. A small fitted pixel offset
does not replace this geometry across arbitrary camera poses.

Tests verify that evaluator and runner reach the same detector method, that
different profiles preserve identical raw detections while applying independent
offsets, and that simulated IK does not teleport the physics state. Controller
logic tests verify bounded progression and failure handling using scripted
observations; they are not an end-to-end RTX/contact success test.
