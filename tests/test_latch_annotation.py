import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from door_opening_backup.annotate_latch import AnnotationApp
from door_opening_backup.latch_dataset import (
    AnnotationStore, empty_label, evaluate_processed, train_processed,
)
from door_opening_backup.latch_image import LatchImageDetector
from door_opening_backup.perception import PerceptionError
from door_opening_backup.recordings import Recording, load_processed_frame


@pytest.fixture
def recording(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    rng = np.random.default_rng(42)
    patch = rng.integers(10, 245, (24, 20, 3), dtype=np.uint8)
    rows = []
    for episode, frame, x, present in [(0, 0, 20, True), (1, 0, 60, True), (1, 1, 20, False)]:
        rgb = rng.integers(20, 35, (80, 120, 3), dtype=np.uint8)
        if present:
            rgb[30:54, x:x+20] = patch
        for kind, suffix, image in (
            ("rgb", ".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)),
            ("depth", ".tiff", np.full((80, 120), 1.25, dtype=np.float32)),
        ):
            path = root / f"images/observation.images.{kind}/episode-{episode:06d}/frame-{frame:06d}{suffix}"
            path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(path), image)
        rows.append(dict(
            episode_index=episode, frame_index=frame, timestamp=1000+episode*10+frame,
            intrinsics=dict(width=120, height=80, fx=100, fy=100, cx=60, cy=40,
                            model="inverse_brown_conrady", distortion=[0]*5),
            depth_scale=.001, camera_mount="wrist", extrinsics=None,
            flange_posture=[0]*6, tcp_posture=[0]*6, joints=[0]*6,
        ))
    (root / "capture_metadata.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return Recording(root)


def visible_label(x, template=False):
    label = empty_label()
    label.update(reviewed=True, visibility="visible", template=template,
                 phase="touching", events=["first_touch"], bbox=[x, 30, x+20, 54])
    label["points"]["contact"] = [x+10, 32]
    label["points"]["pivot"] = [x+10, 48]
    return label


def test_recording_float_depth_not_scaled_twice(recording):
    frame = recording.frame("000000:000000")
    assert frame["depth_scale"] == 1
    assert np.allclose(frame["depth"], 1.25)
    assert frame["intrinsics"]["model"] == "inverse_brown_conrady"
    assert frame["extrinsics"] is None
    assert frame["color"].dtype == np.uint8


def test_recording_uint16_depth_uses_recorded_scale(recording):
    path = recording.image_path("000000:000000", depth=True)
    assert cv2.imwrite(str(path), np.full((80, 120), 1250, dtype=np.uint16))
    assert np.allclose(recording.frame("000000:000000")["depth"], 1.25)


def test_store_resume_revision_and_validation(recording, tmp_path):
    store = AnnotationStore(recording, tmp_path / "labels")
    assert store.data["splits"] == {"0": "train", "1": "test"}
    assert store.save_label("000000:000000", visible_label(20, True), 0) == 1
    with pytest.raises(ValueError, match="another tab"):
        store.save_label("000000:000000", visible_label(20), 0)
    with pytest.raises(ValueError, match="TRAIN"):
        store.save_label("000001:000000", visible_label(60, True), 1)
    with pytest.raises(ValueError, match="uncheck"):
        store.set_split(0, "test", 1)
    restored = AnnotationStore(recording, tmp_path / "labels")
    assert restored.label("000000:000000")["points"]["contact"] == [30, 32]
    assert restored.data["revision"] == 1
    bad = visible_label(20)
    bad["points"]["contact"] = [-1, 2]
    with pytest.raises(ValueError, match="outside"):
        store.save_label("000000:000000", bad, 1)


def test_source_protected_and_recording_identity_checked(recording, tmp_path):
    with pytest.raises(ValueError, match="outside"):
        AnnotationStore(recording, recording.path / "annotations")
    store = AnnotationStore(recording, tmp_path / "labels")
    original = json.loads(store.path.read_text())
    original["fingerprint"] = "different"
    store.path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="different recording"):
        AnnotationStore(recording, tmp_path / "labels")


def test_export_and_evaluation_use_only_training_templates(recording, tmp_path):
    store = AnnotationStore(recording, tmp_path / "labels")
    metadata_before = (recording.path / "capture_metadata.jsonl").read_bytes()
    store.save_label("000000:000000", visible_label(20, True), 0)
    store.save_label("000001:000000", visible_label(60), 1)
    negative = empty_label()
    negative.update(reviewed=True, visibility="absent")
    store.save_label("000001:000001", negative, 2)
    folder = store.export()
    manifest = json.loads((folder / "manifest.json").read_text())
    assert len(manifest["frames"]) == 3
    frame = load_processed_frame(folder / manifest["frames"][0]["path"])
    assert np.allclose(frame["depth"], 1.25)
    assert frame["depth_scale"] == 1
    model_path = folder / "model.npz"
    detector = train_processed(folder, model_path)
    restored = LatchImageDetector.load(model_path)
    assert restored.templates[0]["key"] == "000000:000000"
    result = evaluate_processed(folder, detector)
    assert result["summary"]["frames"] == 2
    assert result["summary"]["contact_within_tolerance"] == 1
    assert result["summary"]["contact_median_error_px"] < 1
    assert result["summary"]["false_positives"] == 0
    assert (recording.path / "capture_metadata.jsonl").read_bytes() == metadata_before


def test_detector_has_same_interface_for_simulation_and_recordings(recording):
    frame = recording.frame("000000:000000")
    detector = LatchImageDetector.from_examples([("000000:000000", frame, visible_label(20))])
    real = detector.detect(frame)
    simulated = detector.detect({"color": frame["color"], "renderer": "isaac_rtx"})
    assert real.points == simulated.points
    assert real.points["contact"] == [30., 32.]


def test_duplicate_lookalikes_reject_as_ambiguous(recording):
    frame = recording.frame("000000:000000")
    detector = LatchImageDetector.from_examples([("000000:000000", frame, visible_label(20))])
    image = frame["color"].copy()
    image[30:54, 80:100] = image[30:54, 20:40]
    with pytest.raises(PerceptionError, match="ambiguous"):
        detector.detect({"color": image})


def test_eval_prevents_same_episode_leakage(recording, tmp_path):
    store = AnnotationStore(recording, tmp_path / "labels")
    store.save_label("000001:000000", visible_label(60), 0)
    folder = store.export()
    detector = LatchImageDetector.from_examples([
        ("000001:000099", recording.frame("000000:000000"), visible_label(20)),
    ])
    with pytest.raises(ValueError, match="held-out"):
        evaluate_processed(folder, detector)


def test_app_no_inference_without_templates_and_drafts_not_exported(recording, tmp_path):
    app = AnnotationApp(recording.path, tmp_path / "labels")
    assert len(app.index()["frames"]) == 3
    assert app.frame_info("000000:000000")["metadata"]["extrinsics"] is None
    assert cv2.imdecode(np.frombuffer(app.image("000000:000000", True), np.uint8), 1).shape == (80, 120, 3)
    with pytest.raises(ValueError, match="Build detector"):
        app.predict("000000:000000")
    with pytest.raises(ValueError, match="reviewed"):
        app.store.export()


def test_browser_rotation_maps_clicks_to_original_pixels(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node not installed")
    html = Path(__file__).resolve().parents[1] / "door_opening_backup/annotate_latch.html"
    script = r'''
const fs=require('fs'),vm=require('vm');
const elements={};
const element=id=>elements[id]??={value:'',classList:{toggle(){}},getContext:()=>({}),getBoundingClientRect:()=>({left:0,top:0,width:elements.image.width,height:elements.image.height}),replaceChildren(){}};
const context={document:{getElementById:element,querySelectorAll:()=>[],activeElement:{tagName:'BODY'}},window:{addEventListener(){}},fetch:()=>new Promise(()=>{}),setTimeout:()=>0,clearTimeout(){},console};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[1],'utf8').split('<script>')[1].split('</script>')[0],context);
vm.runInContext(`picture={width:1280,height:720};
for(let r=0;r<4;r++){
 rotation=r;canvas.width=r%2?720:1280;canvas.height=r%2?1280:720;
 const display=[[100,200],[520,100],[1180,520],[200,1180]][r];
 const point=rawPoint({clientX:display[0],clientY:display[1]});
 if(Math.abs(point[0]-100)>1e-6||Math.abs(point[1]-200)>1e-6)throw Error('rotated click mismatch');
}console.log('rotation coordinates passed');`,context);
'''
    result = subprocess.run([node, "-e", script, str(html)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert "rotation coordinates passed" in result.stdout


def test_sequence_scan_attempts_unlabelled_and_occluded_frames_without_using_labels(recording, tmp_path):
    from door_opening_backup.latch_perception import LatchPerception
    from door_opening_backup.scan_latch import scan_recording

    store = AnnotationStore(recording, tmp_path / "labels")
    occluded = empty_label()
    occluded.update(reviewed=True, visibility="occluded", phase="touching")
    store.save_label("000001:000000", occluded, 0)
    exported = store.export()
    perception = LatchPerception.from_examples([
        ("000000:000000", recording.frame("000000:000000"), visible_label(20)),
    ])
    output = tmp_path / "scan"
    summary = scan_recording(recording, perception, output, exported)
    assert summary["frames"] == 3
    assert summary["counts"] == {"predicted": 2, "rejected": 1}
    assert summary["by_visibility_label"]["occluded"] == {"predicted": 1}
    assert summary["by_visibility_label"]["unlabelled"] == {"predicted": 1, "rejected": 1}
    rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    assert all(not row["accuracy_scored"] for row in rows)
    assert len({row["key"] for row in rows}) == 3


def test_viewer_loads_saved_model_without_templates_in_current_annotations(recording, tmp_path):
    from door_opening_backup.latch_perception import LatchPerception

    model = tmp_path / "model.npz"
    pipeline = LatchPerception.from_examples([
        ("000000:000000", recording.frame("000000:000000"), visible_label(20)),
    ])
    pipeline.save(model)
    app = AnnotationApp(recording.path, tmp_path / "review", model=model)
    assert app.index()["model_loaded"]
    assert not app.store.data["frames"]
    before = app.store.path.read_bytes()
    assert app.predict("000001:000000")["prediction"]["points"]["contact"] == [70., 32.]
    assert app.store.path.read_bytes() == before
