import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from door_opening_backup.annotate_unscrewing import UnscrewingApp
from door_opening_backup.recordings import Recording, frame_key, load_processed_frame
from door_opening_backup.unscrewing_dataset import UnscrewingStore, empty_label


@pytest.fixture
def recording(tmp_path):
    root = tmp_path / "raw_unscrewing"
    root.mkdir()
    rows = []
    for episode, count in ((0, 12), (1, 4)):
        for frame in range(count):
            for kind, suffix, image in (
                ("rgb", ".png", np.full((40, 60, 3), [10, 30, 200], np.uint8)),
                ("depth", ".tiff", np.full((40, 60), 1.5, np.float32)),
            ):
                path = root / f"images/observation.images.{kind}/episode-{episode:06d}/frame-{frame:06d}{suffix}"
                path.parent.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(path), image)
            rows.append(dict(
                episode_index=episode, frame_index=frame, timestamp=1000+episode*100+frame,
                intrinsics=dict(width=60, height=40, fx=50, fy=50, cx=30, cy=20, model="none"),
                depth_scale=.001, flange_posture=[0]*6, tcp_posture=[0]*6, joints=[0]*6,
                camera_mount="wrist", extrinsics=None,
                readbacks={"motion": {"data": {"status": "arrived"}}},
            ))
    (root / "capture_metadata.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return Recording(root)


def test_clear_nut_frame_needs_no_box_or_cycle_and_exports_rgbd(recording, tmp_path):
    before = (recording.path / "capture_metadata.jsonl").read_bytes()
    store = UnscrewingStore(recording, tmp_path / "labels")
    label = empty_label()
    label.update(reviewed=True, nut_visibility="visible", detection_frame=True)
    store.save_label("000000:000000", label, 0)
    output = store.export()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["task"] == "unscrewing"
    assert len(manifest["frames"]) == 1
    assert "bbox" not in manifest["frames"][0]["annotation"]
    candidates = json.loads((output / "nut_detection_frames.json").read_text())["frames"]
    assert candidates[0]["key"] == "000000:000000"
    frame = load_processed_frame(output / candidates[0]["path"])
    assert np.allclose(frame["depth"], 1.5) and frame["depth_scale"] == 1.
    assert json.loads((output / "cycles.json").read_text())["cycles"] == []
    assert len((output / "robot_trajectory.jsonl").read_text().splitlines()) == 16
    assert len((output / "motion_readbacks.jsonl").read_text().splitlines()) == 16
    assert (recording.path / "capture_metadata.jsonl").read_bytes() == before


def test_attached_turn_and_detached_reset_are_distinct(recording, tmp_path):
    store = UnscrewingStore(recording, tmp_path / "labels")
    label = empty_label()
    label.update(reviewed=True, phase="engaged_ccw_turn", engagement="disengaged", cycle_id=1)
    with pytest.raises(ValueError, match="requires engaged"):
        store.save_label("000000:000001", label, 0)
    label.update(phase="detached_rotation_reset", engagement="engaged")
    with pytest.raises(ValueError, match="disengaged"):
        store.save_label("000000:000001", label, 0)
    label.update(engagement="disengaged", events=["reset_start"])
    store.save_label("000000:000001", label, 0)
    assert store.label("000000:000001")["phase"] == "detached_rotation_reset"


def test_turn_interval_is_inclusive_preserves_visibility_and_has_provenance(recording, tmp_path):
    store = UnscrewingStore(recording, tmp_path / "labels")
    clear = empty_label()
    clear.update(reviewed=True, nut_visibility="visible", detection_frame=True, notes="clear nut")
    store.save_label("000000:000003", clear, 0)
    result = store.label_turn_range(0, 2, 5, 1, 1)
    assert result == {"revision": 2, "frames": 4}
    for n in range(2, 6):
        label = store.label(frame_key(0, n))
        assert label["phase"] == "engaged_ccw_turn" and label["engagement"] == "engaged"
        assert label["cycle_id"] == 1 and label["phase_source"] == "range"
    assert store.label("000000:000003")["detection_frame"]
    assert store.label("000000:000003")["notes"] == "clear nut"
    assert store.label("000000:000002")["events"] == ["ccw_start"]
    assert store.label("000000:000005")["events"] == ["ccw_stop"]
    assert not store.label("000000:000006")["reviewed"]


def test_conflicting_range_is_atomic_and_does_not_overwrite_reset(recording, tmp_path):
    store = UnscrewingStore(recording, tmp_path / "labels")
    reset = empty_label()
    reset.update(reviewed=True, phase="detached_rotation_reset", engagement="disengaged", cycle_id=1)
    store.save_label("000000:000004", reset, 0)
    saved = store.path.read_bytes()
    with pytest.raises(ValueError, match="overlaps phase"):
        store.label_turn_range(0, 2, 6, 1, 1)
    assert store.path.read_bytes() == saved
    assert not store.label("000000:000002")["reviewed"]
    assert store.data["revision"] == 1
    with pytest.raises(ValueError, match="another tab"):
        store.label_turn_range(0, 0, 1, 1, 0)


def test_repeated_cycles_and_episode_scoping(recording, tmp_path):
    store = UnscrewingStore(recording, tmp_path / "labels")
    store.label_turn_range(0, 1, 3, 1, 0)
    store.label_turn_range(0, 7, 9, 2, 1)
    store.label_turn_range(1, 0, 2, 1, 2)
    cycles = store.cycle_summary()["cycles"]
    assert [(c["episode"], c["cycle_id"]) for c in cycles] == [(0, 1), (0, 2), (1, 1)]
    assert all(c["ccw_bounds_complete"] and not c["warnings"] for c in cycles)
    with pytest.raises(ValueError, match="boundary outside"):
        store.label_turn_range(0, 2, 3, 1, 3)


def test_incomplete_cycles_are_reported_without_invented_endpoints(recording, tmp_path):
    store = UnscrewingStore(recording, tmp_path / "labels")
    label = empty_label()
    label.update(reviewed=True, cycle_id=1, phase="engaged_ccw_turn", engagement="engaged",
                 events=["ccw_start"])
    store.save_label("000000:000001", label, 0)
    result = store.cycle_summary()["cycles"][0]
    assert result["start_frame"] == 1 and result["stop_frame"] is None
    assert not result["ccw_bounds_complete"] and result["warnings"]


def test_resume_and_separation_from_latch_output(recording, tmp_path):
    store = UnscrewingStore(recording, tmp_path / "labels")
    store.label_turn_range(0, 1, 3, 1, 0)
    restored = UnscrewingStore(recording, tmp_path / "labels")
    assert restored.data["revision"] == 1
    assert restored.label("000000:000002")["phase"] == "engaged_ccw_turn"
    with pytest.raises(ValueError, match="outside"):
        UnscrewingStore(recording, recording.path / "labels")
    payload = json.loads(store.path.read_text())
    del payload["task"]
    store.path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="separate output"):
        UnscrewingStore(recording, tmp_path / "labels")


def test_app_views_and_range_route_without_detector_or_hardware(recording, tmp_path):
    app = UnscrewingApp(recording.path, tmp_path / "labels")
    assert app.index()["task"] == "unscrewing" and len(app.index()["frames"]) == 16
    assert "/api/build" not in app.allowed_actions and "/api/predict" not in app.allowed_actions
    assert app.page_name == "annotate_unscrewing.html"
    image = cv2.imdecode(np.frombuffer(app.image("000000:000000"), np.uint8), 1)
    assert image.shape == (40, 60, 3)
    app.turn_range(dict(episode=0, start=1, stop=3, cycle=1, revision=0))
    assert app.frame_info("000000:000002")["label"]["engagement"] == "engaged"


def test_browser_markers_do_not_confuse_reset_or_reassign_previous_cycle():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    html = Path(__file__).resolve().parents[1] / "door_opening_backup/annotate_unscrewing.html"
    script = r'''
const fs=require('fs'),vm=require('vm');const nodes={};
const element=id=>nodes[id]??={value:'0',textContent:'',classList:{toggle(){}},getContext:()=>({}),replaceChildren(){}};
const context={document:{getElementById:element,querySelectorAll:()=>[],activeElement:{tagName:'BODY'}},window:{addEventListener(){}},fetch:()=>new Promise(()=>{}),setTimeout:()=>0,clearTimeout(){},console};
vm.createContext(context);vm.runInContext(fs.readFileSync(process.argv[1],'utf8').split('<script>')[1].split('</script>')[0],context);
vm.runInContext(`index={events:[],revision:0};current={key:'000000:000002',episode:0,frame:2};frames=[];
label={reviewed:false,phase:'unlabelled',engagement:'unknown',events:[],cycle_id:null,nut_visibility:'unknown',detection_frame:false,phase_source:'manual',notes:''};
markEvent('ccw_start');if(label.phase!=='engaged_ccw_turn'||label.engagement!=='engaged'||label.cycle_id!==1)throw Error('wrong turn marker');
$('nextCycle').onclick();if(activeCycle!==2||label.cycle_id!==1)throw Error('next cycle changed previous frame');
markEvent('reset_start');if(label.phase!=='detached_rotation_reset'||label.engagement!=='disengaged')throw Error('reset counted as unscrewing');
console.log('unscrewing UI marker checks passed');`,context);
'''
    result = subprocess.run([node, "-e", script, str(html)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert "UI marker checks passed" in result.stdout
