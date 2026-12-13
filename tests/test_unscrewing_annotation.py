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


def test_browser_three_actions_pending_buttons_resume_and_automatic_turn_numbers():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    html = Path(__file__).resolve().parents[1] / "door_opening_backup/annotate_unscrewing.html"
    script = r'''
const fs=require('fs'),vm=require('vm');const nodes={};
const element=id=>nodes[id]??={value:'0',textContent:'',disabled:false,checked:false,classList:{toggle(){}},getContext:()=>({}),replaceChildren(){},append(){}};
const context={document:{getElementById:element,querySelectorAll:()=>Object.values(nodes),createElement:()=>({append(){}}),activeElement:{tagName:'BODY'}},window:{addEventListener(){}},fetch:()=>new Promise(()=>{}),structuredClone,console};
vm.createContext(context);vm.runInContext(fs.readFileSync(process.argv[1],'utf8').split('<script>')[1].split('</script>')[0],context);
vm.runInContext(`
const blank=()=>({reviewed:false,phase:'unlabelled',engagement:'unknown',events:[],cycle_id:null,nut_visibility:'unknown',detection_frame:false,phase_source:'manual',notes:''});
frames=Array.from({length:8},(_,n)=>({key:'000000:'+String(n).padStart(6,'0'),episode:0,frame:n,annotation:blank()}));
index={revision:0,frames};current=frames[2];controls();
if($('markStart').disabled||!$('markStop').disabled)throw Error('initial buttons wrong');
const start=startPayload();frames[2].annotation=start.label;current=frames[4];controls();
if(!$('markStart').disabled||$('markStop').disabled)throw Error('pending start must disable Start and enable Stop');
if(!$('turnStatus').textContent.includes('frame 2'))throw Error('pending start frame not shown');
current=frames[0];controls();if(!$('markStop').disabled)throw Error('stop before start enabled');
current=frames[5];const stop=stopPayload();if(stop.start!==2||stop.stop!==5||stop.cycle!==1)throw Error('wrong stop interval');
// Restoring the saved labels is enough to reconstruct pending state; no local active-cycle variable.
frames=structuredClone(frames);current=frames[5];controls();if(!$('markStart').disabled)throw Error('reload lost pending start');
Object.assign(frames[5].annotation,{events:['ccw_stop'],cycle_id:1,phase:'engaged_ccw_turn',engagement:'engaged',reviewed:true});
current=frames[5];controls();if(!$('markStart').disabled||!$('markStop').disabled)throw Error('completed turn can be marked twice');
current=frames[6];controls();if($('markStart').disabled||!$('markStop').disabled)throw Error('next turn not ready');
if(startPayload().label.cycle_id!==2)throw Error('turn number not automatic');
frames=[{key:'000001:000000',episode:1,frame:0,annotation:blank()}];current=frames[0];controls();
if($('markStart').disabled||startPayload().label.cycle_id!==1)throw Error('pending state leaked between episodes');
frames[0].annotation.events=['reset_start'];frames[0].annotation.phase='detached_rotation_reset';
let rejected=false;try{startPayload()}catch{rejected=true}if(!rejected)throw Error('old reset mark overwritten');
console.log('simplified UI checks passed');`,context);
'''
    result = subprocess.run([node, "-e", script, str(html)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert "simplified UI checks passed" in result.stdout
    page = html.read_text()
    for removed in ('id="phase"', 'id="engagement"', 'id="cycle"', 'id="applyRange"', 'id="eventChecks"'):
        assert removed not in page


def test_removing_mistaken_turn_keeps_clear_nut_notes_and_other_events(recording, tmp_path):
    store = UnscrewingStore(recording, tmp_path / "labels")
    label = empty_label()
    label.update(reviewed=True, detection_frame=True, nut_visibility="visible", notes="keep this")
    store.save_label("000000:000002", label, 0)
    store.label_turn_range(0, 1, 4, 1, 1)
    reset = empty_label()
    reset.update(reviewed=True, phase="detached_rotation_reset", engagement="disengaged",
                 events=["reset_start"], cycle_id=1)
    store.save_label("000000:000006", reset, 2)
    store.label_turn_range(1, 0, 2, 1, 3)
    with pytest.raises(ValueError, match="reload"):
        store.remove_turn(0, 1, 0)
    assert store.remove_turn(0, 1, 4)["revision"] == 5
    assert not store.label("000000:000001")["reviewed"]
    kept = store.label("000000:000002")
    assert kept["detection_frame"] and kept["notes"] == "keep this" and kept["reviewed"]
    assert kept["events"] == [] and kept["cycle_id"] is None
    assert store.label("000000:000006") == reset
    assert store.label("000001:000000")["events"] == ["ccw_start"]
    with pytest.raises(ValueError, match="not found"):
        store.remove_turn(0, 1, 5)


def test_pending_start_survives_reload_then_stop_fills_interval_and_exports(recording, tmp_path):
    output = tmp_path / "labels"
    app = UnscrewingApp(recording.path, output)
    start = empty_label()
    start.update(reviewed=True, phase="engaged_ccw_turn", engagement="engaged", events=["ccw_start"], cycle_id=1)
    app.store.save_label("000000:000002", start, 0)
    reloaded = UnscrewingApp(recording.path, output)
    pending = reloaded.index()["cycles"]["cycles"][0]
    assert pending["start_frame"] == 2 and pending["stop_frame"] is None
    reloaded.turn_range(dict(episode=0, start=2, stop=5, cycle=1, revision=1))
    summary = reloaded.index()["cycles"]["cycles"][0]
    assert summary["ccw_bounds_complete"] and summary["stop_frame"] == 5
    assert reloaded.store.label("000000:000004")["phase"] == "engaged_ccw_turn"
    folder = reloaded.store.export()
    manifest = json.loads((folder / "manifest.json").read_text())
    assert len(manifest["frames"]) == 4
    assert "/api/remove-turn" in reloaded.extra_actions
