import json
import shutil
import subprocess
from pathlib import Path

import pytest

from door_opening_backup.model import DEFAULT_SCENE
from door_opening_backup.preview import scene_geometry
from door_opening_backup.review import StepRequest
from door_opening_backup.synthetic import DemoBackend


def test_preview_renderer_runtime_with_actual_scene_and_prepared_path(model, tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("optional Node runtime check; Python tests do not require Node")
    backend = DemoBackend(model, use_images=False)
    backend.estimated_machine = backend.machine.copy()
    plan = backend.prepare_step(StepRequest("close_gripper"))
    state = dict(
        status="waiting",
        plan=plan.payload(),
        geometry=scene_geometry(DEFAULT_SCENE, model),
        hinge=model.hinge.tolist(),
        latch_pivot=model.latch_pivot.tolist(),
        hinge_axis=model.hinge_axis.tolist(),
        latch_axis=model.latch_axis.tolist(),
    )
    state_file = tmp_path / "state.json"
    state_file.write_text(json.dumps(state))
    html_file = Path(__file__).resolve().parents[1] / "door_opening_backup/preview.html"
    # This is a JavaScript unit harness, not a browser or a visual-appearance check.
    script = r"""
const fs=require('fs'),vm=require('vm');
const state=JSON.parse(fs.readFileSync(process.argv[1]));
const html=fs.readFileSync(process.argv[2],'utf8');
const nodes={},pending=[]; let draws=0;
const ctx=new Proxy({}, {get:(_,name)=>(...args)=>{
  for(const a of args)if(typeof a==='number'&&!Number.isFinite(a))
    throw Error('nonfinite canvas coordinate');
  draws++;
},set:()=>true});
global.document={body:{dataset:{}},getElementById:(id)=>nodes[id]??=(id==='scene'?{getContext:()=>ctx,getBoundingClientRect:()=>({width:1100,height:800}),setPointerCapture:()=>{}}:{})};
global.devicePixelRatio=1;global.performance={now:()=>0};global.requestAnimationFrame=f=>pending.push(f);
global.setTimeout=()=>{};global.fetch=async()=>({ok:true,json:async()=>state});
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{
  document:global.document,devicePixelRatio:1,performance:global.performance,
  requestAnimationFrame:global.requestAnimationFrame,setTimeout:global.setTimeout,
  fetch:global.fetch
});
setImmediate(()=>{
  for(let t of[100,500,1500,3000])pending.shift()(t);
  if(draws<100)throw Error('scene not drawn');
  if(nodes.registered.textContent!=='Detected in robot base')
    throw Error('registration not displayed');
  console.log('renderer runtime passed');
});
"""
    result = subprocess.run(
        [node, "-e", script, str(state_file), str(html_file)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "runtime passed" in result.stdout
