import json
import urllib.error
import urllib.request

import numpy as np
import pytest

from door_opening_backup.model import DEFAULT_SCENE
from door_opening_backup.preview import PreviewServer, scene_geometry
from door_opening_backup.review import StepRequest
from door_opening_backup.synthetic import DemoBackend


def test_preview_geometry_contains_fixed_door_and_latch_parts(model):
    geometry = scene_geometry(DEFAULT_SCENE, model)
    assert {g["group"] for g in geometry} == {"machine", "door", "latch"}
    assert all(np.asarray(g["vertices"]).shape == (8, 3) for g in geometry)


def test_local_viewer_serves_detected_pose_without_motion_endpoints(model):
    try:
        preview = PreviewServer(model, DEFAULT_SCENE, port=0)
    except PermissionError:
        pytest.skip("sandbox disallows local sockets; run this test outside the sandbox")
    backend = DemoBackend(model, use_images=False)
    backend.estimated_machine = backend.machine.copy()
    plan = backend.prepare_step(StepRequest("close_gripper"))
    with preview:
        preview.show(plan)
        assert not preview.was_viewed(plan.token)
        html = urllib.request.urlopen(preview.url).read().decode()
        assert "requestAnimationFrame" in html
        data = json.load(urllib.request.urlopen(preview.url + "/state"))
        assert np.allclose(data["plan"]["machine_pose"], backend.machine)
        assert preview.was_viewed(plan.token)
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(urllib.request.Request(preview.url, data=b"", method="POST"))
        assert error.value.code == 501
    assert not backend.closed
    assert not backend.motions
