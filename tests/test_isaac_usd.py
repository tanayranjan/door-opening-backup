"""Optional real-USD geometry check, independent of Kit and an RTX GPU."""

import os
import subprocess
from pathlib import Path

import pytest


def test_real_usd_geometry_materials_and_matrix_convention(tmp_path):
    python = os.environ.get("DOOR_BACKUP_USD_PYTHON")
    if not python:
        pytest.skip("set DOOR_BACKUP_USD_PYTHON to a Python with pxr bindings")
    pytest.importorskip("mujoco")
    from door_opening_backup.isaac_bridge import scene_bundle
    from door_opening_backup.physics import PhysicsWorld
    from door_opening_backup.rgbd_sensor import CameraConfig

    world = PhysicsWorld()
    try:
        payload, _ = scene_bundle(world, CameraConfig())
    finally:
        world.close()
    bundle = tmp_path / "scene.npz"
    bundle.write_bytes(payload)
    script = r'''
import io, json, sys
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from door_opening_backup.isaac_worker import RTXRenderer
r = RTXRenderer.__new__(RTXRenderer)
r.Gf, r.Sdf, r.UsdGeom, r.UsdShade, r.Vt = Gf, Sdf, UsdGeom, UsdShade, Vt
r.materials = {}
r.stage = Usd.Stage.CreateInMemory()
with np.load(sys.argv[1], allow_pickle=False) as arrays:
    meta = json.loads(str(arrays['meta'].item()))
    for i, g in enumerate(meta['geoms']):
        path = f'/World/G{i}'
        root = UsdGeom.Xform.Define(r.stage, path)
        pose = np.eye(4)
        pose[:3,:3] = [[0,-1,0],[1,0,0],[0,0,1]]
        pose[:3,3] = [1,2,3]
        root.AddTransformOp().Set(Gf.Matrix4d(*pose.T.ravel().tolist()))
        r._geometry(path+'/Shape',g,arrays)
        prim = r.stage.GetPrimAtPath(path+'/Shape')
        assert prim.IsValid()
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        assert material
        local = Gf.Vec3d(.1,.2,.3)
        actual = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(root.GetPrim()).Transform(local))
        assert np.allclose(actual, pose[:3,:3] @ np.asarray(local) + pose[:3,3])
        if g['kind'] == 7:
            mesh = UsdGeom.Mesh(prim)
            assert mesh.ValidateTopology(mesh.GetFaceVertexIndicesAttr().Get(),mesh.GetFaceVertexCountsAttr().Get(),len(mesh.GetPointsAttr().Get()))[0]
        print(g['name'])
assert len(meta['geoms']) > 100
print('USD geometry/material/transform validation passed')
'''
    result = subprocess.run(
        [python, "-c", script, str(bundle)], cwd=Path(__file__).resolve().parents[1],
        text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "USD geometry/material/transform validation passed" in result.stdout
