import numpy as np
import pytest

pytest.importorskip("mujoco")

from door_opening_backup.physics import PhysicsWorld  # noqa: E402
from door_opening_backup.model import DEFAULT_SCENE  # noqa: E402


def test_real_scene_has_passive_door_and_latch_and_wrist_camera():
    world = PhysicsWorld(seed=7)
    try:
        names = [
            world.mj.mj_id2name(world.model, world.mj.mjtObj.mjOBJ_ACTUATOR, i)
            for i in range(world.model.nu)
        ]
        assert "door_act" not in names and "lock_act" not in names
        camera = world.model.camera("wrist_rgbd").id
        assert world.model.cam_bodyid[camera] == world.model.body("arm_wrist_3_link").id
        frame = world.rgbd()
        assert frame["color"].shape == (480, 640, 3)
        assert frame["depth"].shape == (480, 640)
        assert np.isfinite(frame["depth"]).all()
        world.step(0.004)
        assert world.data.time > 0
    finally:
        world.close()


@pytest.mark.parametrize("pose", ["closed_locked", "unlocked_open"])
def test_v2_layout_and_keyframe_match_source_including_free_parts(pose):
    import mujoco

    source = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE))
    reference = mujoco.MjData(source)
    mujoco.mj_resetDataKeyframe(source, reference, source.key(pose).id)
    mujoco.mj_forward(source, reference)
    world = PhysicsWorld(pose=pose)
    try:
        assert DEFAULT_SCENE.name == "tomra_pfand_machine_v2.xml"
        assert np.allclose(world.data.qpos, reference.qpos)
        assert np.allclose(world.data.xpos, reference.xpos)
        assert np.allclose(world.data.xmat, reference.xmat)
        assert np.array_equal(world.data.eq_active, reference.eq_active)
        for i in range(world.model.nu):
            name = world.model.actuator(i).name
            assert world.data.ctrl[i] == reference.ctrl[source.actuator(name).id]
        for name in (
            "lab_room", "robot_pedestal", "door_stop", "sensor_module",
            "pcb_harness", "ks_tools_10mm_extension", "unscrew_nut",
        ):
            assert world.model.body(name).id >= 0
        world.reset("closed_locked")
        assert world.data.joint("door_hinge").qpos[0] == 0
        assert np.allclose(world.data.qpos[world.qadr], np.radians([90, -120, 150, 0, 90, 0]))
    finally:
        world.close()


def test_optional_placement_variation_leaves_room_bench_and_tools_fixed():
    nominal = PhysicsWorld()
    varied = PhysicsWorld(seed=7, randomize_machine=True)
    try:
        shift = varied.data.body("cabinet").xpos - nominal.data.body("cabinet").xpos
        assert np.linalg.norm(shift) > 0
        for name in ("door", "sensor_module", "printer_module", "machine_rear_frame"):
            assert np.allclose(varied.data.body(name).xpos - nominal.data.body(name).xpos, shift)
        for name in ("lab_room", "robot_pedestal", "door_stop", "pcb_harness", "ks_tools_10mm_extension"):
            assert np.allclose(varied.data.body(name).xpos, nominal.data.body(name).xpos)
        varied.reset("unlocked_open")
        nominal.reset("unlocked_open")
        assert np.allclose(
            varied.data.body("sensor_module").xpos - nominal.data.body("sensor_module").xpos, shift
        )
    finally:
        nominal.close()
        varied.close()


@pytest.mark.parametrize("pose", ["closed_locked", "unlocked_open"])
def test_physical_nut_tilt_lift_sequence_and_reset(pose):
    world = PhysicsWorld(pose=pose)
    mechanism = world.release_mechanism

    def run(action=None, *, count=5000, lift_force=0):
        for _ in range(count):
            world.data.qfrc_applied[:] = 0
            world.data.qfrc_applied[world.model.joint("pcb_lift").dofadr[0]] = lift_force
            world.step(world.model.opt.timestep, inspection_action=action)
            assert np.isfinite(world.data.qpos).all()
            assert not world.data.warning.number.any()
            if mechanism.stage == "detached":
                break

    try:
        assert np.isclose(mechanism.pivot_angle, np.pi / 4)
        run("pivot", count=300, lift_force=200)
        assert mechanism.stage == "nut_locked"
        assert abs(world.data.joint("pcb_pivot").qpos[0]) < .001
        assert abs(world.data.joint("pcb_lift").qpos[0]) < .001
        run("unscrew")
        assert mechanism.stage == "pivot_allowed"
        run("lift", count=300, lift_force=200)
        assert mechanism.stage == "pivot_allowed"
        assert abs(world.data.joint("pcb_lift").qpos[0]) < .001
        run("pivot")
        assert mechanism.stage == "lift_allowed"
        assert abs(world.data.joint("pcb_pivot").qpos[0] - np.pi / 4) < .003
        assert world.data.eq_active[world.model.equality("pcb_mount_weld").id]
        run("lift")
        assert mechanism.stage == "detached"
        assert world.data.joint("pcb_lift").qpos[0] >= mechanism.clearance
        assert not world.data.eq_active[world.model.equality("pcb_mount_weld").id]
        world.reset(pose)
        assert mechanism.stage == "nut_locked"
        assert world.data.eq_active[world.model.equality("pcb_mount_weld").id]
        assert not world.wrench.engaged
    finally:
        world.close()


def test_socket_mode_cannot_unscrew_without_grasp_and_engagement():
    world = PhysicsWorld(pose="unlocked_open")
    try:
        angle = float(world.data.joint("nut_unscrew").qpos[0])
        assert not world.wrench.grasp()
        with pytest.raises(ValueError, match="captured grasp and seated engagement"):
            world.step(robot_twist=True)
        assert world.data.joint("nut_unscrew").qpos[0] == angle
        assert world.release_mechanism.stage == "nut_locked"
        assert not world.data.qfrc_applied.any()
        assert not world.data.xfrc_applied.any()
    finally:
        world.close()
