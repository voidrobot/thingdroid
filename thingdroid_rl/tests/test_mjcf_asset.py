"""Verification Gate 1-2 tests for the converted Allegro Hand V6 MJCF asset and HOME_FRAME sync."""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from thingdroid_rl.robot import (
    FINGER_TIP_RADIUS_M,
    HOME_FRAME,
    NOMINAL_TOTAL_MASS_KG,
    THINGDROID_RIGHT_XML,
    THINGDROID_SCENE_XML,
)

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _convex_hull_margin(points_xy: np.ndarray, query_xy: np.ndarray) -> float:
    hull = ConvexHull(points_xy)
    return float(np.min(-(hull.equations[:, :2] @ query_xy + hull.equations[:, 2])))


def test_mjcf_topology_and_mass() -> None:
    assert THINGDROID_RIGHT_XML.exists(), f"Missing robot MJCF: {THINGDROID_RIGHT_XML}"
    assert THINGDROID_SCENE_XML.exists(), f"Missing scene MJCF: {THINGDROID_SCENE_XML}"

    model = mujoco.MjModel.from_xml_path(str(THINGDROID_RIGHT_XML))
    assert model.nbody == 22, f"Expected 21 robot bodies (+world), got {model.nbody - 1}"

    hinge_joints = [
        model.joint(i).name
        for i in range(model.njnt)
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    free_joints = [
        model.joint(i).name
        for i in range(model.njnt)
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE
    ]
    assert len(free_joints) == 1
    assert len(hinge_joints) == 20

    total_mass = float(np.sum(model.body_mass))
    assert abs(total_mass - NOMINAL_TOTAL_MASS_KG) / NOMINAL_TOTAL_MASS_KG <= 0.01, (
        f"Total mass {total_mass:.4f} kg deviates >1% from {NOMINAL_TOTAL_MASS_KG:.4f} kg"
    )

    site_names = {model.site(i).name for i in range(model.nsite)}
    for expected_site in ("imu", *(f"{f}_tip" for f in FINGERS)):
        assert expected_site in site_names, f"Missing site: {expected_site}"

    sensor_names = {model.sensor(i).name for i in range(model.nsensor)}
    for expected_sensor in ("orientation", "imu_ang_vel", "imu_lin_vel", "imu_accel", "root_angmom"):
        assert expected_sensor in sensor_names, f"Missing sensor: {expected_sensor}"

    geom_names = {model.geom(i).name for i in range(model.ngeom)}
    for f in FINGERS:
        assert f"{f}_tip_collision" in geom_names, f"Missing fingertip collision geom: {f}_tip_collision"


def test_scene_home_keyframe_matches_home_frame_ssot() -> None:
    model = mujoco.MjModel.from_xml_path(str(THINGDROID_SCENE_XML))
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "HOME")
    assert key_id >= 0, "HOME keyframe missing from scene.xml"

    qpos = model.key_qpos[key_id]
    joint_names = [f"joint{f}{j}" for f in range(5) for j in range(4)]
    expected_q = np.array([HOME_FRAME.joint_pos[n] for n in joint_names], dtype=np.float64)
    assert np.allclose(qpos[:3], HOME_FRAME.pos, atol=1e-4)
    assert np.allclose(qpos[3:7], HOME_FRAME.rot, atol=1e-4)
    assert np.allclose(qpos[7:], expected_q, atol=1e-4)


def test_home_stance_no_self_collision_and_com_margin() -> None:
    model = mujoco.MjModel.from_xml_path(str(THINGDROID_SCENE_XML))
    data = mujoco.MjData(model)

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "HOME")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    self_cols = []
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = model.geom(c.geom1).name, model.geom(c.geom2).name
        if g1 != "floor" and g2 != "floor":
            self_cols.append((g1, g2, float(c.dist)))
    assert self_cols == [], f"Unexpected initial self-collisions: {self_cols}"

    tip_ids = [model.site(f"{f}_tip").id for f in FINGERS]
    tips = np.array([data.site_xpos[i] for i in tip_ids])
    # Fore-aft split HOME_FRAME keeps 4 tips within 1 mm and pinky within ~6 mm of floor
    assert np.all(np.abs(tips[:, 2] - FINGER_TIP_RADIUS_M) < 0.008), f"Tips not flush: {tips[:, 2]}"

    com_xy = data.subtree_com[1][:2]
    margin_m = _convex_hull_margin(tips[:, :2], com_xy)
    assert margin_m >= 0.010, f"CoM convex hull margin {margin_m * 1000:.2f} mm < 10 mm"


def test_home_stance_5s_static_hold() -> None:
    model = mujoco.MjModel.from_xml_path(str(THINGDROID_SCENE_XML))
    data = mujoco.MjData(model)

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "HOME")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    init_base_z = float(data.qpos[2])

    n_steps = int(round(5.0 / model.opt.timestep))
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
        assert not np.isnan(data.qpos).any(), "NaN in qpos during 5s static hold"
        assert not np.isnan(data.qvel).any(), "NaN in qvel during 5s static hold"

    assert abs(float(data.qpos[2]) - init_base_z) < 0.020, (
        f"Base sagged too much: init={init_base_z:.4f}, end={float(data.qpos[2]):.4f}"
    )
    floor_contacts = set()
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = model.geom(c.geom1).name, model.geom(c.geom2).name
        if "floor" in (g1, g2):
            floor_contacts.add(g2 if g1 == "floor" else g1)
    assert "palm_collision" not in floor_contacts
    assert len(floor_contacts) >= 3, f"Expected stable fingertip contacts, got {floor_contacts}"
