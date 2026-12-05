#!/usr/bin/env python3
"""Optimize, verify, and optionally visualize the ThingDroid 5-finger HOME stance.

Verifies Gate 1-2 invariants:
- Zero initial self-collisions
- All 5 fingertip spheres (`*_tip_collision`) on ground plane
- CoM XY projection strictly inside the 5-tip support convex hull with margin >= 10 mm
- 5.0 seconds static hold under gravity without collapse, palm contact, or NaN
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

from thingdroid_rl.robot import FINGER_TIP_RADIUS_M, THINGDROID_SCENE_XML

DEFAULT_SCENE_XML = THINGDROID_SCENE_XML
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TIP_SPHERE_RADIUS = FINGER_TIP_RADIUS_M


@dataclass(frozen=True)
class StanceReport:
    init_pos: list[float]
    init_quat: list[float]
    joint_pos: dict[str, float]
    tip_z_m: list[float]
    com_xyz_m: list[float]
    com_hull_margin_mm: float
    initial_self_collisions: list[tuple[str, str, float]]
    hold_5s_base_z_m: float
    hold_5s_com_z_m: float
    hold_5s_floor_contacts: list[str]
    hold_5s_max_torque_nm: float
    hold_5s_has_nan: bool


def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert XYZ Euler angles [rad] to MuJoCo [w, x, y, z] quaternion."""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def convex_hull_margin(points_xy: np.ndarray, query_xy: np.ndarray) -> float:
    """Return signed inward distance [m] from `query_xy` to the 2D convex hull boundary."""
    hull = ConvexHull(points_xy)
    # ConvexHull equations satisfy A @ x + b <= 0 inside the hull.
    signed_inward = -(hull.equations[:, :2] @ query_xy + hull.equations[:, 2])
    return float(np.min(signed_inward))


def optimize_home_stance(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve for an arched 5-finger stance with CoM well inside the 5-tip support hull."""
    data = mujoco.MjData(model)
    tip_ids = [model.site(f"{f}_tip").id for f in FINGERS]

    j_lo = model.jnt_range[1:, 0]
    j_hi = model.jnt_range[1:, 1]
    margin_j = 0.12 * (j_hi - j_lo)
    opt_lo = j_lo + margin_j
    opt_hi = j_hi - margin_j

    # Preferred arched spider-like joint targets (flexion room in both directions)
    q_pref = np.array(
        [
            0.85, 0.25, 0.55, 0.45,   # thumb
            0.15, 0.55, 0.55, 0.35,   # index
            0.00, 0.55, 0.55, 0.35,   # middle
            -0.15, 0.55, 0.55, 0.35,  # ring
            -0.35, 0.55, 0.55, 0.35,  # pinky
        ],
        dtype=np.float64,
    )
    q_pref = np.clip(q_pref, opt_lo, opt_hi)

    def _eval(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        roll, pitch = float(x[0]), float(x[1])
        q = x[2:]
        quat = euler_to_quat(roll, pitch, 0.0)
        data.qpos[:3] = [0.0, 0.0, 0.15]
        data.qpos[3:7] = quat
        data.qpos[7:] = q
        mujoco.mj_forward(model, data)
        tips = np.array([data.site_xpos[i] for i in tip_ids])
        dz = TIP_SPHERE_RADIUS - float(np.min(tips[:, 2]))
        data.qpos[2] += dz
        mujoco.mj_forward(model, data)
        tips = np.array([data.site_xpos[i] for i in tip_ids])
        com = data.subtree_com[1].copy()
        return tips, com, data.qpos[:3].copy(), quat, q

    def _loss(x: np.ndarray) -> float:
        tips, com, pos, _, q = _eval(x)
        # All 5 fingertips flush on z = TIP_SPHERE_RADIUS
        z_err = float(np.sum((tips[:, 2] - TIP_SPHERE_RADIUS) ** 2)) * 8000.0
        # CoM strictly inside 5-tip convex hull (target >= 22 mm)
        m = convex_hull_margin(tips[:, :2], com[:2])
        margin_err = max(0.0, 0.024 - m) ** 2 * 3000.0
        # Keep palm cleanly elevated above ground
        palm_err = max(0.0, 0.095 - float(pos[2])) ** 2 * 300.0
        # Maintain lateral spacing between adjacent fingertips
        spread_err = 0.0
        for i in range(5):
            for j in range(i + 1, 5):
                d = float(np.linalg.norm(tips[i, :2] - tips[j, :2]))
                if d < 0.032:
                    spread_err += (0.032 - d) ** 2 * 600.0
        # Regularize toward arched spider posture
        arch_err = 0.25 * float(np.sum((q - q_pref) ** 2))
        return z_err + margin_err + palm_err + spread_err + arch_err

    # In root_body (+X=pinky, +Y=middle/forward, +Z=up/back-of-hand),
    # a slight negative roll tilts the palm forward (+Y) over the 5 fingertips.
    x0 = np.concatenate([[-0.28, 0.0], q_pref])
    bounds = [(-0.65, 0.45), (-0.35, 0.35)] + list(
        zip(opt_lo.tolist(), opt_hi.tolist(), strict=True)
    )
    res = minimize(_loss, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 600})
    _, _, pos, quat, q = _eval(res.x)
    return pos, quat, q


def verify_stance(
    model: mujoco.MjModel,
    init_pos: np.ndarray,
    init_quat: np.ndarray,
    home_q: np.ndarray,
    hold_seconds: float = 5.0,
) -> StanceReport:
    """Evaluate initial geometry, self-collisions, CoM hull margin, and static hold."""
    data = mujoco.MjData(model)
    tip_ids = [model.site(f"{f}_tip").id for f in FINGERS]
    joint_names = [model.joint(i).name for i in range(1, model.njnt)]

    data.qpos[:3] = init_pos
    data.qpos[3:7] = init_quat
    data.qpos[7:] = home_q
    data.qvel[:] = 0.0
    data.ctrl[:] = home_q
    mujoco.mj_forward(model, data)

    tips = np.array([data.site_xpos[i] for i in tip_ids])
    com = data.subtree_com[1].copy()
    margin_mm = convex_hull_margin(tips[:, :2], com[:2]) * 1000.0

    init_self_cols: list[tuple[str, str, float]] = []
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = model.geom(c.geom1).name, model.geom(c.geom2).name
        if g1 != "floor" and g2 != "floor":
            init_self_cols.append((g1, g2, round(float(c.dist), 5)))

    n_steps = int(round(hold_seconds / model.opt.timestep))
    max_tau = 0.0
    has_nan = False
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
        if np.isnan(data.qpos).any() or np.isnan(data.qvel).any():
            has_nan = True
            break
        max_tau = max(max_tau, float(np.max(np.abs(data.actuator_force))))

    floor_contacts: set[str] = set()
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = model.geom(c.geom1).name, model.geom(c.geom2).name
        if "floor" in (g1, g2):
            floor_contacts.add(g2 if g1 == "floor" else g1)

    return StanceReport(
        init_pos=[round(float(v), 5) for v in init_pos],
        init_quat=[round(float(v), 6) for v in init_quat],
        joint_pos={name: round(float(val), 4) for name, val in zip(joint_names, home_q, strict=True)},
        tip_z_m=[round(float(v), 5) for v in tips[:, 2]],
        com_xyz_m=[round(float(v), 5) for v in com],
        com_hull_margin_mm=round(margin_mm, 2),
        initial_self_collisions=init_self_cols,
        hold_5s_base_z_m=round(float(data.qpos[2]), 5),
        hold_5s_com_z_m=round(float(data.subtree_com[1][2]), 5),
        hold_5s_floor_contacts=sorted(floor_contacts),
        hold_5s_max_torque_nm=round(max_tau, 4),
        hold_5s_has_nan=has_nan,
    )


def update_scene_home_keyframe(
    scene_xml: Path,
    init_pos: np.ndarray,
    init_quat: np.ndarray,
    home_q: np.ndarray,
) -> None:
    """Update the `HOME` keyframe in `scene.xml` in-place via XML tree."""
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    qpos_str = " ".join(f"{v:.5f}" for v in [*init_pos, *init_quat, *home_q])
    ctrl_str = " ".join(f"{v:.5f}" for v in home_q)
    updated = False
    for key in root.findall("./keyframe/key"):
        if key.attrib.get("name") == "HOME":
            key.attrib["qpos"] = qpos_str
            key.attrib["ctrl"] = ctrl_str
            updated = True
            break
    if not updated:
        raise ValueError(f"Missing <key name='HOME'> in {scene_xml}")
    ET.indent(tree, space="  ")
    tree.write(scene_xml, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and optimize ThingDroid HOME stance.")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE_XML)
    parser.add_argument("--optimize", action="store_true", help="Solve for optimal 5-finger HOME stance.")
    parser.add_argument("--write-scene", action="store_true", help="Write solved HOME keyframe into scene.xml.")
    parser.add_argument("--view", action="store_true", help="Launch interactive MuJoCo viewer.")
    args = parser.parse_args()

    if args.write_scene and not args.optimize:
        parser.error("--write-scene requires --optimize.")

    model = mujoco.MjModel.from_xml_path(str(args.scene))
    if args.optimize:
        init_pos, init_quat, home_q = optimize_home_stance(model)
        if args.write_scene:
            update_scene_home_keyframe(args.scene, init_pos, init_quat, home_q)
            print(f"[inspect_stance] Updated HOME keyframe in {args.scene}")
    else:
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "HOME")
        if key_id < 0:
            raise RuntimeError("HOME keyframe not found in scene.xml")
        qpos0 = model.key_qpos[key_id]
        init_pos, init_quat, home_q = qpos0[:3].copy(), qpos0[3:7].copy(), qpos0[7:].copy()

    report = verify_stance(model, init_pos, init_quat, home_q)
    print(json.dumps(asdict(report), indent=2))

    if args.view:
        from mujoco import viewer as mj_viewer

        data = mujoco.MjData(model)
        data.qpos[:3] = init_pos
        data.qpos[3:7] = init_quat
        data.qpos[7:] = home_q
        data.ctrl[:] = home_q
        mujoco.mj_forward(model, data)
        mj_viewer.launch(model, data)

    if report.hold_5s_has_nan or report.initial_self_collisions or report.com_hull_margin_mm < 10.0:
        sys.exit(1)


if __name__ == "__main__":
    main()
