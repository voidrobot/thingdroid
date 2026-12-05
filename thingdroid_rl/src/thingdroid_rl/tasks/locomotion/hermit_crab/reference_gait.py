"""Kinematic reference gait generator for hermit-crab 5-finger sequential wave locomotion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from thingdroid_rl.robot import (
    FINGER_TIP_RADIUS_M,
    FINGER_TIP_SITES,
    HOME_FRAME,
    THINGDROID_RIGHT_XML,
)

# 5-finger sequential wave gait: 4 fingers always in stance, 1 finger in swing.
# Order matches FINGER_TIP_SITES: (thumb, index, middle, ring, pinky).
DEFAULT_WAVE_OFFSETS: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)
DEFAULT_WAVE_DUTY: float = 0.78

# Fore-aft split 5-finger stance around CoM (~(-15, +63) mm) on floor z=FINGER_TIP_RADIUS_M:
_STANCE_TIP_CENTER_XY = np.array(
    [
        [-0.064, 0.018],  # thumb_tip
        [-0.062, 0.052],  # index_tip (aft-left support)
        [-0.030, 0.116],  # middle_tip (fore-center support)
        [+0.022, 0.082],  # ring_tip (fore-right support)
        [+0.048, 0.042],  # pinky_tip (aft-right support)
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class ReferenceGaitMetrics:
    """Kinematic and static-balance metrics for a generated reference gait trajectory."""

    max_tip_pos_err_mm: float
    min_knuckle_z_m: float
    peak_tip_clearance_mm: tuple[float, ...]
    min_stance_com_margin_mm: float
    self_collision_frames: int


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_from_rx_ry(rx: float, ry: float) -> np.ndarray:
    qx = np.array([math.cos(rx / 2.0), math.sin(rx / 2.0), 0.0, 0.0], dtype=np.float64)
    qy = np.array([math.cos(ry / 2.0), 0.0, math.sin(ry / 2.0), 0.0], dtype=np.float64)
    q = _quat_mul(qy, qx)
    return q / np.linalg.norm(q)


def _point_in_hull_margin_mm(pt: np.ndarray, pts: np.ndarray) -> float:
    """Signed distance (mm) from 2D `pt` to convex hull of `pts` (+ inside, - outside)."""
    if len(pts) < 3:
        return -999.0
    hull = ConvexHull(pts)
    signed = -(hull.equations[:, :2] @ pt + hull.equations[:, 2])
    return float(np.min(signed) * 1000.0)


def _compute_phase_targets(
    phi: float,
    stance_tip_center: np.ndarray,
    tip_centroid_xy: np.ndarray,
    away_dirs: np.ndarray,
    *,
    stride_x: float,
    stride_y: float,
    yaw_stride_rad: float,
    lift_height: float,
    duty_factor: float,
    phase_offsets: tuple[float, ...],
    weight_shift_xy: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute desired 5-fingertip XYZ targets, root XY weight shift, and stance mask."""
    targets = stance_tip_center.copy()
    shift_xy = np.zeros(2, dtype=np.float64)
    stance_mask = np.ones(5, dtype=bool)

    for f in range(5):
        lphi = (phi + phase_offsets[f]) % 1.0
        if lphi < duty_factor:
            u = lphi / duty_factor
            frac = 0.5 - u
            dz = 0.0
        else:
            stance_mask[f] = False
            s = (lphi - duty_factor) / max(1.0 - duty_factor, 1e-6)
            frac = s - 0.5
            w_sin = math.sin(math.pi * s)
            dz = (lift_height * 1.25 if f == 0 else lift_height) * w_sin
            scale = 1.6 if f == 0 else 0.8
            shift_xy[0] += weight_shift_xy[0] * scale * w_sin * away_dirs[f, 0]
            shift_xy[1] += weight_shift_xy[1] * scale * w_sin * away_dirs[f, 1]
        targets[f, 0] += stride_x * frac
        targets[f, 1] += stride_y * frac
        if abs(yaw_stride_rad) > 1e-6:
            theta = yaw_stride_rad * frac
            rx = targets[f, 0] - tip_centroid_xy[0]
            ry = targets[f, 1] - tip_centroid_xy[1]
            c_th, s_th = math.cos(theta), math.sin(theta)
            targets[f, 0] = tip_centroid_xy[0] + rx * c_th - ry * s_th
            targets[f, 1] = tip_centroid_xy[1] + rx * s_th + ry * c_th
        targets[f, 2] += dz

    return targets, shift_xy, stance_mask


def _solve_frame_dls_ik(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    q_cur: np.ndarray,
    q_home: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    targets: np.ndarray,
    qpos_adrs: list[int],
    dof_adrs: list[int],
    tip_site_ids: list[int],
    jacp: np.ndarray,
    jacr: np.ndarray,
    *,
    damping: float = 1e-3,
    reg_home: float = 0.04,
    max_iters: int = 30,
    tol_m: float = 2e-4,
) -> np.ndarray:
    """Solve per-finger Damped Least-Squares IK with null-space regularization toward `q_home`."""
    eye3 = damping * np.eye(3)
    eye4 = np.eye(4)
    for _ in range(max_iters):
        for adr, val in zip(qpos_adrs, q_cur, strict=True):
            d.qpos[adr] = val
        mujoco.mj_forward(m, d)
        max_step_err = 0.0
        for f in range(5):
            sid = tip_site_ids[f]
            err = targets[f] - d.site_xpos[sid]
            max_step_err = max(max_step_err, float(np.linalg.norm(err)))
            mujoco.mj_jacSite(m, d, jacp, jacr, sid)
            f_slice = slice(4 * f, 4 * f + 4)
            J = jacp[:, dof_adrs[f_slice]]
            J_pinv = J.T @ np.linalg.inv(J @ J.T + eye3)
            null_proj = eye4 - J_pinv @ J
            dq = J_pinv @ err + reg_home * (null_proj @ (q_home[f_slice] - q_cur[f_slice]))
            q_cur[f_slice] = np.clip(q_cur[f_slice] + 0.6 * dq, q_lo[f_slice], q_hi[f_slice])
        if max_step_err < tol_m:
            break
    return q_cur


def _solve_5finger_wave_ik(
    num_phases: int = 64,
    stride_x: float = 0.0,
    stride_y: float = 0.024,
    yaw_stride_rad: float = 0.0,
    lift_height: float = 0.025,
    duty_factor: float = DEFAULT_WAVE_DUTY,
    phase_offsets: tuple[float, ...] = DEFAULT_WAVE_OFFSETS,
    base_pitch_deg: float = -24.0,
    base_roll_deg: float = 8.0,
    base_z: float = 0.145,
    weight_shift_xy: tuple[float, float] = (0.008, 0.008),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ReferenceGaitMetrics]:
    """Generate a statically balanced 5-finger wave reference gait via MuJoCo IK."""
    m = mujoco.MjModel.from_xml_path(str(THINGDROID_RIGHT_XML))
    d = mujoco.MjData(m)

    joint_names = [f"joint{f}{j}" for f in range(5) for j in range(4)]
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
    qpos_adrs = [int(m.jnt_qposadr[jid]) for jid in jids]
    dof_adrs = [int(m.jnt_dofadr[jid]) for jid in jids]
    q_home = np.array([HOME_FRAME.joint_pos[n] for n in joint_names], dtype=np.float64)
    q_lo = np.array([m.jnt_range[jid][0] + 0.02 for jid in jids], dtype=np.float64)
    q_hi = np.array([m.jnt_range[jid][1] - 0.02 for jid in jids], dtype=np.float64)

    tip_site_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in FINGER_TIP_SITES]
    stance_tip_center = np.column_stack(
        (_STANCE_TIP_CENTER_XY, np.full(5, FINGER_TIP_RADIUS_M, dtype=np.float64))
    )

    base_pos_nom = np.array([0.0, 0.0, base_z], dtype=np.float64)
    base_quat_nom = _quat_from_rx_ry(math.radians(base_pitch_deg), math.radians(base_roll_deg))

    tip_centroid_xy = stance_tip_center[:, :2].mean(axis=0)
    away_dirs = np.zeros((5, 2), dtype=np.float64)
    for f in range(5):
        v = tip_centroid_xy - stance_tip_center[f, :2]
        away_dirs[f] = v / max(float(np.linalg.norm(v)), 1e-6)

    knuckle_body_ids = [
        i
        for i in range(m.nbody)
        if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "").endswith(("_1", "_2", "_3"))
    ]

    q_traj = np.zeros((num_phases, 20), dtype=np.float64)
    root_pos_traj = np.zeros((num_phases, 3), dtype=np.float64)
    max_err_m = 0.0
    min_knk_z = 999.0
    min_margin_mm = 999.0
    peak_clear_m = np.zeros(5, dtype=np.float64)
    self_coll_frames = 0

    jacp = np.zeros((3, m.nv), dtype=np.float64)
    jacr = np.zeros((3, m.nv), dtype=np.float64)

    q_cur = q_home.copy()
    for pass_idx in range(2):
        for p_idx in range(num_phases):
            phi = p_idx / float(num_phases)
            targets, shift_xy, stance_mask = _compute_phase_targets(
                phi,
                stance_tip_center,
                tip_centroid_xy,
                away_dirs,
                stride_x=stride_x,
                stride_y=stride_y,
                yaw_stride_rad=yaw_stride_rad,
                lift_height=lift_height,
                duty_factor=duty_factor,
                phase_offsets=phase_offsets,
                weight_shift_xy=weight_shift_xy,
            )
            cur_root_pos = base_pos_nom.copy()
            cur_root_pos[:2] += shift_xy
            d.qpos[:3] = cur_root_pos
            d.qpos[3:7] = base_quat_nom

            q_cur = _solve_frame_dls_ik(
                m, d, q_cur, q_home, q_lo, q_hi, targets, qpos_adrs, dof_adrs, tip_site_ids, jacp, jacr
            )

            if pass_idx == 1:
                for adr, val in zip(qpos_adrs, q_cur, strict=True):
                    d.qpos[adr] = val
                mujoco.mj_forward(m, d)
                q_traj[p_idx] = q_cur
                root_pos_traj[p_idx] = cur_root_pos
                for f, sid in enumerate(tip_site_ids):
                    max_err_m = max(max_err_m, float(np.linalg.norm(targets[f] - d.site_xpos[sid])))
                    peak_clear_m[f] = max(peak_clear_m[f], float(d.site_xpos[sid, 2] - FINGER_TIP_RADIUS_M))
                for bid in knuckle_body_ids:
                    min_knk_z = min(min_knk_z, float(d.xpos[bid, 2]))

                stance_pts = np.array([d.site_xpos[tip_site_ids[f], :2] for f in range(5) if stance_mask[f]])
                com_xy = d.subtree_com[1, :2]
                min_margin_mm = min(min_margin_mm, _point_in_hull_margin_mm(com_xy, stance_pts))

                for c_idx in range(d.ncon):
                    con = d.contact[c_idx]
                    if m.geom_bodyid[con.geom1] > 0 and m.geom_bodyid[con.geom2] > 0:
                        self_coll_frames += 1
                        break

    metrics = ReferenceGaitMetrics(
        max_tip_pos_err_mm=round(max_err_m * 1000.0, 3),
        min_knuckle_z_m=round(min_knk_z, 4),
        peak_tip_clearance_mm=tuple(round(float(x * 1000.0), 1) for x in peak_clear_m),
        min_stance_com_margin_mm=round(min_margin_mm, 2),
        self_collision_frames=self_coll_frames,
    )
    return (
        q_traj.astype(np.float32),
        root_pos_traj[0].astype(np.float64),
        base_quat_nom.astype(np.float64),
        metrics,
    )


@lru_cache(maxsize=8)
def get_forward_reference_gait(
    num_phases: int = 64,
    stride_y: float = 0.024,
    lift_height: float = 0.025,
    duty_factor: float = DEFAULT_WAVE_DUTY,
    phase_offsets: tuple[float, ...] = DEFAULT_WAVE_OFFSETS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ReferenceGaitMetrics]:
    """Cached CoM-balanced forward (+Y) 5-finger wave reference joint trajectory."""
    return _solve_5finger_wave_ik(
        num_phases=num_phases,
        stride_x=0.0,
        stride_y=stride_y,
        yaw_stride_rad=0.0,
        lift_height=lift_height,
        duty_factor=duty_factor,
        phase_offsets=phase_offsets,
    )


@lru_cache(maxsize=8)
def get_turn_reference_gait(
    yaw_stride_rad: float = 0.24,
    num_phases: int = 64,
    lift_height: float = 0.025,
    duty_factor: float = DEFAULT_WAVE_DUTY,
    phase_offsets: tuple[float, ...] = DEFAULT_WAVE_OFFSETS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ReferenceGaitMetrics]:
    """Cached CoM-balanced in-place yaw turn (+Z if `yaw_stride_rad > 0`, -Z if `< 0`) trajectory."""
    return _solve_5finger_wave_ik(
        num_phases=num_phases,
        stride_x=0.0,
        stride_y=0.0,
        yaw_stride_rad=yaw_stride_rad,
        lift_height=lift_height,
        duty_factor=duty_factor,
        phase_offsets=phase_offsets,
    )
