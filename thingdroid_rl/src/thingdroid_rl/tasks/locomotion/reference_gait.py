"""Unified kinematic DLS-IK reference gait generator for all 5-finger ThingDroid profiles."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from thingdroid_rl.robot import (
    FINGER_TIP_RADIUS_M,
    FINGER_TIP_SITES,
    THINGDROID_RIGHT_XML,
)
from thingdroid_rl.tasks.locomotion.profiles import (
    CRAB_PROFILE,
    HERMIT_CRAB_PROFILE,
    SPIDER_PROFILE,
    LocomotionProfile,
)

GaitDirection = Literal["forward", "backward", "crab_pos", "crab_neg", "turn_pos", "turn_neg"]
GAIT_DIRECTIONS: tuple[GaitDirection, ...] = (
    "forward",
    "backward",
    "crab_pos",
    "crab_neg",
    "turn_pos",
    "turn_neg",
)


@dataclass(frozen=True)
class ReferenceGaitMetrics:
    """Kinematic and static-balance metrics for a generated reference gait trajectory."""

    max_tip_pos_err_mm: float
    min_knuckle_z_m: float
    peak_tip_clearance_mm: tuple[float, ...]
    min_stance_com_margin_mm: float
    self_collision_frames: int


_IK_CACHE: dict[
    tuple[str, GaitDirection, int, float, float, float, float, tuple[float, ...]],
    tuple[np.ndarray, np.ndarray, np.ndarray, ReferenceGaitMetrics],
] = {}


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


def compute_phase_targets(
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
    finger_stride_x_delta: np.ndarray | None = None,
    finger_stride_y_delta: np.ndarray | None = None,
    finger_lift_delta: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute desired 5-fingertip XYZ targets, root XY weight shift, and stance mask."""
    targets = stance_tip_center.copy()
    shift_xy = np.zeros(2, dtype=np.float64)
    stance_mask = np.ones(5, dtype=bool)

    for f in range(5):
        lphi = (phi + phase_offsets[f]) % 1.0
        lh_f = lift_height + (0.0 if finger_lift_delta is None else float(finger_lift_delta[f]))
        lh_f = max(0.008, lh_f)
        if lphi < duty_factor:
            u = lphi / duty_factor
            frac = 0.5 - u
            dz = 0.0
        else:
            stance_mask[f] = False
            s = (lphi - duty_factor) / max(1.0 - duty_factor, 1e-6)
            frac = s - 0.5
            w_sin = math.sin(math.pi * s)
            dz = (lh_f * 1.25 if f == 0 else lh_f) * w_sin
            scale = 1.6 if f == 0 else 0.8
            shift_xy[0] += weight_shift_xy[0] * scale * w_sin * away_dirs[f, 0]
            shift_xy[1] += weight_shift_xy[1] * scale * w_sin * away_dirs[f, 1]
        sx_f = stride_x + (0.0 if finger_stride_x_delta is None else float(finger_stride_x_delta[f]))
        sy_f = stride_y + (0.0 if finger_stride_y_delta is None else float(finger_stride_y_delta[f]))
        targets[f, 0] += sx_f * frac
        targets[f, 1] += sy_f * frac
        if abs(yaw_stride_rad) > 1e-6:
            theta = yaw_stride_rad * frac
            rx = targets[f, 0] - tip_centroid_xy[0]
            ry = targets[f, 1] - tip_centroid_xy[1]
            c_th, s_th = math.cos(theta), math.sin(theta)
            targets[f, 0] = tip_centroid_xy[0] + rx * c_th - ry * s_th
            targets[f, 1] = tip_centroid_xy[1] + rx * s_th + ry * c_th
        targets[f, 2] += dz

    return targets, shift_xy, stance_mask


def solve_frame_dls_ik(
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
    profile: LocomotionProfile,
    *,
    num_phases: int,
    stride_x: float,
    stride_y: float,
    yaw_stride_rad: float,
    lift_height: float,
    duty_factor: float,
    phase_offsets: tuple[float, ...],
    finger_stride_x_delta: np.ndarray | None = None,
    finger_stride_y_delta: np.ndarray | None = None,
    finger_lift_delta: np.ndarray | None = None,
    base_pitch_delta_deg: float = 0.0,
    base_roll_delta_deg: float = 0.0,
    mj_model: mujoco.MjModel | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ReferenceGaitMetrics]:
    """Generate a statically balanced 5-finger wave reference gait via MuJoCo DLS-IK."""
    m = mujoco.MjModel.from_xml_path(str(THINGDROID_RIGHT_XML)) if mj_model is None else mj_model
    d = mujoco.MjData(m)

    joint_names = [f"joint{f}{j}" for f in range(5) for j in range(4)]
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
    qpos_adrs = [int(m.jnt_qposadr[jid]) for jid in jids]
    dof_adrs = [int(m.jnt_dofadr[jid]) for jid in jids]
    q_home = np.array([profile.home_frame.joint_pos[n] for n in joint_names], dtype=np.float64)
    q_lo = np.array([m.jnt_range[jid][0] + 0.02 for jid in jids], dtype=np.float64)
    q_hi = np.array([m.jnt_range[jid][1] - 0.02 for jid in jids], dtype=np.float64)

    tip_site_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in FINGER_TIP_SITES]
    stance_tip_center = np.column_stack(
        (
            np.asarray(profile.stance_tip_center_xy, dtype=np.float64),
            np.full(5, FINGER_TIP_RADIUS_M, dtype=np.float64),
        )
    )

    base_pos_nom = np.array([0.0, 0.0, profile.base_z], dtype=np.float64)
    base_quat_nom = _quat_from_rx_ry(
        math.radians(profile.base_pitch_deg + base_pitch_delta_deg),
        math.radians(profile.base_roll_deg + base_roll_delta_deg),
    )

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
            targets, shift_xy, stance_mask = compute_phase_targets(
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
                weight_shift_xy=profile.weight_shift_xy,
                finger_stride_x_delta=finger_stride_x_delta,
                finger_stride_y_delta=finger_stride_y_delta,
                finger_lift_delta=finger_lift_delta,
            )
            cur_root_pos = base_pos_nom.copy()
            cur_root_pos[:2] += shift_xy
            d.qpos[:3] = cur_root_pos
            d.qpos[3:7] = base_quat_nom

            q_cur = solve_frame_dls_ik(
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


def get_reference_gait(
    profile: LocomotionProfile,
    direction: GaitDirection = "forward",
    *,
    num_phases: int = 64,
    stride: float | None = None,
    yaw_stride_rad: float | None = None,
    lift_height: float | None = None,
    duty_factor: float | None = None,
    phase_offsets: tuple[float, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ReferenceGaitMetrics]:
    """Cached 6-direction DLS-IK reference gait trajectory for any `LocomotionProfile`."""
    s = profile.stride if stride is None else stride
    ys = profile.yaw_stride_rad if yaw_stride_rad is None else yaw_stride_rad
    lh = profile.lift_height if lift_height is None else lift_height
    df = profile.wave_duty if duty_factor is None else duty_factor
    po = profile.wave_offsets if phase_offsets is None else phase_offsets

    key = (profile.name, direction, num_phases, s, ys, lh, df, po)
    cached = _IK_CACHE.get(key)
    if cached is not None:
        return cached

    dispatch: dict[GaitDirection, tuple[float, float, float]] = {
        "forward": (0.0, +s, 0.0),
        "backward": (0.0, -s, 0.0),
        "crab_pos": (+s, 0.0, 0.0),
        "crab_neg": (-s, 0.0, 0.0),
        "turn_pos": (0.0, 0.0, +abs(ys)),
        "turn_neg": (0.0, 0.0, -abs(ys)),
    }
    if direction not in dispatch:
        raise ValueError(f"Unknown gait direction: {direction!r}")
    sx, sy, yaw = dispatch[direction]
    q_traj, init_pos, init_quat, metrics = _solve_5finger_wave_ik(
        profile,
        num_phases=num_phases,
        stride_x=sx,
        stride_y=sy,
        yaw_stride_rad=yaw,
        lift_height=lh,
        duty_factor=df,
        phase_offsets=po,
    )
    q_traj.setflags(write=False)
    init_pos.setflags(write=False)
    init_quat.setflags(write=False)
    result = (q_traj, init_pos, init_quat, metrics)
    _IK_CACHE[key] = result
    return result


def get_hermit_crab_reference_gait(
    direction: GaitDirection = "forward",
    *,
    num_phases: int = 64,
    stride: float | None = None,
    yaw_stride_rad: float | None = None,
    lift_height: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ReferenceGaitMetrics]:
    """Cached reference gait trajectory for `HERMIT_CRAB_PROFILE`."""
    return get_reference_gait(
        HERMIT_CRAB_PROFILE,
        direction,
        num_phases=num_phases,
        stride=stride,
        yaw_stride_rad=yaw_stride_rad,
        lift_height=lift_height,
    )


def get_spider_reference_gait(
    direction: GaitDirection = "forward",
    *,
    num_phases: int = 64,
    stride: float | None = None,
    yaw_stride_rad: float | None = None,
    lift_height: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ReferenceGaitMetrics]:
    """Cached 6-direction reference gait trajectory for `SPIDER_PROFILE`."""
    return get_reference_gait(
        SPIDER_PROFILE,
        direction,
        num_phases=num_phases,
        stride=stride,
        yaw_stride_rad=yaw_stride_rad,
        lift_height=lift_height,
    )


def get_crab_reference_gait(
    direction: GaitDirection = "forward",
    *,
    num_phases: int = 64,
    stride: float | None = None,
    yaw_stride_rad: float | None = None,
    lift_height: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ReferenceGaitMetrics]:
    """Cached 6-direction reference gait trajectory for `CRAB_PROFILE`."""
    return get_reference_gait(
        CRAB_PROFILE,
        direction,
        num_phases=num_phases,
        stride=stride,
        yaw_stride_rad=yaw_stride_rad,
        lift_height=lift_height,
    )


CEM_PARAM_DIM = 22


def solve_parameterized_wave_ik(
    profile: LocomotionProfile,
    direction: GaitDirection,
    theta: np.ndarray,
    *,
    num_phases: int = 64,
    stride: float | None = None,
    yaw_stride_rad: float | None = None,
    lift_height: float | None = None,
    mj_model: mujoco.MjModel | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ReferenceGaitMetrics]:
    """Solve 5-finger DLS-IK with 22D CEM foot-trajectory correction parameters.

    `theta` layout (22D):
      - `theta[0:5]`  : per-finger X stride delta (m)
      - `theta[5:10]` : per-finger Y stride delta (m)
      - `theta[10:15]`: per-finger swing lift delta (m)
      - `theta[15:20]`: per-finger phase offset delta
      - `theta[20]`   : base pitch delta (deg)
      - `theta[21]`   : base roll delta (deg)
    When `theta` is all zeros, produces the exact baseline `get_reference_gait` trajectory.
    """
    if theta.shape != (CEM_PARAM_DIM,):
        raise ValueError(f"Expected 22D CEM parameter vector, got shape {theta.shape}")
    s = profile.stride if stride is None else stride
    ys = profile.yaw_stride_rad if yaw_stride_rad is None else yaw_stride_rad
    lh = profile.lift_height if lift_height is None else lift_height

    dispatch: dict[GaitDirection, tuple[float, float, float]] = {
        "forward": (0.0, +s, 0.0),
        "backward": (0.0, -s, 0.0),
        "crab_pos": (+s, 0.0, 0.0),
        "crab_neg": (-s, 0.0, 0.0),
        "turn_pos": (0.0, 0.0, +abs(ys)),
        "turn_neg": (0.0, 0.0, -abs(ys)),
    }
    if direction not in dispatch:
        raise ValueError(f"Unknown gait direction: {direction!r}")
    sx, sy, yaw = dispatch[direction]
    phase_offsets = tuple(
        (float(base_po) + float(d_po)) % 1.0
        for base_po, d_po in zip(profile.wave_offsets, theta[15:20], strict=True)
    )
    return _solve_5finger_wave_ik(
        profile,
        num_phases=num_phases,
        stride_x=sx,
        stride_y=sy,
        yaw_stride_rad=yaw,
        lift_height=lh,
        duty_factor=profile.wave_duty,
        phase_offsets=phase_offsets,
        finger_stride_x_delta=theta[0:5],
        finger_stride_y_delta=theta[5:10],
        finger_lift_delta=theta[10:15],
        base_pitch_delta_deg=float(theta[20]),
        base_roll_delta_deg=float(theta[21]),
        mj_model=mj_model,
    )


def load_cem_reference_gait(
    profile: LocomotionProfile,
    direction: GaitDirection,
    *,
    source: Literal["cmd", "obs"] = "cmd",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Load a CEM-optimized trajectory for `(profile, direction)` from `profile.references_npz`.

    `source="cmd"` returns the open-loop command trajectory (`q_trajs`, for PD preview);
    `source="obs"` returns the phase-aligned observed joint trajectory (`q_obs_trajs`, for RL imitation).
    """
    npz_path = profile.references_npz
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"CEM reference gait artifact not found: {npz_path}. "
            f"Generate it with scripts/generate_gait_reference.py --profile {profile.name}"
        )
    with np.load(npz_path, allow_pickle=False) as data:
        directions = [str(d) for d in data["directions"].tolist()]
        if direction not in directions:
            raise KeyError(
                f"Direction {direction!r} not in {npz_path.name} (available: {directions})"
            )
        idx = directions.index(direction)
        traj_key = "q_obs_trajs" if (source == "obs" and "q_obs_trajs" in data) else "q_trajs"
        q_traj = np.asarray(data[traj_key][idx], dtype=np.float32)
        init_pos = np.asarray(data["init_pos"][idx], dtype=np.float64)
        init_quat = np.asarray(data["init_quat"][idx], dtype=np.float64)
        meta: dict[str, object] = {
            "gait_freq": float(data["gait_freq"]),
            "v_par": float(data["v_par"][idx]),
            "v_perp": float(data["v_perp"][idx]),
            "wz_mean": float(data["wz_mean"][idx]),
            "yaw_deg": float(data["yaw_deg"][idx]),
            "peak_h_mm": tuple(round(float(x), 1) for x in data["peak_h_mm"][idx]),
            "fall": bool(data["fall"][idx]),
            "palm": bool(data["palm"][idx]),
            "score": float(data["score"][idx]),
        }
    return q_traj, init_pos, init_quat, meta
