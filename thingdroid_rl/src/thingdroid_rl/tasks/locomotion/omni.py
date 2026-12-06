"""Shared omnidirectional 5-finger locomotion builder (IK, basis-blended rewards, env cfg)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity import mdp as velocity_mdp

from thingdroid_rl.robot import (
    ALL_JOINTS_PATTERN,
    FINGER_TIP_RADIUS_M,
    FINGER_TIP_SITES,
    FIVE_FINGER_COLLISION,
    NON_TIP_BODY_PATTERN,
    THINGDROID_RIGHT_XML,
    make_thingdroid_robot_cfg,
)
from thingdroid_rl.tasks.common import (
    NUM_STEPS_PER_ENV,
    DomainRandomizationCfg,
    RewardWeightStage,
    dof_torques_l2,
    make_thingdroid_base_env_cfg,
    reset_root_state_world_yaw,
    resolve_stage,
    reward_weight,
)
from thingdroid_rl.tasks.locomotion.commands import (
    AxisAlignedVelocityCommand,
    AxisAlignedVelocityCommandCfg,
)
from thingdroid_rl.tasks.locomotion.gait_clock import (
    gait_contact_match,
    gait_phase,
    gait_phase_obs,
    gait_swing_height,
)
from thingdroid_rl.tasks.locomotion.hermit_crab.reference_gait import (
    ReferenceGaitMetrics,
    _compute_phase_targets,
    _point_in_hull_margin_mm,
    _quat_from_rx_ry,
    _solve_frame_dls_ik,
)
from thingdroid_rl.tasks.locomotion.rewards import (
    ang_progress,
    base_height_l2,
    non_tip_clearance_penalty,
    self_collision_penalty,
    standing_action_rate_l2,
    standing_joint_vel_l2,
    standing_stillness,
    stillness_penalty,
    undesired_contacts,
    vel_progress,
    yaw_drift_penalty,
)
from thingdroid_rl.tasks.locomotion.terminations import min_base_height

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

OmniDirection = Literal["forward", "backward", "crab_pos", "crab_neg", "turn_pos", "turn_neg"]
_OMNI_DIRECTIONS: tuple[OmniDirection, ...] = (
    "forward",
    "backward",
    "crab_pos",
    "crab_neg",
    "turn_pos",
    "turn_neg",
)
_DEFAULT_JOINTS_CFG = SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,))


@dataclass(frozen=True)
class OmniGaitProfile:
    """Declarative stance and gait profile for an omnidirectional 5-finger locomotion pattern."""

    name: str
    home_frame: EntityCfg.InitialStateCfg
    stance_tip_center_xy: tuple[tuple[float, float], ...]
    base_pitch_deg: float
    base_roll_deg: float
    base_z: float
    gait_freq: float = 1.2
    wave_duty: float = 0.78
    wave_offsets: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)
    stride: float = 0.028
    yaw_stride_rad: float = 0.28
    lift_height: float = 0.024
    weight_shift_xy: tuple[float, float] = (0.006, 0.006)
    yaw_drift_weight: float = -8.0
    swing_height_weight: float = 3.5


_OMNI_IK_CACHE: dict[
    tuple[str, OmniDirection, int, float, float, float],
    tuple[np.ndarray, np.ndarray, np.ndarray, ReferenceGaitMetrics],
] = {}
_OMNI_TORCH_CACHE: dict[tuple[str, str, float, float, float], dict[OmniDirection, torch.Tensor]] = {}


def _solve_omni_wave_ik(
    profile: OmniGaitProfile,
    *,
    num_phases: int,
    stride_x: float,
    stride_y: float,
    yaw_stride_rad: float,
    lift_height: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ReferenceGaitMetrics]:
    m = mujoco.MjModel.from_xml_path(str(THINGDROID_RIGHT_XML))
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
        math.radians(profile.base_pitch_deg), math.radians(profile.base_roll_deg)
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
            targets, shift_xy, stance_mask = _compute_phase_targets(
                phi,
                stance_tip_center,
                tip_centroid_xy,
                away_dirs,
                stride_x=stride_x,
                stride_y=stride_y,
                yaw_stride_rad=yaw_stride_rad,
                lift_height=lift_height,
                duty_factor=profile.wave_duty,
                phase_offsets=profile.wave_offsets,
                weight_shift_xy=profile.weight_shift_xy,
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


def get_omni_reference_gait(
    profile: OmniGaitProfile,
    direction: OmniDirection = "forward",
    *,
    num_phases: int = 64,
    stride: float | None = None,
    yaw_stride_rad: float | None = None,
    lift_height: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ReferenceGaitMetrics]:
    """Cached 6-direction reference gait trajectory for any `OmniGaitProfile`."""
    s = profile.stride if stride is None else stride
    ys = profile.yaw_stride_rad if yaw_stride_rad is None else yaw_stride_rad
    lh = profile.lift_height if lift_height is None else lift_height

    key = (profile.name, direction, num_phases, s, ys, lh)
    cached = _OMNI_IK_CACHE.get(key)
    if cached is not None:
        return cached

    dispatch: dict[OmniDirection, tuple[float, float, float]] = {
        "forward": (0.0, +s, 0.0),
        "backward": (0.0, -s, 0.0),
        "crab_pos": (+s, 0.0, 0.0),
        "crab_neg": (-s, 0.0, 0.0),
        "turn_pos": (0.0, 0.0, +abs(ys)),
        "turn_neg": (0.0, 0.0, -abs(ys)),
    }
    if direction not in dispatch:
        raise ValueError(f"Unknown omnidirectional gait direction: {direction!r}")
    sx, sy, yaw = dispatch[direction]
    result = _solve_omni_wave_ik(
        profile,
        num_phases=num_phases,
        stride_x=sx,
        stride_y=sy,
        yaw_stride_rad=yaw,
        lift_height=lh,
    )
    _OMNI_IK_CACHE[key] = result
    return result


def _interp_table(
    table: torch.Tensor, i0: torch.Tensor, i1: torch.Tensor, alpha: torch.Tensor
) -> torch.Tensor:
    return (1.0 - alpha) * table[i0] + alpha * table[i1]


def _get_omni_torch_tables(
    profile: OmniGaitProfile,
    device: str | torch.device,
    stride: float,
    yaw_stride_rad: float,
    lift_height: float,
) -> dict[OmniDirection, torch.Tensor]:
    key = (profile.name, str(device), stride, yaw_stride_rad, lift_height)
    tables = _OMNI_TORCH_CACHE.get(key)
    if tables is None:
        tables = {}
        for direction in _OMNI_DIRECTIONS:
            q_np, _, _, _ = get_omni_reference_gait(
                profile,
                direction,
                stride=stride,
                yaw_stride_rad=yaw_stride_rad,
                lift_height=lift_height,
            )
            tables[direction] = torch.as_tensor(q_np, device=device, dtype=torch.float32)
        _OMNI_TORCH_CACHE[key] = tables
    return tables


def omni_ref_tracking(
    env: ManagerBasedRlEnv,
    profile: OmniGaitProfile,
    command_name: str = "twist",
    frequency: float = 1.2,
    stride: float = 0.028,
    yaw_stride_rad: float = 0.28,
    lift_height: float = 0.024,
    std: float = 0.28,
    ref_vx_scale: float = 0.10,
    ref_vy_scale: float = 0.10,
    ref_wz_scale: float = 0.40,
    lin_cmd_thresh: float = 0.02,
    ang_cmd_thresh: float = 0.10,
    asset_cfg: SceneEntityCfg = _DEFAULT_JOINTS_CFG,
) -> torch.Tensor:
    """Continuous basis-blended DeepMimic tracking over 6 orthogonal omnidirectional gaits."""
    asset = env.scene[asset_cfg.name]
    tables = _get_omni_torch_tables(profile, env.device, stride, yaw_stride_rad, lift_height)
    num_phases = tables["forward"].shape[0]
    phi = gait_phase(env, frequency=frequency)
    fidx = phi * num_phases
    i0 = torch.floor(fidx).long() % num_phases
    i1 = (i0 + 1) % num_phases
    alpha = (fidx - torch.floor(fidx)).unsqueeze(-1)

    jids = asset_cfg.joint_ids
    q_cur = asset.data.joint_pos[:, jids]
    q_home = asset.data.default_joint_pos[:, jids]

    dq_fwd = _interp_table(tables["forward"], i0, i1, alpha)[:, jids] - q_home
    dq_bwd = _interp_table(tables["backward"], i0, i1, alpha)[:, jids] - q_home
    dq_cpos = _interp_table(tables["crab_pos"], i0, i1, alpha)[:, jids] - q_home
    dq_cneg = _interp_table(tables["crab_neg"], i0, i1, alpha)[:, jids] - q_home
    dq_tpos = _interp_table(tables["turn_pos"], i0, i1, alpha)[:, jids] - q_home
    dq_tneg = _interp_table(tables["turn_neg"], i0, i1, alpha)[:, jids] - q_home

    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    vx, vy, wz = cmd[:, 0], cmd[:, 1], cmd[:, 2]

    wx = torch.where(vx.abs() > lin_cmd_thresh, torch.clamp(vx / ref_vx_scale, -1.0, 1.0), torch.zeros_like(vx))
    wy = torch.where(vy.abs() > lin_cmd_thresh, torch.clamp(vy / ref_vy_scale, -1.0, 1.0), torch.zeros_like(vy))
    w_yaw = torch.where(wz.abs() > ang_cmd_thresh, torch.clamp(wz / ref_wz_scale, -1.0, 1.0), torch.zeros_like(wz))

    dq_x = torch.where((wx >= 0.0).unsqueeze(-1), dq_cpos, dq_cneg)
    dq_y = torch.where((wy >= 0.0).unsqueeze(-1), dq_fwd, dq_bwd)
    dq_z = torch.where((w_yaw >= 0.0).unsqueeze(-1), dq_tpos, dq_tneg)

    ax, ay, az = wx.abs(), wy.abs(), w_yaw.abs()
    denom = torch.clamp(ax + ay + az, min=1.0).unsqueeze(-1)
    delta = (ax.unsqueeze(-1) * dq_x + ay.unsqueeze(-1) * dq_y + az.unsqueeze(-1) * dq_z) / denom
    target = q_home + delta

    mse = torch.mean(torch.square(q_cur - target), dim=1)
    return torch.exp(-mse / (std * std))


@dataclass(frozen=True)
class OmniCommandStage:
    """Step-indexed omnidirectional command distribution stage."""

    step: int
    forward_prob: float
    backward_prob: float
    crab_pos_prob: float
    crab_neg_prob: float
    turn_pos_prob: float
    turn_neg_prob: float
    omni_prob: float
    resampling_time_range: tuple[float, float] | None = None


def omni_command_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str = "twist",
    stages: Sequence[OmniCommandStage] = (),
) -> torch.Tensor:
    """Update omnidirectional command distribution by step stage."""
    del env_ids
    if not stages:
        return torch.tensor(0.0, device=env.device)
    cmd_term = env.command_manager.get_term(command_name)
    assert isinstance(cmd_term, AxisAlignedVelocityCommand)
    active_idx, st = resolve_stage(env.common_step_counter, stages)
    cmd_term.cfg.forward_prob = float(st.forward_prob)
    cmd_term.cfg.backward_prob = float(st.backward_prob)
    cmd_term.cfg.crab_pos_prob = float(st.crab_pos_prob)
    cmd_term.cfg.crab_neg_prob = float(st.crab_neg_prob)
    cmd_term.cfg.turn_pos_prob = float(st.turn_pos_prob)
    cmd_term.cfg.turn_neg_prob = float(st.turn_neg_prob)
    cmd_term.cfg.curve_prob = 0.0
    cmd_term.cfg.omni_prob = float(st.omni_prob)
    if st.resampling_time_range is not None:
        cmd_term.cfg.resampling_time_range = st.resampling_time_range
    return torch.tensor(float(active_idx + 1), device=env.device)


def make_omni_locomotion_env_cfg(
    profile: OmniGaitProfile,
    *,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Build an omnidirectional 5-finger locomotion env config from an `OmniGaitProfile`."""
    dr_cfg = DomainRandomizationCfg(foot_friction_range=(0.7, 1.2))
    cfg = make_thingdroid_base_env_cfg(
        robot_cfg=make_thingdroid_robot_cfg(
            collision=FIVE_FINGER_COLLISION,
            play=play,
            init_state=profile.home_frame,
        ),
        action_scale=0.5,
        episode_length_s=20.0,
        dr_cfg=dr_cfg,
        play=play,
    )

    cfg.commands["twist"] = AxisAlignedVelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=(5.0, 9.0) if play else (7.0, 11.0),
        rel_standing_envs=0.0,
        rel_heading_envs=0.0,
        rel_forward_envs=0.0,
        heading_command=False,
        debug_vis=True,
        forward_prob=0.14 if play else 0.25,
        backward_prob=0.12 if play else 0.15,
        crab_pos_prob=0.14 if play else 0.175,
        crab_neg_prob=0.14 if play else 0.175,
        turn_pos_prob=0.08 if play else 0.10,
        turn_neg_prob=0.08 if play else 0.10,
        curve_prob=0.0,
        omni_prob=0.25 if play else 0.0,
        forward_speed_range=(0.05, 0.16),
        backward_speed_range=(0.05, 0.14),
        crab_pos_speed_range=(0.05, 0.16),
        crab_neg_speed_range=(0.05, 0.16),
        turn_pos_speed_range=(0.25, 0.65),
        turn_neg_speed_range=(0.25, 0.65),
        omni_lin_x_range=(-0.12, 0.12),
        omni_lin_y_range=(-0.12, 0.12),
        omni_yaw_range=(-0.45, 0.45),
        ranges=AxisAlignedVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.16, 0.16),
            lin_vel_y=(-0.14, 0.16),
            ang_vel_z=(-0.65, 0.65),
        ),
    )

    # +5 dims appended after the 66D proprioceptive prefix -> 71D Actor / 104D Critic
    cfg.observations["actor"].terms["command"] = ObservationTermCfg(
        func=mdp.generated_commands,
        params={"command_name": "twist"},
    )
    cfg.observations["actor"].terms["gait_phase"] = ObservationTermCfg(
        func=gait_phase_obs,
        params={"command_name": "twist", "frequency": profile.gait_freq},
    )
    cfg.observations["critic"].terms["command"] = ObservationTermCfg(
        func=mdp.generated_commands,
        params={"command_name": "twist"},
    )
    cfg.observations["critic"].terms["gait_phase"] = ObservationTermCfg(
        func=gait_phase_obs,
        params={"command_name": "twist", "frequency": profile.gait_freq},
    )

    std_standing = {ALL_JOINTS_PATTERN: 0.12}
    std_walking = {ALL_JOINTS_PATTERN: 0.65}
    cfg.rewards.update(
        {
            "track_linear_velocity": RewardTermCfg(
                func=velocity_mdp.track_linear_velocity,
                weight=3.5,
                params={"command_name": "twist", "std": 0.12},
            ),
            "track_angular_velocity": RewardTermCfg(
                func=velocity_mdp.track_angular_velocity,
                weight=2.0,
                params={"command_name": "twist", "std": 0.18},
            ),
            "vel_progress": RewardTermCfg(
                func=vel_progress,
                weight=15.0,
                params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
            ),
            "ang_progress": RewardTermCfg(
                func=ang_progress,
                weight=5.0,
                params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
            ),
            "stillness": RewardTermCfg(
                func=stillness_penalty,
                weight=-3.0,
                params={
                    "command_name": "twist",
                    "ang_vel_thresh": 0.15,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "pose": RewardTermCfg(
                func=velocity_mdp.variable_posture,
                weight=0.20,
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,)),
                    "command_name": "twist",
                    "std_standing": std_standing,
                    "std_walking": std_walking,
                    "std_running": std_walking,
                    "walking_threshold": 0.02,
                },
            ),
            "gait_contact_match": RewardTermCfg(
                func=gait_contact_match,
                weight=1.5,
                params={
                    "sensor_name": "feet_ground_contact",
                    "command_name": "twist",
                    "frequency": profile.gait_freq,
                    "duty_factor": profile.wave_duty,
                    "phase_offsets": profile.wave_offsets,
                },
            ),
            "gait_swing_height": RewardTermCfg(
                func=gait_swing_height,
                weight=profile.swing_height_weight,
                params={
                    "command_name": "twist",
                    "frequency": profile.gait_freq,
                    "duty_factor": profile.wave_duty,
                    "phase_offsets": profile.wave_offsets,
                    "target_height": profile.lift_height,
                    "tip_radius": FINGER_TIP_RADIUS_M,
                    "std": 0.010,
                    "asset_cfg": SceneEntityCfg("robot", site_names=FINGER_TIP_SITES),
                },
            ),
            "ref_gait_tracking": RewardTermCfg(
                func=omni_ref_tracking,
                weight=3.5,
                params={
                    "profile": profile,
                    "command_name": "twist",
                    "frequency": profile.gait_freq,
                    "stride": profile.stride,
                    "yaw_stride_rad": profile.yaw_stride_rad,
                    "lift_height": profile.lift_height,
                    "std": 0.28,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint[1-4].*",)),
                },
            ),
            "ref_thumb_tracking": RewardTermCfg(
                func=omni_ref_tracking,
                weight=5.0,
                params={
                    "profile": profile,
                    "command_name": "twist",
                    "frequency": profile.gait_freq,
                    "stride": profile.stride,
                    "yaw_stride_rad": profile.yaw_stride_rad,
                    "lift_height": profile.lift_height,
                    "std": 0.24,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint0.*",)),
                },
            ),
            "foot_slip": RewardTermCfg(
                func=velocity_mdp.feet_slip,
                weight=-1.0,
                params={
                    "sensor_name": "feet_ground_contact",
                    "command_name": "twist",
                    "command_threshold": 0.02,
                    "asset_cfg": SceneEntityCfg("robot", site_names=FINGER_TIP_SITES),
                },
            ),
            "soft_landing": RewardTermCfg(
                func=velocity_mdp.soft_landing,
                weight=-1e-4,
                params={
                    "sensor_name": "feet_ground_contact",
                    "command_name": "twist",
                    "command_threshold": 0.02,
                },
            ),
            "dof_pos_limits": RewardTermCfg(
                func=mdp.joint_pos_limits,
                weight=-1.5,
            ),
            "action_rate_l2": RewardTermCfg(
                func=mdp.action_rate_l2,
                weight=-0.001,
            ),
            "base_height": RewardTermCfg(
                func=base_height_l2,
                weight=-22.0,
                params={"target_height": profile.base_z, "asset_cfg": SceneEntityCfg("robot")},
            ),
            "palm_contact": RewardTermCfg(
                func=undesired_contacts,
                weight=-8.0,
                params={"sensor_name": "palm_ground_contact"},
            ),
            "non_tip_clearance": RewardTermCfg(
                func=non_tip_clearance_penalty,
                weight=-20.0,
                params={
                    "min_z": 0.020,
                    "asset_cfg": SceneEntityCfg("robot", body_names=(NON_TIP_BODY_PATTERN,)),
                },
            ),
            "yaw_drift": RewardTermCfg(
                func=yaw_drift_penalty,
                weight=profile.yaw_drift_weight,
                params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
            ),
            "self_collision": RewardTermCfg(
                func=self_collision_penalty,
                weight=-1.0,
                params={"sensor_name": "self_collision"},
            ),
            "dof_torques": RewardTermCfg(
                func=dof_torques_l2,
                weight=-0.02,
                params={"asset_cfg": SceneEntityCfg("robot")},
            ),
            "standing_stillness": RewardTermCfg(
                func=standing_stillness,
                weight=4.0,
                params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
            ),
            "standing_joint_vel_l2": RewardTermCfg(
                func=standing_joint_vel_l2,
                weight=-0.50,
                params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
            ),
            "standing_action_rate_l2": RewardTermCfg(
                func=standing_action_rate_l2,
                weight=-3.0,
                params={"command_name": "twist"},
            ),
        }
    )

    cfg.events["reset_base"] = EventTermCfg(
        func=reset_root_state_world_yaw,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.2, 0.2),
                "y": (-0.2, 0.2),
                "z": (0.0, 0.005),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {},
        },
    )
    cfg.events["reset_robot_joints"] = EventTermCfg(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (0.0, 0.0) if play else (-0.05, 0.05),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,)),
        },
    )
    if not play:
        cfg.events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(4.0, 8.0),
            params={
                "velocity_range": {
                    "x": (-0.15, 0.15),
                    "y": (-0.15, 0.15),
                    "z": (-0.05, 0.05),
                    "roll": (-0.15, 0.15),
                    "pitch": (-0.15, 0.15),
                    "yaw": (-0.25, 0.25),
                },
            },
        )

    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=mdp.bad_orientation,
        params={"limit_angle": math.radians(60.0)},
    )
    cfg.terminations["min_height"] = TerminationTermCfg(
        func=min_base_height,
        params={"min_height": 0.080, "asset_cfg": SceneEntityCfg("robot")},
    )

    if not play:
        cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=-0.001),
                    RewardWeightStage(step=400 * NUM_STEPS_PER_ENV, weight=-0.02),
                    RewardWeightStage(step=800 * NUM_STEPS_PER_ENV, weight=-0.08),
                    RewardWeightStage(step=1200 * NUM_STEPS_PER_ENV, weight=-0.20),
                ),
            },
        )
        cfg.curriculum["omni_commands"] = CurriculumTermCfg(
            func=omni_command_curriculum,
            params={
                "command_name": "twist",
                "stages": (
                    OmniCommandStage(
                        step=0,
                        forward_prob=0.25,
                        backward_prob=0.15,
                        crab_pos_prob=0.175,
                        crab_neg_prob=0.175,
                        turn_pos_prob=0.10,
                        turn_neg_prob=0.10,
                        omni_prob=0.0,
                        resampling_time_range=(7.0, 11.0),
                    ),
                    OmniCommandStage(
                        step=600 * NUM_STEPS_PER_ENV,
                        forward_prob=0.14,
                        backward_prob=0.12,
                        crab_pos_prob=0.14,
                        crab_neg_prob=0.14,
                        turn_pos_prob=0.08,
                        turn_neg_prob=0.08,
                        omni_prob=0.25,
                        resampling_time_range=(5.0, 9.0),
                    ),
                    OmniCommandStage(
                        step=1400 * NUM_STEPS_PER_ENV,
                        forward_prob=0.13,
                        backward_prob=0.10,
                        crab_pos_prob=0.13,
                        crab_neg_prob=0.13,
                        turn_pos_prob=0.075,
                        turn_neg_prob=0.075,
                        omni_prob=0.21,
                        resampling_time_range=(5.0, 9.0),
                    ),
                    OmniCommandStage(
                        step=1800 * NUM_STEPS_PER_ENV,
                        forward_prob=0.11,
                        backward_prob=0.09,
                        crab_pos_prob=0.11,
                        crab_neg_prob=0.11,
                        turn_pos_prob=0.07,
                        turn_neg_prob=0.07,
                        omni_prob=0.19,
                        resampling_time_range=(5.0, 9.0),
                    ),
                ),
            },
        )
        cfg.curriculum["ref_gait_decay"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ref_gait_tracking",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=3.5),
                    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=2.0),
                    RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=1.0),
                ),
            },
        )
        cfg.curriculum["ref_thumb_decay"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ref_thumb_tracking",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=5.0),
                    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=3.0),
                    RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=1.5),
                ),
            },
        )

    return cfg
