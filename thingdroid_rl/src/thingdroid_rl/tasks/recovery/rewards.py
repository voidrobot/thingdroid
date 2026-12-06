"""Fall-recovery rewards, handoff predicates, and CEM waypoint tracking."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import numpy as np
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from thingdroid_rl.robot import FINGER_TIP_SITES, HOME_FRAME
from thingdroid_rl.tasks.recovery.constants import (
    HANDOFF_ANG_VEL_MAX,
    HANDOFF_COS_SIM_MIN,
    HANDOFF_DQ_RMS_MAX,
    HANDOFF_JOINT_RMS_MAX,
    HANDOFF_LIN_VEL_MAX,
    HANDOFF_MIN_TIPS,
    HANDOFF_ROOT_Z_MIN,
    RECOVERY_BUCKETS,
    RECOVERY_WAYPOINTS_NPZ,
    SETTLE_Q_OFFSETS,
)
from thingdroid_rl.tasks.recovery.events import get_recovery_state

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_TIPS_CFG = SceneEntityCfg("robot", site_names=FINGER_TIP_SITES)

_HOME_GRAV_CACHE: dict[tuple[tuple[float, float, float, float], str], torch.Tensor] = {}
_WAYPOINTS_CACHE: dict[tuple[str, str], torch.Tensor] = {}
_SETTLE_Q_CACHE: WeakKeyDictionary[ManagerBasedRlEnv, torch.Tensor] = WeakKeyDictionary()


def _target_projected_gravity(
    target_rot: tuple[float, float, float, float],
    device: str | torch.device,
) -> torch.Tensor:
    """Return cached unit projected gravity vector in `root_body` frame at `target_rot`."""
    rot_key = tuple(float(v) for v in target_rot)
    key = (rot_key, str(device))
    cached = _HOME_GRAV_CACHE.get(key)
    if cached is None:
        q = torch.tensor(rot_key, dtype=torch.float32, device=device).unsqueeze(0)
        g_w = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device)
        cached = quat_apply_inverse(q, g_w).squeeze(0)
        _HOME_GRAV_CACHE[key] = cached
    return cached


def _get_recovery_settle_q(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    settle_q_offsets: Mapping[str, float] | None = None,
) -> torch.Tensor:
    """Return cached `(N, 20)` verified 5-tip grounded target pose for the active profile."""
    cached = _SETTLE_Q_CACHE.get(env)
    if cached is not None and cached.shape[0] == env.num_envs:
        return cached
    asset = env.scene[asset_cfg.name]
    q_settle = asset.data.default_joint_pos.clone()
    offsets = SETTLE_Q_OFFSETS if settle_q_offsets is None else settle_q_offsets
    for jname, delta in offsets.items():
        jidx = int(asset.find_joints(jname)[0][0])
        q_settle[:, jidx] += float(delta)
    _SETTLE_Q_CACHE[env] = q_settle
    return q_settle


def _get_recovery_ref_waypoints(
    device: str | torch.device,
    waypoints_path: Path | str = RECOVERY_WAYPOINTS_NPZ,
) -> torch.Tensor:
    """Load and cache `(B, K, 20)` CEM-verified recovery reference waypoints on `device`."""
    resolved = str(Path(waypoints_path))
    key = (resolved, str(device))
    cached = _WAYPOINTS_CACHE.get(key)
    if cached is None:
        data = np.load(resolved)
        wps = np.stack([data[b] for b in RECOVERY_BUCKETS], axis=0).astype(np.float32)
        cached = torch.from_numpy(wps).to(device=device)
        _WAYPOINTS_CACHE[key] = cached
    return cached


def orientation_alignment(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    target_rot: tuple[float, float, float, float] = HOME_FRAME.rot,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(l2_err_sq, cos_sim)` between current projected gravity and `target_rot`."""
    asset = env.scene[asset_cfg.name]
    g_cur = asset.data.projected_gravity_b
    g_tgt = _target_projected_gravity(target_rot, env.device).unsqueeze(0)
    err_sq = torch.sum((g_cur - g_tgt) ** 2, dim=-1)
    cos_sim = torch.sum(g_cur * g_tgt, dim=-1)
    return err_sq, cos_sim


def recovery_orientation(
    env: ManagerBasedRlEnv,
    std: float = 0.65,
    target_rot: tuple[float, float, float, float] = HOME_FRAME.rot,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Reward aligning gravity with `target_rot`, gated by palm CoM lift."""
    asset = env.scene[asset_cfg.name]
    err_sq, _ = orientation_alignment(env, asset_cfg, target_rot=target_rot)
    com_z = asset.data.root_com_pos_w[:, 2]
    lift_gate = torch.clamp((com_z - 0.030) / 0.045, 0.10, 1.0)
    return lift_gate * torch.exp(-err_sq / (std * std))


def recovery_height(
    env: ManagerBasedRlEnv,
    target_height: float = 0.145,
    min_height: float = 0.030,
    orient_std: float = 0.85,
    target_rot: tuple[float, float, float, float] = HOME_FRAME.rot,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Two-stage height reward: ungated palm CoM lift + wrist `root_z` climb to `target_height`."""
    asset = env.scene[asset_cfg.name]
    err_sq, _ = orientation_alignment(env, asset_cfg, target_rot=target_rot)
    orient_gate = torch.exp(-err_sq / (orient_std * orient_std))
    com_z = asset.data.root_com_pos_w[:, 2]
    root_z = asset.data.root_link_pos_w[:, 2]
    com_prog = torch.clamp((com_z - 0.025) / 0.080, 0.0, 1.0)
    root_prog = torch.clamp((root_z - min_height) / (target_height - min_height), 0.0, 1.0)
    root_peak = torch.exp(-((root_z - target_height) ** 2) / (0.025**2))
    return 0.45 * com_prog + 0.55 * (
        0.4 * root_prog + 0.6 * orient_gate * (0.5 * root_prog + 0.5 * root_peak)
    )


def recovery_tip_support(
    env: ManagerBasedRlEnv,
    feet_sensor_name: str = "feet_ground_contact",
    palm_sensor_name: str = "palm_ground_contact",
    min_z: float = 0.055,
    tip_target_z: float = 0.0108,
    tip_prox_std: float = 0.0035,
    asset_cfg: SceneEntityCfg = _DEFAULT_TIPS_CFG,
) -> torch.Tensor:
    """Reward continuous 5-fingertip ground proximity and full 5-tip contact."""
    asset = env.scene[asset_cfg.name]
    lifted = (asset.data.root_com_pos_w[:, 2] >= min_z).float()
    feet_sensor = env.scene[feet_sensor_name]
    palm_sensor = env.scene[palm_sensor_name]
    palm_clean = (~(palm_sensor.data.found > 0).any(dim=-1)).float()

    z_tips = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
    gap = torch.clamp(z_tips - tip_target_z, min=0.0)
    tip_prox = torch.exp(-(gap * gap) / (tip_prox_std * tip_prox_std)).mean(dim=-1)

    tip_contacts = (feet_sensor.data.found > 0).float().sum(dim=-1)
    tip_frac = torch.clamp(tip_contacts / 5.0, 0.0, 1.0)
    all_five = (tip_contacts >= 5.0).float()

    tip_score = 0.45 * tip_prox + 0.25 * (tip_frac * tip_frac) + 0.30 * all_five
    return lifted * palm_clean * tip_score


def recovery_home_pose(
    env: ManagerBasedRlEnv,
    std: float = 0.50,
    min_z: float = 0.055,
    orient_std: float = 0.75,
    target_rot: tuple[float, float, float, float] = HOME_FRAME.rot,
    settle_q_offsets: Mapping[str, float] | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Reward settling joint angles onto the verified 5-tip grounded target pose."""
    asset = env.scene[asset_cfg.name]
    err_sq, _ = orientation_alignment(env, asset_cfg, target_rot=target_rot)
    orient_gate = torch.exp(-err_sq / (orient_std * orient_std))
    z_gate = torch.clamp((asset.data.root_com_pos_w[:, 2] - min_z) / 0.035, 0.0, 1.0)
    q_target = _get_recovery_settle_q(env, asset_cfg, settle_q_offsets=settle_q_offsets)
    q_err = asset.data.joint_pos - q_target
    mse = torch.mean(q_err * q_err, dim=-1)
    return orient_gate * z_gate * torch.exp(-mse / (std * std))


def recovery_stillness(
    env: ManagerBasedRlEnv,
    min_z: float = 0.120,
    orient_std: float = 0.45,
    target_rot: tuple[float, float, float, float] = HOME_FRAME.rot,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Wide-basin stillness reward on root velocities and joint velocities once upright."""
    asset = env.scene[asset_cfg.name]
    err_sq, _ = orientation_alignment(env, asset_cfg, target_rot=target_rot)
    orient_gate = torch.exp(-err_sq / (orient_std * orient_std))
    z_gate = (asset.data.root_link_pos_w[:, 2] >= min_z).float()
    lin_sq = torch.sum(asset.data.root_com_lin_vel_b**2, dim=-1)
    ang_sq = torch.sum(asset.data.root_com_ang_vel_b**2, dim=-1)
    dq_mse = torch.mean(asset.data.joint_vel**2, dim=-1)
    return orient_gate * z_gate * torch.exp(-(lin_sq / 0.04 + ang_sq / 0.20 + dq_mse / 4.0))


def _settle_time_gate(
    env: ManagerBasedRlEnv,
    start_step: int = 180,
    end_step: int = 230,
) -> torch.Tensor:
    """Un-hackable episode-time ramp (`0 -> 1` over `start_step..end_step`) for settling penalties."""
    t_step = env.episode_length_buf.float()
    span = max(1.0, float(end_step - start_step))
    return torch.clamp((t_step - float(start_step)) / span, 0.0, 1.0)


def recovery_upright_dq_l2(
    env: ManagerBasedRlEnv,
    start_step: int = 180,
    end_step: int = 230,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Penalize mean and max joint velocity squared during settling, independent of height."""
    asset = env.scene[asset_cfg.name]
    t_gate = _settle_time_gate(env, start_step=start_step, end_step=end_step)
    dq_sq = asset.data.joint_vel**2
    return t_gate * (torch.mean(dq_sq, dim=-1) + 0.25 * torch.max(dq_sq, dim=-1).values)


def recovery_upright_action_rate(
    env: ManagerBasedRlEnv,
    start_step: int = 180,
    end_step: int = 230,
) -> torch.Tensor:
    """Penalize action jitter during settling, independent of height."""
    t_gate = _settle_time_gate(env, start_step=start_step, end_step=end_step)
    diff = env.action_manager.action - env.action_manager.prev_action
    return t_gate * torch.sum(diff * diff, dim=-1)


def recovery_upright_mask(
    env: ManagerBasedRlEnv,
    palm_sensor_name: str = "palm_ground_contact",
    target_rot: tuple[float, float, float, float] = HOME_FRAME.rot,
    handoff_root_z_min: float = HANDOFF_ROOT_Z_MIN,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Stage-1 boolean `(N,)` mask: upright, lifted off palm, near target stance."""
    asset = env.scene[asset_cfg.name]
    _, cos_sim = orientation_alignment(env, asset_cfg, target_rot=target_rot)
    z = asset.data.root_link_pos_w[:, 2]
    q_rms = torch.sqrt(torch.mean((asset.data.joint_pos - asset.data.default_joint_pos) ** 2, dim=-1))
    lin_spd = torch.linalg.norm(asset.data.root_com_lin_vel_b, dim=-1)
    palm_sensor = env.scene[palm_sensor_name]
    palm_clean = ~(palm_sensor.data.found > 0).any(dim=-1)
    return (
        (cos_sim >= HANDOFF_COS_SIM_MIN)
        & (z >= handoff_root_z_min)
        & (q_rms <= HANDOFF_JOINT_RMS_MAX)
        & (lin_spd <= HANDOFF_LIN_VEL_MAX)
        & palm_clean
    )


def recovery_upright_bonus(
    env: ManagerBasedRlEnv,
    palm_sensor_name: str = "palm_ground_contact",
    target_rot: tuple[float, float, float, float] = HOME_FRAME.rot,
    handoff_root_z_min: float = HANDOFF_ROOT_Z_MIN,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Stage-1 dense bonus for reaching clean upright posture."""
    return recovery_upright_mask(
        env,
        palm_sensor_name=palm_sensor_name,
        target_rot=target_rot,
        handoff_root_z_min=handoff_root_z_min,
        asset_cfg=asset_cfg,
    ).float()


def recovery_success_mask(
    env: ManagerBasedRlEnv,
    palm_sensor_name: str = "palm_ground_contact",
    feet_sensor_name: str = "feet_ground_contact",
    min_tips: int = HANDOFF_MIN_TIPS,
    target_rot: tuple[float, float, float, float] = HOME_FRAME.rot,
    handoff_root_z_min: float = HANDOFF_ROOT_Z_MIN,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Stage-2 boolean `(N,)` mask: upright + 5-tip planted + tremor-free handoff readiness."""
    asset = env.scene[asset_cfg.name]
    upright = recovery_upright_mask(
        env,
        palm_sensor_name=palm_sensor_name,
        target_rot=target_rot,
        handoff_root_z_min=handoff_root_z_min,
        asset_cfg=asset_cfg,
    )
    ang_spd = torch.linalg.norm(asset.data.root_com_ang_vel_b, dim=-1)
    dq_rms = torch.sqrt(torch.mean(asset.data.joint_vel**2, dim=-1))
    feet_sensor = env.scene[feet_sensor_name]
    tip_contacts = (feet_sensor.data.found > 0).float().sum(dim=-1)
    return (
        upright
        & (ang_spd <= HANDOFF_ANG_VEL_MAX)
        & (dq_rms <= HANDOFF_DQ_RMS_MAX)
        & (tip_contacts >= float(min_tips))
    )


def recovery_success_bonus(
    env: ManagerBasedRlEnv,
    palm_sensor_name: str = "palm_ground_contact",
    feet_sensor_name: str = "feet_ground_contact",
    min_tips: int = HANDOFF_MIN_TIPS,
    target_rot: tuple[float, float, float, float] = HOME_FRAME.rot,
    handoff_root_z_min: float = HANDOFF_ROOT_Z_MIN,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Dense bonus when all 5-tip planted, tremor-free handoff criteria are satisfied."""
    return recovery_success_mask(
        env,
        palm_sensor_name=palm_sensor_name,
        feet_sensor_name=feet_sensor_name,
        min_tips=min_tips,
        target_rot=target_rot,
        handoff_root_z_min=handoff_root_z_min,
        asset_cfg=asset_cfg,
    ).float()


def recovery_ref_tracking(
    env: ManagerBasedRlEnv,
    std: float = 0.45,
    seg_steps: int = 12,
    waypoints_path: Path | str = RECOVERY_WAYPOINTS_NPZ,
    settle_q_offsets: Mapping[str, float] | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """DeepMimic joint-trajectory tracking over CEM-verified recovery waypoints."""
    asset = env.scene[asset_cfg.name]
    wps_all = _get_recovery_ref_waypoints(env.device, waypoints_path=waypoints_path)
    state = get_recovery_state(env)
    q_settle = _get_recovery_settle_q(env, asset_cfg, settle_q_offsets=settle_q_offsets)
    if state is None:
        q_ref = q_settle
    else:
        num_wps = int(wps_all.shape[1])
        wps = wps_all[state.bucket_idx]
        knots = torch.cat([state.init_q.unsqueeze(1), wps], dim=1)
        t_step = env.episode_length_buf.float()
        total_steps = float(num_wps * seg_steps)
        u = torch.clamp(t_step / float(seg_steps), 0.0, float(num_wps) - 1e-5)
        seg = torch.clamp(u.long(), 0, num_wps - 1)
        alpha = (u - seg.float()).unsqueeze(-1)
        q0 = knots[state.env_arange, seg]
        q1 = knots[state.env_arange, seg + 1]
        interp = (1.0 - alpha) * q0 + alpha * q1
        use_settle = (t_step >= total_steps) | state.is_crouch
        q_ref = torch.where(use_settle.unsqueeze(-1), q_settle, interp)
    q_err = asset.data.joint_pos - q_ref
    mse = torch.mean(q_err * q_err, dim=-1)
    return torch.exp(-mse / (std * std))
