"""Custom MDP events, curricula, and rewards for ThingDroid fall recovery."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_mul

from thingdroid_rl.robot.thingdroid_constants import FINGER_TIP_SITES, HOME_FRAME

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

RECOVERY_BUCKETS: tuple[str, ...] = (
    "palm_collapse",
    "pinky_side",
    "thumb_side",
    "wrist_back",
    "finger_nose",
)

# Handoff success thresholds (shared SSOT between reward shaping and eval_recovery.py)
HANDOFF_COS_SIM_MIN = 0.96
HANDOFF_ROOT_Z_MIN = 0.125
HANDOFF_JOINT_RMS_MAX = 0.35
HANDOFF_LIN_VEL_MAX = 0.15
HANDOFF_ANG_VEL_MAX = 0.50
HANDOFF_DQ_RMS_MAX = 0.35
HANDOFF_MIN_TIPS = 5

# Verified static 5-tip ground-contact offset from HOME_FRAME (HOME_FRAME untouched for walking)
SETTLE_Q_OFFSETS: dict[str, float] = {
    "joint21": -0.02,  # middle MCP (-1.1 deg)
    "joint41": -0.05,  # pinky MCP (-2.9 deg)
}


def _home_projected_gravity(device: torch.device) -> torch.Tensor:
    """Return unit projected gravity vector in root_body frame at HOME_FRAME."""
    q = torch.tensor(HOME_FRAME.rot, dtype=torch.float32, device=device).unsqueeze(0)
    g_w = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device)
    return quat_apply_inverse(q, g_w).squeeze(0)


def _quat_from_euler_xyz(
    roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor
) -> torch.Tensor:
    """Build (N, 4) wxyz quaternions from extrinsic XYZ Euler angles (rad)."""
    hr, hp, hy = 0.5 * roll, 0.5 * pitch, 0.5 * yaw
    cr, sr = torch.cos(hr), torch.sin(hr)
    cp, sp = torch.cos(hp), torch.sin(hp)
    cy, sy = torch.cos(hy), torch.sin(hy)
    qx = torch.stack([cr, sr, torch.zeros_like(cr), torch.zeros_like(cr)], dim=-1)
    qy = torch.stack([cp, torch.zeros_like(cp), sp, torch.zeros_like(cp)], dim=-1)
    qz = torch.stack([cy, torch.zeros_like(cy), torch.zeros_like(cy), sy], dim=-1)
    return quat_mul(qz, quat_mul(qy, qx))


def sample_bucket_root_pose(
    bucket: str,
    n: int,
    device: torch.device,
    tilt_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample (pos_offset[N, 3], quat_wxyz[N, 4]) for a named fall-recovery bucket."""
    yaw = (torch.rand(n, device=device) * 2.0 - 1.0) * math.pi
    roll = torch.zeros(n, device=device)
    pitch = torch.zeros(n, device=device)
    z = torch.full((n,), 0.07, device=device)

    if bucket == "palm_collapse":
        lim = math.radians(25.0)
        roll = (torch.rand(n, device=device) * 2.0 - 1.0) * lim
        pitch = (torch.rand(n, device=device) * 2.0 - 1.0) * lim
        z = 0.065 + torch.rand(n, device=device) * 0.025
    elif bucket == "pinky_side":
        lo = math.radians(40.0 + 25.0 * tilt_scale)
        hi = math.radians(55.0 + 40.0 * tilt_scale)
        pitch = lo + torch.rand(n, device=device) * (hi - lo)
        roll = (torch.rand(n, device=device) * 2.0 - 1.0) * math.radians(15.0)
        z = 0.135 + torch.rand(n, device=device) * 0.020
    elif bucket == "thumb_side":
        lo = math.radians(40.0 + 25.0 * tilt_scale)
        hi = math.radians(55.0 + 45.0 * tilt_scale)
        pitch = -(lo + torch.rand(n, device=device) * (hi - lo))
        roll = (torch.rand(n, device=device) * 2.0 - 1.0) * math.radians(15.0)
        z = 0.135 + torch.rand(n, device=device) * 0.020
    elif bucket == "wrist_back":
        lo = math.radians(35.0 + 30.0 * tilt_scale)
        hi = math.radians(50.0 + 45.0 * tilt_scale)
        roll = lo + torch.rand(n, device=device) * (hi - lo)
        pitch = (torch.rand(n, device=device) * 2.0 - 1.0) * math.radians(15.0)
        z = 0.135 + torch.rand(n, device=device) * 0.020
    elif bucket == "finger_nose":
        lo = math.radians(35.0 + 30.0 * tilt_scale)
        hi = math.radians(50.0 + 45.0 * tilt_scale)
        roll = -(lo + torch.rand(n, device=device) * (hi - lo))
        pitch = (torch.rand(n, device=device) * 2.0 - 1.0) * math.radians(15.0)
        z = 0.135 + torch.rand(n, device=device) * 0.020
    else:
        raise ValueError(f"Unknown recovery bucket: {bucket!r}")

    pos = torch.zeros((n, 3), device=device)
    pos[:, 2] = z
    quat = _quat_from_euler_xyz(roll, pitch, yaw)
    return pos, quat


def reset_recovery_pose(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    bucket_probs: tuple[float, float, float, float, float] = (0.25, 0.20, 0.20, 0.15, 0.20),
    tilt_scale: float = 1.0,
    joint_noise_scale: float = 0.5,
    crouch_prob: float = 0.0,
    crouch_depth: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Reset environments to stratified collapsed/tilted fall-recovery buckets."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = int(env_ids.numel())
    if n == 0:
        return

    asset = env.scene[asset_cfg.name]
    probs = torch.tensor(bucket_probs, dtype=torch.float32, device=env.device)
    probs = probs / probs.sum()
    bucket_idx = torch.multinomial(probs, num_samples=n, replacement=True)

    root_pos = env.scene.env_origins[env_ids].clone()
    root_quat = torch.zeros((n, 4), device=env.device)
    root_quat[:, 0] = 1.0

    is_crouch = torch.rand(n, device=env.device) < float(crouch_prob)
    n_crouch = int(is_crouch.sum().item())
    if n_crouch > 0:
        q_home_rot = (
            torch.tensor(HOME_FRAME.rot, dtype=torch.float32, device=env.device)
            .unsqueeze(0)
            .expand(n_crouch, -1)
        )
        yaw = (torch.rand(n_crouch, device=env.device) * 2.0 - 1.0) * math.pi
        tilt_lim = math.radians(28.0 * float(crouch_depth))
        droll = (torch.rand(n_crouch, device=env.device) * 2.0 - 1.0) * tilt_lim
        dpitch = (torch.rand(n_crouch, device=env.device) * 2.0 - 1.0) * tilt_lim
        q_pert = _quat_from_euler_xyz(droll, dpitch, yaw)
        root_quat[is_crouch] = quat_mul(q_pert, q_home_rot)
        z_drop = float(crouch_depth) * (0.025 + torch.rand(n_crouch, device=env.device) * 0.055)
        root_pos[is_crouch, 2] = torch.clamp(0.145 - z_drop, min=0.075, max=0.145)

    for b_i, b_name in enumerate(RECOVERY_BUCKETS):
        mask = (~is_crouch) & (bucket_idx == b_i)
        count = int(mask.sum().item())
        if count == 0:
            continue
        pos_b, quat_b = sample_bucket_root_pose(
            b_name, count, env.device, tilt_scale=tilt_scale
        )
        root_pos[mask, 2] = pos_b[:, 2]
        root_quat[mask] = quat_b

    root_vel = torch.zeros((n, 6), device=env.device)
    root_state = torch.cat([root_pos, root_quat, root_vel], dim=-1)
    asset.write_root_state_to_sim(root_state, env_ids=env_ids)

    default_q = asset.data.default_joint_pos[env_ids]
    soft_lim = asset.data.soft_joint_pos_limits[env_ids]
    lo, hi = soft_lim[..., 0], soft_lim[..., 1]
    neutral_q = torch.clamp(torch.zeros_like(default_q), lo, hi)
    is_palm = (~is_crouch) & (bucket_idx == 0)
    base_q = torch.where(is_palm.unsqueeze(-1), neutral_q, 0.35 * default_q)
    base_q = torch.where(is_crouch.unsqueeze(-1), default_q, base_q)
    rand_q = lo + torch.rand_like(default_q) * (hi - lo)
    alpha_bucket = torch.rand((n, 1), device=env.device) * float(joint_noise_scale)
    alpha_crouch = torch.rand((n, 1), device=env.device) * (0.35 * float(crouch_depth))
    alpha = torch.where(is_crouch.unsqueeze(-1), alpha_crouch, alpha_bucket)
    q_init = torch.clamp((1.0 - alpha) * base_q + alpha * rand_q, lo, hi)
    dq_init = torch.zeros_like(q_init)
    asset.write_joint_state_to_sim(q_init, dq_init, env_ids=env_ids)

    if not hasattr(env, "_recovery_bucket_idx"):
        env._recovery_bucket_idx = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)  # type: ignore[attr-defined]
        env._recovery_init_q = asset.data.default_joint_pos.clone()  # type: ignore[attr-defined]
    env._recovery_bucket_idx[env_ids] = bucket_idx  # type: ignore[attr-defined]
    env._recovery_init_q[env_ids] = q_init  # type: ignore[attr-defined]


def recovery_difficulty_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str = "reset_recovery",
    stages: list[dict[str, Any]] | None = None,
) -> torch.Tensor:
    """Ramp recovery bucket probabilities, tilt scale, and initial joint noise."""
    del env_ids
    if not stages:
        return torch.tensor(0.0, device=env.device)
    event_cfg = env.event_manager.get_term_cfg(event_name)
    active_idx = 0
    for idx, stage in enumerate(stages):
        if env.common_step_counter >= int(stage["step"]):
            active_idx = idx
    st = stages[active_idx]
    event_cfg.params["bucket_probs"] = tuple(st["bucket_probs"])
    event_cfg.params["tilt_scale"] = float(st["tilt_scale"])
    event_cfg.params["joint_noise_scale"] = float(st["joint_noise_scale"])
    event_cfg.params["crouch_prob"] = float(st.get("crouch_prob", 0.0))
    event_cfg.params["crouch_depth"] = float(st.get("crouch_depth", 0.5))
    return torch.tensor(float(active_idx), device=env.device)


def _orientation_alignment(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (l2_err_sq, cos_sim) between current projected gravity and HOME_FRAME target."""
    asset = env.scene[asset_cfg.name]
    g_cur = asset.data.projected_gravity_b
    g_tgt = _home_projected_gravity(env.device).unsqueeze(0)
    err_sq = torch.sum((g_cur - g_tgt) ** 2, dim=-1)
    cos_sim = torch.sum(g_cur * g_tgt, dim=-1)
    return err_sq, cos_sim


def _get_tip_site_ids(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> list[int]:
    """Resolve and cache the 5 fingertip site indices on the robot asset."""
    cached = getattr(env, "_recovery_tip_site_ids", None)
    if cached is not None:
        return cached
    asset = env.scene[asset_cfg.name]
    ids = [int(asset.find_sites(name)[0][0]) for name in FINGER_TIP_SITES]
    env._recovery_tip_site_ids = ids  # type: ignore[attr-defined]
    return ids


def _get_recovery_settle_q(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return cached (N, 20) verified 5-tip grounded target pose near HOME_FRAME."""
    cached = getattr(env, "_recovery_settle_q", None)
    if cached is not None:
        return cached
    asset = env.scene[asset_cfg.name]
    q_settle = asset.data.default_joint_pos.clone()
    for jname, delta in SETTLE_Q_OFFSETS.items():
        jidx = int(asset.find_joints(jname)[0][0])
        q_settle[:, jidx] += float(delta)
    env._recovery_settle_q = q_settle  # type: ignore[attr-defined]
    return q_settle


def recovery_orientation(
    env: ManagerBasedRlEnv,
    std: float = 0.65,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward aligning gravity with HOME_FRAME, gated by palm CoM lift."""
    asset = env.scene[asset_cfg.name]
    err_sq, _ = _orientation_alignment(env, asset_cfg)
    com_z = asset.data.root_com_pos_w[:, 2]
    lift_gate = torch.clamp((com_z - 0.030) / 0.045, 0.10, 1.0)
    return lift_gate * torch.exp(-err_sq / (std * std))


def recovery_height(
    env: ManagerBasedRlEnv,
    target_height: float = 0.145,
    min_height: float = 0.030,
    orient_std: float = 0.85,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Two-stage height reward: ungated palm CoM lift + wrist root_z climb to HOME_FRAME."""
    asset = env.scene[asset_cfg.name]
    err_sq, _ = _orientation_alignment(env, asset_cfg)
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
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward continuous 5-fingertip ground proximity and full 5-tip contact."""
    asset = env.scene[asset_cfg.name]
    lifted = (asset.data.root_com_pos_w[:, 2] >= min_z).float()
    feet_sensor = env.scene[feet_sensor_name]
    palm_sensor = env.scene[palm_sensor_name]
    palm_clean = (~(palm_sensor.data.found > 0).any(dim=-1)).float()

    # Continuous fingertip height proximity to floor (eliminates millimeter hover on pinky/middle)
    tip_ids = _get_tip_site_ids(env, asset_cfg)
    z_tips = asset.data.site_pos_w[:, tip_ids, 2]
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
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward settling joint angles onto the verified 5-tip grounded pose near HOME_FRAME."""
    asset = env.scene[asset_cfg.name]
    err_sq, _ = _orientation_alignment(env, asset_cfg)
    orient_gate = torch.exp(-err_sq / (orient_std * orient_std))
    z_gate = torch.clamp((asset.data.root_com_pos_w[:, 2] - min_z) / 0.035, 0.0, 1.0)
    q_target = _get_recovery_settle_q(env, asset_cfg)
    q_err = asset.data.joint_pos - q_target
    mse = torch.mean(q_err * q_err, dim=-1)
    return orient_gate * z_gate * torch.exp(-mse / (std * std))


def recovery_stillness(
    env: ManagerBasedRlEnv,
    min_z: float = 0.120,
    orient_std: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Wide-basin stillness reward on root velocities and joint velocities once upright."""
    asset = env.scene[asset_cfg.name]
    err_sq, _ = _orientation_alignment(env, asset_cfg)
    orient_gate = torch.exp(-err_sq / (orient_std * orient_std))
    z_gate = (asset.data.root_link_pos_w[:, 2] >= min_z).float()
    lin_sq = torch.sum(asset.data.root_com_lin_vel_b**2, dim=-1)
    ang_sq = torch.sum(asset.data.root_com_ang_vel_b**2, dim=-1)
    dq_mse = torch.mean(asset.data.joint_vel**2, dim=-1)
    return orient_gate * z_gate * torch.exp(-(lin_sq / 0.04 + ang_sq / 0.20 + dq_mse / 4.0))


def _settle_time_gate(
    env: ManagerBasedRlEnv,
    start_step: int = 100,
    end_step: int = 150,
) -> torch.Tensor:
    """Un-hackable episode-time ramp (0 -> 1 over start_step..end_step) for settling penalties."""
    t_step = env.episode_length_buf.float()
    span = max(1.0, float(end_step - start_step))
    return torch.clamp((t_step - float(start_step)) / span, 0.0, 1.0)


def recovery_upright_dq_l2(
    env: ManagerBasedRlEnv,
    start_step: int = 100,
    end_step: int = 150,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize mean and max joint velocity squared during settling (t >= 2..3 s), independent of height."""
    asset = env.scene[asset_cfg.name]
    t_gate = _settle_time_gate(env, start_step=start_step, end_step=end_step)
    dq_sq = asset.data.joint_vel**2
    return t_gate * (torch.mean(dq_sq, dim=-1) + 0.25 * torch.max(dq_sq, dim=-1).values)


def recovery_upright_action_rate(
    env: ManagerBasedRlEnv,
    start_step: int = 100,
    end_step: int = 150,
) -> torch.Tensor:
    """Penalize action jitter during settling (t >= 2..3 s), independent of height."""
    t_gate = _settle_time_gate(env, start_step=start_step, end_step=end_step)
    diff = env.action_manager.action - env.action_manager.prev_action
    return t_gate * torch.sum(diff * diff, dim=-1)


def recovery_upright_mask(
    env: ManagerBasedRlEnv,
    palm_sensor_name: str = "palm_ground_contact",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Stage-1 boolean (N,) mask: upright, lifted off palm, near HOME_FRAME."""
    asset = env.scene[asset_cfg.name]
    _, cos_sim = _orientation_alignment(env, asset_cfg)
    z = asset.data.root_link_pos_w[:, 2]
    q_rms = torch.sqrt(torch.mean((asset.data.joint_pos - asset.data.default_joint_pos) ** 2, dim=-1))
    lin_spd = torch.linalg.norm(asset.data.root_com_lin_vel_b, dim=-1)
    palm_sensor = env.scene[palm_sensor_name]
    palm_clean = ~(palm_sensor.data.found > 0).any(dim=-1)
    return (
        (cos_sim >= HANDOFF_COS_SIM_MIN)
        & (z >= HANDOFF_ROOT_Z_MIN)
        & (q_rms <= HANDOFF_JOINT_RMS_MAX)
        & (lin_spd <= HANDOFF_LIN_VEL_MAX)
        & palm_clean
    )


def recovery_upright_bonus(
    env: ManagerBasedRlEnv,
    palm_sensor_name: str = "palm_ground_contact",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Stage-1 dense bonus for reaching clean upright posture (prevents sparse cliff)."""
    return recovery_upright_mask(
        env, palm_sensor_name=palm_sensor_name, asset_cfg=asset_cfg
    ).float()


def recovery_success_mask(
    env: ManagerBasedRlEnv,
    palm_sensor_name: str = "palm_ground_contact",
    feet_sensor_name: str = "feet_ground_contact",
    min_tips: int = HANDOFF_MIN_TIPS,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Stage-2 boolean (N,) mask: upright + 5-tip planted + tremor-free handoff readiness."""
    asset = env.scene[asset_cfg.name]
    upright = recovery_upright_mask(env, palm_sensor_name=palm_sensor_name, asset_cfg=asset_cfg)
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
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dense bonus when all 5-tip planted, tremor-free handoff criteria are satisfied."""
    return recovery_success_mask(
        env,
        palm_sensor_name=palm_sensor_name,
        feet_sensor_name=feet_sensor_name,
        min_tips=min_tips,
        asset_cfg=asset_cfg,
    ).float()


def _get_recovery_ref_waypoints(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Load and cache (5, 4, 20) CEM-verified recovery reference waypoints on env.device."""
    cached = getattr(env, "_recovery_ref_wps", None)
    if cached is not None:
        return cached
    npz_path = Path(__file__).resolve().parent / "recovery_ref_waypoints.npz"
    data = np.load(npz_path)
    wps = np.stack([data[b] for b in RECOVERY_BUCKETS], axis=0).astype(np.float32)
    tensor = torch.from_numpy(wps).to(device=env.device)
    env._recovery_ref_wps = tensor  # type: ignore[attr-defined]
    return tensor


def recovery_ref_tracking(
    env: ManagerBasedRlEnv,
    std: float = 0.45,
    seg_steps: int = 12,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """DeepMimic joint-trajectory tracking reward over CEM-verified 4-waypoint recovery paths."""
    asset = env.scene[asset_cfg.name]
    wps_all = _get_recovery_ref_waypoints(env)
    b_idx = getattr(env, "_recovery_bucket_idx", None)
    init_q = getattr(env, "_recovery_init_q", None)
    if b_idx is None or init_q is None:
        q_ref = asset.data.default_joint_pos
    else:
        wps = wps_all[b_idx]
        knots = torch.cat([init_q.unsqueeze(1), wps], dim=1)
        t_step = env.episode_length_buf.float()
        total_steps = float(4 * seg_steps)
        u = torch.clamp(t_step / float(seg_steps), 0.0, 4.0 - 1e-5)
        seg = torch.clamp(u.long(), 0, 3)
        alpha = (u - seg.float()).unsqueeze(-1)
        idx = torch.arange(env.num_envs, device=env.device)
        q0 = knots[idx, seg]
        q1 = knots[idx, seg + 1]
        q_settle = _get_recovery_settle_q(env, asset_cfg)
        q_ref = torch.where(
            (t_step >= total_steps).unsqueeze(-1),
            q_settle,
            (1.0 - alpha) * q0 + alpha * q1,
        )
    q_err = asset.data.joint_pos - q_ref
    mse = torch.mean(q_err * q_err, dim=-1)
    return torch.exp(-mse / (std * std))
